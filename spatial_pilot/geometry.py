"""Run pinned SpatialVID geometry on whole sampled clips and validate its exports."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np


from .common import ROOT, load_config, read_json, write_json
from .prepare import run_ffmpeg


LOCK_PATH = ROOT / "configs/upstream-lock.json"
TIME_BASE = re.compile(r"\[Parsed_showinfo_[^\]]+\] config in time_base: (\d+)/(\d+),")
FRAME_PTS = re.compile(r"\[Parsed_showinfo_[^\]]+\]\s+n:\s*(\d+)\s+pts:\s*(-?\d+)\s+")


def sample_frames(pts, duration, fps):
    """Choose the source frame nearest each target time in [0, duration)."""
    pts = np.asarray(pts, dtype=np.float64)
    if not np.isfinite([duration, fps]).all() or duration <= 0 or fps <= 0:
        raise ValueError("Duration and sampling rate must be positive and finite")
    if len(pts) < 2 or not np.isfinite(pts).all() or np.any(np.diff(pts) <= 0):
        raise ValueError("Source frame timestamps must be finite and strictly increasing")
    local = pts - pts[0]
    nominal_delta = np.median(np.diff(local))
    if abs(local[-1] + nominal_delta - duration) > nominal_delta * 1.5:
        raise ValueError("Source frame coverage differs from the declared clip duration")
    targets = np.arange(0, duration, 1 / fps)
    right = np.minimum(np.searchsorted(local, targets), len(local) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(np.abs(local[right] - targets) < np.abs(local[left] - targets), right, left)
    if np.any(np.diff(indices) <= 0) or np.any(np.abs(local[indices] - targets) > 0.5 / fps):
        raise ValueError("Source frames do not cover the requested sampling grid")
    return indices.astype(np.int64), local[indices]


def normalize_geometry(images, depth, intrinsic, camera_to_world, normalization, count):
    """Validate CVD products and return first-camera poses and estimated metric Z."""
    images = np.asarray(images)
    depth = np.asarray(depth, dtype=np.float32)
    intrinsic = np.asarray(intrinsic, dtype=np.float32)
    poses = np.asarray(camera_to_world, dtype=np.float64)
    if (
        images.ndim != 4 or images.shape[0] != count or images.shape[-1] != 3
        or images.dtype != np.uint8 or depth.shape != images.shape[:3]
        or poses.shape != (count, 4, 4) or intrinsic.shape != (3, 3) or count < 1
    ):
        raise ValueError("Unexpected SpatialVID images, depths, intrinsics or pose shape")
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("Invalid SpatialVID clip depth normalization")
    if not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("Invalid homogeneous camera matrices")
    rotations = poses[:, :3, :3]
    if (
        not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3)
        or not np.allclose(np.linalg.det(rotations), 1, atol=1e-3)
    ):
        raise ValueError("Invalid camera rotation")
    if not np.isfinite(intrinsic).all() or not np.allclose(intrinsic[2], [0, 0, 1]):
        raise ValueError("Invalid camera intrinsics")
    if min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
        raise ValueError("Camera focal lengths must be positive")
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("Invalid axial depth from SpatialVID")

    depth = depth / normalization
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("Invalid depth after undoing SpatialVID normalization")
    relative = np.linalg.inv(poses[0]) @ poses
    relative[:, :3, 3] /= normalization
    if not np.isfinite(relative).all():
        raise ValueError("Invalid poses after undoing SpatialVID normalization")
    relative[0] = np.eye(4)
    return {
        "depth": depth,
        "intrinsics": np.broadcast_to(intrinsic, (count, 3, 3)).copy(),
        "camera_to_world": relative,
    }


def decoded_timestamps(log):
    time_bases = TIME_BASE.findall(log)
    frames = FRAME_PTS.findall(log)
    if len(time_bases) != 1 or not frames:
        raise ValueError("FFmpeg did not report a single timestamped video stream")
    frame_indices, ticks = np.array(frames, dtype=np.int64).T
    numerator, denominator = map(int, time_bases[0])
    if denominator == 0 or not np.array_equal(frame_indices, np.arange(len(frame_indices))):
        raise ValueError("FFmpeg frame timestamps are incomplete")
    return ticks * (numerator / denominator)


def extract_frames(source, image_dir, duration, fps):
    decode = [
        "-xerror", "-err_detect", "explode", "-noautorotate", "-threads", "2",
        "-copyts", "-i", str(source), "-map", "0:v:0",
    ]
    probe = run_ffmpeg("ffmpeg", [
        *decode, "-vf", "showinfo", "-fps_mode", "passthrough", "-f", "null", "-",
    ])
    pts = decoded_timestamps(probe.stderr)
    indices, timestamps = sample_frames(pts, duration, fps)
    image_dir.mkdir()
    # A flat 300-term expression exceeds FFmpeg's expression depth limit.
    terms = [f"eq(n,{index})" for index in indices]
    while len(terms) > 1:
        terms = ["(" + "+".join(terms[i:i + 8]) + ")" for i in range(0, len(terms), 8)]
    selection_terms = terms[0]
    extraction = run_ffmpeg("ffmpeg", [
        *decode, "-vf", f"select='{selection_terms}',showinfo",
        "-fps_mode", "passthrough", "-c:v", "mjpeg", "-threads:v", "2", "-q:v", "2",
        "-start_number", "0", str(image_dir / "%06d.jpg"),
    ])
    expected = [f"{i:06d}.jpg" for i in range(len(indices))]
    if sorted(path.name for path in image_dir.iterdir()) != expected:
        raise ValueError("Decoded frame count differs from sampled source frame count")
    if not np.array_equal(decoded_timestamps(extraction.stderr), pts[indices]):
        raise ValueError("Exported frame timestamps differ from selected source timestamps")
    return indices, timestamps


def upstream_steps(clip, weights, count):
    camera = "camera_pose_annotation"
    return [
        (
            "Depth Anything V2",
            [f"{camera}/depth_estimation/Depth-Anything/inference.py",
             "--dir_path", str(clip), "--encoder", "vitl", "--load-from",
             str(weights / "Depth-Anything/depth_anything_v2_vitl.pth")],
            "depth-anything", ".npy",
        ),
        (
            "UniDepth V2",
            [f"{camera}/depth_estimation/UniDepth/inference.py",
             "--dir_path", str(clip), "--load-from", str(weights / "UniDepth")],
            "unidepth", ".npz",
        ),
        (
            "camera tracking",
            [f"{camera}/camera_tracking/camera_tracking.py", "--dir_path", str(clip), "--weights",
             str(weights / "megasam_final.pth"), "--buffer", str(count + 17), "--disable_vis"],
            "reconstructions", None,
        ),
        (
            "RAFT optical flow",
            [f"{camera}/cvd_opt/preprocess/preprocess_flow.py", "--dir_path", str(clip), "--model",
             str(weights / "raft-things.pth"), "--mixed_precision"],
            "cache-flow", None,
        ),
        (
            "consistent video depth",
            [f"{camera}/cvd_opt/cvd_opt.py", "--dir_path", str(clip), "--w_grad", "2.0",
             "--w_normal", "5.0"],
            None, None,
        ),
    ]


def verify_upstream_outputs(clip, folder, extension, count):
    if extension:
        expected = [f"{index:06d}{extension}" for index in range(count)]
        if sorted(path.name for path in (clip / folder).glob(f"*{extension}")) != expected:
            raise ValueError(f"SpatialVID {folder} did not produce one prediction per sampled frame")
    if folder == "reconstructions":
        for name in ("images", "disps", "intrinsics", "poses", "motion_prob"):
            array = np.load(clip / folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if len(array) != count:
                raise ValueError(f"SpatialVID tracking exported a partial {name} sequence")
    if folder == "cache-flow":
        edges = np.load(clip / folder / "ii-jj.npy", allow_pickle=False)
        if edges.shape[0] != 2 or not np.array_equal(edges[:, :count - 1], [
            np.arange(count - 1), np.arange(1, count),
        ]):
            raise ValueError("SpatialVID flow failed to cover consecutive sampled frames")


def export_geometry(clip, destination, indices, timestamps, fps, lock, sample_id):
    from PIL import Image

    normalization = float(np.load(clip / "reconstructions/normalization_scale.npy", allow_pickle=False))
    with np.load(clip / "sgd_cvd_hr.npz", allow_pickle=False) as result:
        images = result["images"]
        arrays = normalize_geometry(
            images, result["depths"], result["intrinsic"], result["cam_c2w"],
            normalization, len(indices),
        )
    frames_dir = clip / "frames"
    frames_dir.mkdir()
    frame_index = []
    for i, (source_index, timestamp) in enumerate(zip(indices, timestamps)):
        image_path = f"frames/{i:06d}.jpg"
        Image.fromarray(images[i]).save(clip / image_path, quality=95, subsampling=0)
        frame_index.append({
            "frame_id": i, "source_frame_index": int(source_index),
            "timestamp": float(timestamp), "image_path": image_path,
        })

    np.savez(
        clip / "geometry.npz", **arrays, timestamps=timestamps, source_frame_indices=indices,
    )
    write_json(clip / "frame_index.json", frame_index)
    write_json(clip / "geometry.json", {
        "sample_id": sample_id,
        "frame_count": len(indices),
        "height": images.shape[1],
        "width": images.shape[2],
        "scale_status": "estimated",
        "length_unit": "m",
        "depth_convention": "z",
        "pose_convention": "camera_to_world",
        "camera_axes": {"x": "right", "y": "down", "z": "forward"},
        "coordinate_frame": "first_camera",
        "world_up": None,
        "validity": {"frame_alignment": True, "finite_positive_depth": True, "rigid_poses": True},
        "review_status": "unreviewed",
        "sampling_fps": fps,
        "tracking_normalization_scale": normalization,
        "upstream": {
            "repo": lock["spatialvid"]["repo"],
            "revision": lock["spatialvid"]["commit"],
            "base_revision": lock["base"]["commit"],
            "adapter_revision": lock["adapter_revision"],
            "parameters": {"depth_batch_size": 1, "flow_steps": [1, 2, 4, 8, 15],
                           "cvd_scale_steps": 100, "cvd_depth_steps": 400,
                           "cvd_w_grad": 2.0, "cvd_w_normal": 5.0},
        },
    })
    if not destination.exists():
        # The staging directory also holds upstream buffers. Move only public outputs.
        published = clip / "published"
        published.mkdir()
        for name in ("frames", "geometry.npz", "frame_index.json", "geometry.json"):
            (clip / name).replace(published / name)
        published.replace(destination)
        return
    # Downstream products refer to this exact set of camera frames.
    for name in ("geometry.json", "objects.json", "objects_3d.json", "spatial_relations.json", "scene.json"):
        (destination / name).unlink(missing_ok=True)
    if (destination / "frames").exists():
        (destination / "frames").replace(clip / "previous_frames")
    for name in ("frames", "geometry.npz", "frame_index.json", "geometry.json"):
        (clip / name).replace(destination / name)


def run_clip(sample, data_root, output_root, upstream, fps, lock, env):
    sample_id = sample["sample_id"]
    source = (data_root / sample["source_path"]).resolve(strict=True)
    duration = float(sample.get("duration_seconds", sample["end_seconds"] - sample["start_seconds"]))
    with tempfile.TemporaryDirectory(prefix=f".{sample_id}-geometry-", dir=output_root) as work:
        clip = Path(work)
        indices, timestamps = extract_frames(source, clip / "img", duration, fps)
        count = len(indices)
        if count <= 15 or count > 1000:
            raise ValueError("SpatialVID needs 16–1000 sampled frames for the full clip")
        for step, args, folder, extension in upstream_steps(clip, upstream / "checkpoints", count):
            print(f"{sample_id}: {step}", flush=True)
            subprocess.run([sys.executable, "-u", *args], cwd=upstream, env=env, check=True)
            verify_upstream_outputs(clip, folder, extension, count)
        export_geometry(clip, output_root / sample_id, indices, timestamps, fps, lock, sample_id)


def check_install(upstream, lock):
    for key, tree in (("spatialvid", upstream), ("base", upstream / "camera_pose_annotation/base")):
        revision = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True)
        if revision.strip() != lock[key]["commit"]:
            raise RuntimeError(f"Unexpected {key} revision; reinstall with scripts/setup_h100.sh")
    marker = upstream / ".pilot-geometry-adapter"
    if not marker.is_file() or marker.read_text().strip() != lock["adapter_revision"]:
        raise RuntimeError("SpatialVID adapter missing; run scripts/setup_h100.sh")
    for weight in lock["weights"]:
        path = upstream / "checkpoints" / weight["path"]
        if not path.is_file() or path.stat().st_size != weight["bytes"]:
            raise RuntimeError(f"Missing or incomplete {path}; run scripts/download_geometry_weights.sh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    data_root = Path(config["data_root"]).resolve()
    output_root = Path(config["output_root"]).resolve()
    upstream = Path(config["spatialvid_root"]).resolve()
    fps = float(config["geometry_fps"])
    lock = read_json(LOCK_PATH)
    if args.dry_run:
        manifest = read_json(config["manifest"])
        print(f"SpatialVID {lock['spatialvid']['commit']} at {upstream}")
        for sample in manifest["samples"]:
            print(f"{sample['sample_id']}: whole clip sampled at {fps:g} fps → {output_root}")
        return

    if shutil.which("ffmpeg") is None:
        parser.error("FFmpeg is required")
    check_install(upstream, lock)
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (9, 0):
        parser.error("Expose exactly one H100 (SM90) through CUDA_VISIBLE_DEVICES")
    base = upstream / "camera_pose_annotation/base"
    env = os.environ.copy()
    paths = [str(base), str(base / "thirdparty/lietorch")]
    env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["HF_HUB_OFFLINE"] = "1"

    manifest = read_json(data_root / "manifest.json")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").unlink(missing_ok=True)
    for sample in manifest["samples"]:
        run_clip(sample, data_root, output_root, upstream, fps, lock, env)


if __name__ == "__main__":
    main()
