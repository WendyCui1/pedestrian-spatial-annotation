"""Auditable spatial pseudo-labels, with explicit frame and scale conventions."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from .common import load_config, read_json, write_json
from .objects import mask_box


def validate_geometry(data):
    depth = np.asarray(data["depth"])
    if depth.ndim != 3 or min(depth.shape) < 1:
        raise ValueError("depth must have shape (N,H,W)")
    n = len(depth)
    for name, shape in (("intrinsics", (n, 3, 3)), ("camera_to_world", (n, 4, 4)),
                        ("timestamps", (n,)), ("source_frame_indices", (n,))):
        value = np.asarray(data[name])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name}; expected finite shape {shape}")
    times, indices = data["timestamps"], data["source_frame_indices"]
    if np.any(np.diff(times) <= 0) or np.any(np.diff(indices) <= 0) or times[0] < 0:
        raise ValueError("Frame timestamps and indices must increase strictly")
    if not np.equal(indices, np.floor(indices)).all() or indices[0] < 0:
        raise ValueError("Invalid source_frame_indices")
    poses, k = data["camera_to_world"], data["intrinsics"]
    rot = poses[:, :3, :3]
    if not (np.allclose(poses[:, 3], [0, 0, 0, 1]) and
            np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-3) and
            np.allclose(np.linalg.det(rot), 1, atol=1e-3)):
        raise ValueError("camera_to_world must contain rigid transforms")
    if not (np.allclose(k[:, 2], [0, 0, 1]) and np.all(k[:, 0, 0] > 0) and np.all(k[:, 1, 1] > 0)):
        raise ValueError("Invalid intrinsics")


def decode_rle(rle):
    size, counts = rle["size"], rle["counts"]
    if len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("Invalid RLE dimensions")
    if any(type(v) is not int or v < 0 for v in counts) or sum(counts) != size[0] * size[1]:
        raise ValueError("RLE counts do not match image size")
    return np.repeat(np.arange(len(counts)) % 2, counts).astype(bool).reshape(size)


def world_anchor(depth, intrinsic, camera_to_world, mask, min_pixels=100):
    """Median backprojected visible-surface point, NOT an object center."""
    if mask.shape != depth.shape:
        raise ValueError("Mask and depth resolutions differ")
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(x) < min_pixels:
        return None
    z = depth[y, x]
    # Trim depth-edge contamination deterministically; preserve small test masks.
    if len(z) >= 20:
        low, high = np.quantile(z, [0.1, 0.9])
        valid = (z >= low) & (z <= high)
        x, y, z = x[valid], y[valid], z[valid]
    if len(z) < min_pixels:
        return None
    step = max(1, len(z) // 10000)
    pixels = np.stack([x[::step], y[::step], np.ones(len(z[::step]))])
    camera_points = (np.linalg.inv(intrinsic) @ pixels) * z[::step]
    world_points = camera_to_world[:3, :3] @ camera_points + camera_to_world[:3, 3:4]
    return np.median(world_points, axis=1)


def camera_path_stats(poses, times):
    points = np.asarray(poses)[:, :3, 3]
    return {"path_length": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            "endpoint_displacement": float(np.linalg.norm(points[-1] - points[0])),
            "time_range": [float(times[0]), float(times[-1])],
            "method": "sum_of_unsmoothed_sampled_camera_displacements"}


def local_speed(times, points, center, window, max_gap=0.6):
    times, points = np.asarray(times, float), np.asarray(points, float)
    selected = np.abs(times - center) <= window / 2 + 1e-9
    t, p = times[selected], points[selected]
    if len(t) < 3 or not np.isfinite(p).all() or np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > max_gap:
        return None
    dt = t - t.mean()
    velocity = (dt[:, None] * (p - p.mean(axis=0))).sum(axis=0) / (dt @ dt)
    residual = p - (p.mean(axis=0) + dt[:, None] * velocity)
    return {"value": float(np.linalg.norm(velocity)),
            "velocity": velocity.tolist(),
            "fit_residual": float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))),
            "time_range": [float(t[0]), float(t[-1])], "observation_count": len(t)}


def build_relations(sample_id, data, meta, objects, frames, config):
    # NpzFile is lazy and does not cache. Load each member once, never per object.
    data = {key: np.asarray(data[key]) for key in
            ("depth", "intrinsics", "camera_to_world", "timestamps", "source_frame_indices")}
    validate_geometry(data)
    n = len(data["depth"])
    if meta.get("depth_convention") != "z" or meta.get("pose_convention") != "camera_to_world":
        raise ValueError("Unsupported geometry coordinate conventions")
    if len(frames) != n:
        raise ValueError("frame_index and geometry length mismatch")
    for i, frame in enumerate(frames):
        if (frame["frame_id"] != i or frame["source_frame_index"] != int(data["source_frame_indices"][i])
                or abs(frame["timestamp"] - data["timestamps"][i]) > 1e-6):
            raise ValueError("frame_index and geometry timestamp/index mismatch")
    scale = meta.get("scale_status", "unknown")
    metric = scale in ("estimated", "calibrated") and meta.get("length_unit") == "m"
    unit = "m" if metric else "arbitrary_unit"
    base = {"scale_status": scale, "review_status": "unreviewed", "label_type": "pseudo_label"}
    facts, rejects, enriched, per_frame = [], [], [], {}

    def fact(kind, value, times, ids, evidence, coordinate_frame, measurement_unit, **extra):
        return dict(base, relation=kind, value=value, time_range=times, object_ids=ids,
                    evidence_frame_ids=evidence, coordinate_frame=coordinate_frame,
                    unit=measurement_unit, **extra)

    stats = camera_path_stats(data["camera_to_world"], data["timestamps"])
    for name in ("path_length", "endpoint_displacement"):
        facts.append(fact("camera_" + name, stats[name], stats["time_range"], [], list(range(n)),
                          "first_camera", unit, method=stats["method"],
                          caveat="Learned scale and pose drift; raw path length is sensitive to jitter."))
    ids_seen = set()
    for obj in objects.get("objects", []):
        oid = obj["object_id"]
        if oid in ids_seen:
            raise ValueError("Duplicate object_id")
        ids_seen.add(oid)
        track, seen = [], set()
        for obs in obj["observations"]:
            fid = obs["frame_id"]
            if type(fid) is not int or not 0 <= fid < n or fid in seen:
                raise ValueError("Invalid or duplicate object frame_id")
            seen.add(fid)
            if abs(obs["timestamp"] - data["timestamps"][fid]) > 1e-6:
                raise ValueError("Object observation timestamp mismatch")
            mask = decode_rle(obs["mask_rle"])
            if mask.shape != data["depth"][fid].shape:
                raise ValueError("Mask and depth resolutions differ")
            box = mask_box(mask, 1)
            if box is None:
                rejects.append({"object_id": oid, "frame_id": fid, "reason": "empty_mask"})
                continue
            # Derive bounds only for computation; masks are the sole saved representation.
            height, width = mask.shape
            box = [edge / size for edge, size in zip(box, (width, height) * 2)]
            point = world_anchor(data["depth"][fid], data["intrinsics"][fid],
                                 data["camera_to_world"][fid], mask, config.get("minimum_mask_pixels", 100))
            if point is None:
                rejects.append({"object_id": oid, "frame_id": fid, "reason": "insufficient_valid_depth_pixels"})
                continue
            camera_point = np.linalg.inv(data["camera_to_world"][fid]) @ np.r_[point, 1.]
            item = {"frame_id": fid, "timestamp": float(obs["timestamp"]), "position": point.tolist(),
                    "camera_z": float(camera_point[2]), "image_center_x": float((box[0] + box[2]) / 2)}
            track.append(item)
            per_frame.setdefault(fid, []).append((oid, item))
        track.sort(key=lambda item: item["timestamp"])
        enriched.append({"object_id": oid, "category": obj["category"],
                         "anchor_definition": "median_visible_surface_point", "coordinate_frame": "first_camera",
                         "unit": unit, **base, "observations": track})
        if len(track) >= 3:
            ts = np.array([v["timestamp"] for v in track])
            pts = np.array([v["position"] for v in track])
            for center in np.arange(np.ceil(ts[0]), ts[-1] + 1e-6, 1.):
                speed = local_speed(ts, pts, center, config.get("speed_window_seconds", 2.))
                if speed is None:
                    continue
                # Residual is a consistency gate, never a ground-truth accuracy claim.
                if speed["fit_residual"] > config.get("max_speed_fit_residual", 0.5):
                    rejects.append({"object_id": oid, "timestamp": float(center), "reason": "unstable_anchor_trajectory"})
                    continue
                evidence = [v["frame_id"] for v in track if speed["time_range"][0] <= v["timestamp"] <= speed["time_range"][1]]
                facts.append(fact("visible_anchor_speed", speed.pop("value"), speed.pop("time_range"), [oid], evidence,
                                  "first_camera", unit + "/s", **speed,
                                  caveat="Visible-surface anchor motion can differ from true object motion; manually verify."))
    # Evidence is sampled once per second to keep review files small; all trajectories retained above.
    interval = config.get("relation_interval_seconds", 1.)
    last_time = -float("inf")
    for fid in sorted(per_frame):
        t = float(data["timestamps"][fid])
        if t - last_time < interval - 1e-6:
            continue
        last_time = t
        for pair_index, ((a, pa), (b, pb)) in enumerate(combinations(per_frame[fid], 2)):
            if pair_index >= config.get("max_pairs_per_frame", 100):
                rejects.append({"frame_id": fid, "reason": "pair_limit_reached"})
                break
            dx = pa["image_center_x"] - pb["image_center_x"]
            if abs(dx) > .05:
                facts.append(fact("image_horizontal_order", "left_of" if dx < 0 else "right_of", [t, t], [a, b], [fid], "image", None))
            dz = pa["camera_z"] - pb["camera_z"]
            if abs(dz) > .1 * min(pa["camera_z"], pb["camera_z"]):
                facts.append(fact("camera_depth_order", "in_front_of" if dz < 0 else "behind", [t, t], [a, b], [fid], "camera", None))
            facts.append(fact("visible_anchor_distance", float(np.linalg.norm(np.array(pa["position"]) - pb["position"])),
                              [t, t], [a, b], [fid], "first_camera", unit,
                              caveat="Distance between visible-surface anchors, not object centers or nearest surfaces."))
    result = {"sample_id": sample_id, **base, "facts": facts, "rejected_candidates": rejects,
              "trajectory_shape": {"value": None, "reason": "requires_ground_plane_and_manual_trajectory_review"},
              "unsupported_automatic_labels": ["cross_time_static_object_center_distance", "true_object_center_speed", "global_unique_object_count"],
              "note": "Inspect objects_3d trajectories and camera poses for manual labels. No ground-truth metric or global identity claims."}
    return result, {"sample_id": sample_id, **base, "objects": enriched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot5.json")
    args = parser.parse_args()
    config = load_config(args.config)
    for sample in read_json(config["manifest"])["samples"]:
        folder = Path(config["output_root"]) / sample["sample_id"]
        with np.load(folder / "geometry.npz", allow_pickle=False) as data:
            facts, objects = build_relations(sample["sample_id"], data, read_json(folder / "geometry.json"),
                                            read_json(folder / "objects.json"), read_json(folder / "frame_index.json"), config)
        write_json(folder / "objects_3d.json", objects)
        write_json(folder / "spatial_relations.json", facts)
        print(f"{sample['sample_id']}: {len(facts['facts'])} candidate relations; manual review required", flush=True)


if __name__ == "__main__":
    main()
