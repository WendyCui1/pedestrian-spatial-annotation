"""Check annotation alignment and export a scene-level manifest and QC summary."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .common import load_config, read_json, write_json
from .relations import build_relations


def validate_facts(result, object_ids, timestamps):
    ids = set(object_ids)
    for fact in result["facts"]:
        evidence = fact["evidence_frame_ids"]
        if not evidence or any(type(i) is not int or not 0 <= i < len(timestamps) for i in evidence):
            raise ValueError("Invalid fact evidence frame")
        if any(oid not in ids for oid in fact["object_ids"]):
            raise ValueError("Invalid fact object reference")
        bounds = fact["time_range"]
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
            raise ValueError("Invalid fact time range")
        if any(not bounds[0] - 1e-6 <= timestamps[i] <= bounds[1] + 1e-6 for i in evidence):
            raise ValueError("Fact evidence outside time range")
        if fact["review_status"] != "unreviewed":
            raise ValueError("This validator checks automatic unreviewed outputs only")


def validate_sample(folder, sample, prepared, config):
    (folder / "scene.json").unlink(missing_ok=True)
    meta = read_json(folder / "geometry.json")
    frames = read_json(folder / "frame_index.json")
    objects = read_json(folder / "objects.json")
    facts = read_json(folder / "spatial_relations.json")
    objects3d = read_json(folder / "objects_3d.json")
    sample_id = sample["sample_id"]
    for artifact in (meta, objects, facts, objects3d):
        if artifact.get("sample_id") != sample_id:
            raise ValueError("Annotation sample_id mismatch")
    with np.load(folder / "geometry.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
        # Recompute pure geometry-derived labels to detect stale or edited artifacts.
        expected_facts, expected_objects = build_relations(sample_id, data, meta, objects, frames, config)
        if facts != expected_facts or objects3d != expected_objects:
            raise ValueError("Stale relation outputs; rerun spatial_pilot.relations")
        timestamps = data["timestamps"]
        validate_facts(facts, [obj["object_id"] for obj in objects["objects"]], timestamps)
        duration = float(sample["duration_seconds"])
        fps = float(config["geometry_fps"])
        if len(frames) != len(np.arange(0, duration, 1 / fps)):
            raise ValueError("Frame count does not cover the configured full clip")
        if abs(timestamps[0]) > 1/30 + 1e-6 or duration - timestamps[-1] > 1/fps + 1/30 + 1e-6:
            raise ValueError("Geometry timestamps do not cover full clip")
        if not np.allclose(data["source_frame_indices"] / 30., timestamps, atol=1/60):
            raise ValueError("Source frame indices do not match 30 FPS timestamps")
        for frame in frames:
            with Image.open(folder / frame["image_path"]) as image:
                if image.size[::-1] != data["depth"].shape[1:]:
                    raise ValueError("Evidence image resolution differs from geometry")
        shape = list(data["depth"].shape)
        valid_fraction = float(np.mean(np.isfinite(data["depth"]) & (data["depth"] > 0)))
    scene = {
        "schema_version": "1.1", "sample_id": sample_id, "dataset": "Sekai-Real-Walking-HQ",
        "source": {key: sample[key] for key in ("source_url", "start_seconds", "end_seconds", "sha256")},
        "video": {"path": prepared["video_path"], "path_base": "data_root",
                  **{key: value for key, value in prepared["training_video"].items()
                     if key not in ("duration_seconds", "width", "height")}},
        "coordinate_system": {"world": "first_camera", "camera_axes": {"x": "right", "y": "down", "z": "forward"},
                              "pose_convention": "camera_to_world", "world_up": meta.get("world_up")},
        "camera_poses": {"path": "geometry.npz", "key": "camera_to_world", "timestamps_key": "timestamps",
                         "source_frame_indices_key": "source_frame_indices"},
        "depth": {"path": "geometry.npz", "key": "depth", "intrinsics_key": "intrinsics", "shape": shape,
                  "convention": "axial_camera_z", "unit": meta.get("length_unit"), "scale_status": meta["scale_status"]},
        "objects": {"path": "objects.json", "surface_anchors_path": "objects_3d.json", "identity_scope": "clip_local_tracklets"},
        "spatial_relations": {"path": "spatial_relations.json"},
        "evidence_frames": "frame_index.json", "annotation_path_base": "scene_directory",
        "review_status": "unreviewed", "quality_check": "structural_checks_passed_not_accuracy_validation",
    }
    write_json(folder / "scene.json", scene)
    return {"sample_id": sample_id, "frame_count": len(frames), "depth_valid_fraction": valid_fraction,
            "tracklet_count": len(objects["objects"]), "relation_count": len(facts["facts"]),
            "rejected_candidate_count": len(facts["rejected_candidates"]),
            "scale_status": meta["scale_status"], "review_status": "unreviewed",
            "warnings": (["No objects detected; review detector categories/thresholds."] if not objects["objects"] else [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot5.json")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = read_json(config["manifest"])
    prepared = {s["sample_id"]: s for s in read_json(Path(config["data_root"]) / "manifest.json")["samples"]}
    output = Path(config["output_root"])
    (output / "summary.json").unlink(missing_ok=True)
    summary = [validate_sample(output / sample["sample_id"], sample, prepared[sample["sample_id"]], config)
               for sample in manifest["samples"]]
    write_json(output / "summary.json", {"samples": summary, "status": "structural_checks_passed",
                                        "accuracy_validated": False, "review_status": "unreviewed"})
    print(f"Validated {len(summary)} clips. Summary: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
