"""Generate clip-local object tracklets on the exported geometry frames."""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Frame:
    frame_id: int
    timestamp: float
    path: Path


@dataclass(frozen=True)
class Detection:
    category: str
    box: Box
    score: float


def load_frames(directory):
    rows = json.loads((directory / "frame_index.json").read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"Empty frame index in {directory}")
    frames = []
    for position, row in enumerate(rows):
        frame_id = row["frame_id"]
        if type(frame_id) is not int or frame_id != position:
            raise ValueError(f"Expected frame_id {position} in {directory}, got {frame_id}")
        timestamp = float(row["timestamp"])
        if not math.isfinite(timestamp) or timestamp < 0 or (
            frames and timestamp <= frames[-1].timestamp
        ):
            raise ValueError(f"Invalid timestamp for frame {frame_id} in {directory}")
        relative = Path(row["image_path"])
        if relative != Path("frames") / f"{frame_id:06d}.jpg":
            raise ValueError(f"Unexpected geometry frame path: {relative}")
        path = directory / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        frames.append(Frame(frame_id, timestamp, path))
    return frames


def detection_frames(frames, interval):
    """Pick the first available frame at or after each scheduled time."""
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("detection_interval_seconds must be finite and positive")
    first = frames[0].timestamp
    slot = 0
    for frame in frames:
        elapsed = frame.timestamp - first
        if elapsed + 1e-8 >= slot * interval:
            yield frame.frame_id
            slot = math.floor((elapsed + 1e-8) / interval) + 1


def encode_rle(mask):
    """Encode a nonempty array as row-major alternating zero/one runs."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty two-dimensional mask array")
    flat = mask.ravel(order="C")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], changes, [flat.size]))).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"size": list(mask.shape), "counts": counts}


def mask_box(mask, minimum_pixels):
    if np.count_nonzero(mask) < minimum_pixels:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def mask_observation(frame, mask, minimum_pixels, detection_score=None):
    box = mask_box(mask, minimum_pixels)
    if box is None:
        return None
    height, width = mask.shape
    result = {
        "frame_id": frame.frame_id,
        "timestamp": frame.timestamp,
        "bbox_xyxy_norm": [edge / scale for edge, scale in zip(box, (width, height) * 2)],
        "mask_rle": encode_rle(mask),
    }
    if detection_score is not None:
        result["detection_score"] = detection_score
    return result


def bbox_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    if intersection == 0:
        return 0.0
    return intersection / (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - intersection
    )


def minimum_cost_assignment(cost):
    """Square Hungarian assignment using shortest augmenting paths."""
    size = len(cost)
    row_dual = [0.0] * (size + 1)
    col_dual = [0.0] * (size + 1)
    row_at_col = [0] * (size + 1)
    parent = [0] * (size + 1)
    for row in range(1, size + 1):
        row_at_col[0] = row
        current = 0
        slack = [math.inf] * (size + 1)
        visited = [False] * (size + 1)
        while True:
            visited[current] = True
            active_row = row_at_col[current]
            delta, next_col = math.inf, 0
            for col in range(1, size + 1):
                if visited[col]:
                    continue
                reduced = cost[active_row - 1][col - 1] - row_dual[active_row] - col_dual[col]
                if reduced < slack[col]:
                    slack[col], parent[col] = reduced, current
                if slack[col] < delta:
                    delta, next_col = slack[col], col
            for col in range(size + 1):
                if visited[col]:
                    row_dual[row_at_col[col]] += delta
                    col_dual[col] -= delta
                else:
                    slack[col] -= delta
            current = next_col
            if row_at_col[current] == 0:
                break
        while current:
            previous = parent[current]
            row_at_col[current] = row_at_col[previous]
            current = previous
    return [(row - 1, col - 1) for col, row in enumerate(row_at_col) if col]


def associate(tracks, detections, minimum_iou):
    """Maximize the number of same-category matches, then their total IoU."""
    if not tracks or not detections:
        return {}
    track_ids = sorted(tracks)
    size = max(len(track_ids), len(detections))
    # Zero costs can complete the assignment without turning an invalid edge into a match.
    # Each valid edge offsets the maximum total difference in IoU between assignments.
    cardinality_reward = size + 1
    cost = [[0.0] * size for _ in range(size)]
    for index, detection in enumerate(detections):
        for col, track_id in enumerate(track_ids):
            category, box = tracks[track_id]
            if category == detection.category:
                overlap = bbox_iou(box, detection.box)
                if overlap >= minimum_iou:
                    cost[index][col] = -(cardinality_reward + overlap)
    return {
        index: track_ids[col]
        for index, col in minimum_cost_assignment(cost)
        if cost[index][col] < 0
    }


class Tracklets:
    def __init__(self, association_iou, minimum_pixels):
        if not 0 < association_iou <= 1 or minimum_pixels < 1:
            raise ValueError("Expected positive minimum_mask_pixels and association IoU in (0, 1]")
        self.association_iou = association_iou
        self.minimum_pixels = minimum_pixels
        self.active = set()
        self.tracks = {}

    def anchor(self, detections, masks):
        """Associate at the same frame and seed each unmatched detection."""
        visible = {}
        for track_id in sorted(self.active):
            mask = masks.get(track_id)
            box = None if mask is None else mask_box(mask, self.minimum_pixels)
            if box is not None:
                visible[track_id] = self.tracks[track_id]["category"], box
        self.active.intersection_update(visible)
        matched = associate(visible, detections, self.association_iou)
        prompts = {}
        scores = {}
        for index, detection in enumerate(detections):
            track_id = matched.get(index)
            if track_id is None:
                track_id = len(self.tracks) + 1
                self.tracks[track_id] = {
                    "object_id": f"obj_{track_id:04d}",
                    "category": detection.category,
                    "identity_status": "clip_local_tracklet",
                    "observations": [],
                }
                self.active.add(track_id)
                prompts[track_id] = detection.box
            scores[track_id] = detection.score
        return prompts, scores

    def observe(self, frame, masks, scores):
        for track_id in sorted(self.active):
            mask = masks.get(track_id)
            observation = None if mask is None else mask_observation(
                frame, mask, self.minimum_pixels, scores.get(track_id)
            )
            if observation is None:
                self.active.remove(track_id)
            else:
                track = self.tracks[track_id]
                if not track["observations"]:
                    x0, _, x1, _ = observation["bbox_xyxy_norm"]
                    center_x = (x0 + x1) / 2
                    if center_x < 1 / 3:
                        location = "on the left"
                    elif center_x >= 2 / 3:
                        location = "on the right"
                    else:
                        location = "near the center"
                    track["referring_description"] = (
                        f"{track['category']} first observed {location} at {frame.timestamp:.3f} s"
                    )
                track["observations"].append(observation)

    def result(self):
        return [track for track in self.tracks.values() if track["observations"]]


DEFAULT_MODELS = {
    "detection": ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"),
    "sam2": ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03"),
}


def configured_models(config):
    models = {}
    for stage, (default_id, default_revision) in DEFAULT_MODELS.items():
        model_id = config.get(f"{stage}_model", default_id)
        revision = config.get(f"{stage}_revision", default_revision if model_id == default_id else "")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"{stage}_revision must be a full Hugging Face commit hash for {model_id}")
        models[stage] = {"model_id": model_id, "revision": revision}
    return models


def detect_clips(torch, clips, config, device, model):
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    model_id, revision = model["model_id"], model["revision"]
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_id, revision=revision, disable_custom_kernels=True
    ).to(device).eval()
    categories = [str(category).strip().lower() for category in config["object_classes"]]
    if not categories or any(not category or "." in category for category in categories):
        raise ValueError("object_classes must contain nonempty category phrases without periods")
    prompt = ". ".join(categories) + "."
    interval = float(config.get("detection_interval_seconds", 1.0))
    all_detections = {}
    with torch.inference_mode():
        for sample_id, frames in clips.items():
            print(f"Grounding DINO detections: {sample_id}", flush=True)
            detections_by_frame = {}
            for index in detection_frames(frames, interval):
                with Image.open(frames[index].path) as source:
                    image = source.convert("RGB")
                inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
                prediction = model(**inputs)
                result = processor.post_process_grounded_object_detection(
                    prediction,
                    inputs.input_ids,
                    threshold=float(config.get("detector_box_threshold", 0.35)),
                    text_threshold=float(config.get("detector_text_threshold", 0.25)),
                    target_sizes=[(image.height, image.width)],
                )[0]
                detections_by_frame[index] = clean_detections(
                    result["boxes"].cpu().tolist(),
                    result["scores"].cpu().tolist(),
                    result["text_labels"],
                    categories,
                    image.size,
                )
            all_detections[sample_id] = detections_by_frame
    return all_detections


def clean_detections(boxes, scores, labels, categories, size):
    width, height = size
    detections = []
    for box, score, label in zip(boxes, scores, labels):
        category = " ".join(label.lower().split())
        if category not in categories or not all(map(math.isfinite, [*box, score])):
            continue
        limits = (width, height) * 2
        clipped = tuple(max(0.0, min(edge, extent)) for edge, extent in zip(box, limits))
        if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
            detections.append(Detection(category, clipped, float(score)))

    kept = []
    for detection in sorted(detections, key=lambda item: -item.score):
        if all(
            item.category != detection.category or bbox_iou(item.box, detection.box) < 0.65
            for item in kept
        ):
            kept.append(detection)
    return kept


def track_clip(predictor, frames, detections_by_frame, config):
    tracker = Tracklets(
        float(config.get("association_iou_threshold", 0.4)),
        int(config.get("minimum_mask_pixels", 100)),
    )
    if not any(detections_by_frame.values()):
        return []
    anchors = sorted(detections_by_frame)
    with tempfile.TemporaryDirectory(prefix="spatial-pilot-frames-") as temporary:
        # SAM 2 sorts every JPEG in its directory. Expose only the indexed images.
        for frame in frames:
            (Path(temporary) / f"{frame.frame_id:06d}.jpg").symlink_to(frame.path.resolve())
        state = predictor.init_state(video_path=temporary, offload_video_to_cpu=True)
        masks = {}
        live_ids = set()
        for start, stop in zip(anchors, anchors[1:] + [len(frames)]):
            prompts, scores = tracker.anchor(detections_by_frame[start], masks)
            for track_id in sorted(live_ids - tracker.active):
                predictor.remove_object(state, track_id, strict=True, need_output=False)
            for track_id, box in prompts.items():
                predictor.add_new_points_or_box(
                    state, frame_idx=start, obj_id=track_id, box=np.asarray(box, dtype=np.float32)
                )
            live_ids = tracker.active.copy()
            masks = {}
            if not live_ids:
                continue

            # The inclusive endpoint provides the next anchor's provisional masks.
            # That anchor is serialized once, after it has accepted any new prompts.
            for frame_id, ids, logits in predictor.propagate_in_video(
                state, start_frame_idx=start, max_frame_num_to_track=stop - start
            ):
                binary = (logits[:, 0] > 0).cpu().numpy()
                masks = dict(zip(ids, binary))
                if frame_id < stop:
                    tracker.observe(frames[frame_id], masks, scores if frame_id == start else {})
    return tracker.result()


def write_objects(directory, sample_id, tracks, models):
    payload = {
        "sample_id": sample_id,
        "tracking_scope": "clip_local_tracklets",
        "review_status": "unreviewed",
        "models": models,
        "objects": tracks,
    }
    path = directory / "objects.json"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, prefix=".objects-", delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            json.dump(payload, output, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            output.write("\n")
            output.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    (directory.parent / "summary.json").unlink(missing_ok=True)
    for filename in ("scene.json", "spatial_relations.json", "objects_3d.json"):
        (directory / filename).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / config["manifest"]).read_text(encoding="utf-8"))
    output_root = root / config["output_root"]
    clips = {
        sample["sample_id"]: load_frames(output_root / sample["sample_id"])
        for sample in manifest["samples"]
    }

    models = configured_models(config)

    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import HF_MODEL_ID_TO_FILENAMES, build_sam2_video_predictor

    device = torch.device(config.get("device", "cuda"))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Object inference requires CUDA. See docs/OBJECTS.md.")
    sam2_model = models["sam2"]
    sam2_id = sam2_model["model_id"]
    if sam2_id not in HF_MODEL_ID_TO_FILENAMES:
        raise ValueError(f"Unsupported official SAM 2 model: {sam2_id}")
    config_name, checkpoint_name = HF_MODEL_ID_TO_FILENAMES[sam2_id]
    detections = detect_clips(torch, clips, config, device, models["detection"])
    torch.cuda.empty_cache()
    checkpoint_path = hf_hub_download(
        repo_id=sam2_id, filename=checkpoint_name, revision=sam2_model["revision"]
    )
    predictor = build_sam2_video_predictor(
        config_file=config_name,
        ckpt_path=checkpoint_path,
        device=device,
        apply_postprocessing=False,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for sample_id, frames in clips.items():
            print(f"SAM 2 tracking: {sample_id}", flush=True)
            tracks = track_clip(predictor, frames, detections[sample_id], config)
            write_objects(output_root / sample_id, sample_id, tracks, models)


if __name__ == "__main__":
    main()
