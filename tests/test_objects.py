import json

import numpy as np
import pytest

from spatial_pilot import objects


def test_rle_uses_row_major_order_and_starts_with_zero_run():
    mask = np.array([[True, False, False], [True, True, False]])
    assert objects.encode_rle(mask) == {"size": [2, 3], "counts": [0, 1, 2, 2, 1]}


def test_association_is_category_gated_and_one_to_one():
    box = (2, 2, 8, 8)
    tracks = {1: ("person", box), 2: ("car", box)}
    detections = [
        objects.Detection("bicycle", box, 0.99),
        objects.Detection("person", box, 0.9),
        objects.Detection("person", (3, 3, 8, 8), 0.8),
    ]
    assert objects.associate(tracks, detections, 0.4) == {1: 1}


def test_observations_are_mask_bounded_and_use_index_timestamp():
    mask = np.zeros((4, 6), dtype=bool)
    mask[2:, 5] = True
    observation = objects.mask_observation(
        objects.Frame(8, 1.643, None), mask, 2, 0.72
    )
    assert observation == {
        "frame_id": 8,
        "timestamp": 1.643,
        "bbox_xyxy_norm": [5 / 6, 0.5, 1.0, 1.0],
        "mask_rle": {"size": [4, 6], "counts": [17, 1, 5, 1]},
        "detection_score": 0.72,
    }
    assert objects.mask_observation(objects.Frame(8, 1.643, None), mask, 3) is None


def test_detection_schedule_follows_evidence_time():
    frames = [objects.Frame(i, t, None) for i, t in enumerate(
        [0.03, 0.23, 0.43, 0.63, 0.83, 1.05, 1.25, 1.45, 1.65, 1.85, 2.04]
    )]
    assert list(objects.detection_frames(frames, 1.0)) == [0, 5, 10]


def test_frame_index_rejects_reordered_frame_ids(tmp_path):
    index = [
        {"frame_id": 1, "timestamp": 0.0, "image_path": "frames/000000.jpg"},
    ]
    (tmp_path / "frame_index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="frame_id"):
        objects.load_frames(tmp_path)


def test_expired_identity_is_not_reused_on_reappearance():
    tracker = objects.Tracklets(association_iou=0.4, minimum_pixels=1)
    box = (0, 0, 2, 2)
    detections = [objects.Detection("person", box, 0.9)]
    mask = np.ones((2, 2), dtype=bool)
    anchor = objects.Frame(0, 0.0, None)
    prompts, scores = tracker.anchor(detections, {})
    assert prompts == {1: box}
    tracker.observe(anchor, {1: mask}, scores)
    tracker.observe(objects.Frame(1, 0.2, None), {1: np.zeros_like(mask)}, {})
    prompts, scores = tracker.anchor(detections, {1: mask})
    assert prompts == {2: box}
    tracker.observe(objects.Frame(2, 0.4, None), {2: mask}, scores)
    assert [[o["frame_id"] for o in t["observations"]] for t in tracker.result()] == [[0], [2]]


def test_redetection_preserves_visible_id_and_discovers_new_object():
    tracker = objects.Tracklets(association_iou=0.4, minimum_pixels=1)
    box = (0, 0, 2, 2)
    person = objects.Detection("person", box, 0.9)
    tracker.anchor([person], {})
    person_mask = np.zeros((2, 6), dtype=bool)
    person_mask[:, :2] = True
    tracker.observe(objects.Frame(0, 0.0, None), {1: person_mask}, {1: person.score})

    bike = objects.Detection("bicycle", (4, 0, 6, 2), 0.8)
    prompts, scores = tracker.anchor([person, bike], {1: person_mask})
    assert prompts == {2: bike.box}
    bike_mask = np.zeros_like(person_mask)
    bike_mask[:, 4:] = True
    tracker.observe(objects.Frame(5, 1.0, None), {1: person_mask, 2: bike_mask}, scores)
    assert [
        (track["category"], track["referring_description"],
         [obs["frame_id"] for obs in track["observations"]])
        for track in tracker.result()
    ] == [
        ("person", "person first observed on the left at 0.000 s", [0, 5]),
        ("bicycle", "bicycle first observed on the right at 1.000 s", [5]),
    ]


def test_detector_filters_duplicate_boxes_within_category_and_clips_edges():
    detections = objects.clean_detections(
        [[-2, 1, 8, 11], [0, 1, 8, 10], [0, 1, 8, 10], [4, 2, 5, 3]],
        [0.9, 0.8, 0.7, 0.6],
        ["person", "person", "bicycle", "person bicycle"],
        ["person", "bicycle"],
        (10, 10),
    )
    assert detections == [
        objects.Detection("person", (0, 1, 8, 10), 0.9),
        objects.Detection("bicycle", (0, 1, 8, 10), 0.7),
    ]


def test_association_maximizes_matched_tracks_before_iou():
    tracks = {1: ("person", (0, 0, 10, 10)), 2: ("person", (4, 0, 14, 10))}
    detections = [
        objects.Detection("person", (1, 0, 11, 10), 0.9),
        objects.Detection("person", (-3, 0, 7, 10), 0.8),
    ]
    assert objects.associate(tracks, detections, 0.4) == {0: 2, 1: 1}


def test_association_maximizes_iou_when_match_counts_tie():
    tracks = {1: ("person", (0, 0, 10, 10)), 2: ("person", (2, 0, 12, 10))}
    detections = [
        objects.Detection("person", (2, 0, 12, 10), 0.6),
        objects.Detection("person", (0, 0, 10, 10), 0.9),
    ]
    assert objects.associate(tracks, detections, 0.4) == {0: 2, 1: 1}


def test_objects_output_records_both_model_commits(tmp_path):
    detection_revision = "a" * 40
    sam2_revision = "b" * 40
    models = objects.configured_models({
        "detection_model": "org/custom-dino", "detection_revision": detection_revision,
        "sam2_model": "facebook/sam2.1-hiera-small", "sam2_revision": sam2_revision,
    })
    objects.write_objects(tmp_path, "sample", [], models)
    output = json.loads((tmp_path / "objects.json").read_text())
    assert output["models"] == {
        "detection": {"model_id": "org/custom-dino", "revision": detection_revision},
        "sam2": {"model_id": "facebook/sam2.1-hiera-small", "revision": sam2_revision},
    }


def test_changed_model_requires_a_pinned_revision():
    with pytest.raises(ValueError, match="detection_revision"):
        objects.configured_models({"detection_model": "org/custom-dino"})


def test_rewriting_objects_invalidates_derived_outputs_and_preserves_review(tmp_path):
    clip = tmp_path / "clip"
    clip.mkdir()
    derived = [
        clip / "objects_3d.json",
        clip / "spatial_relations.json",
        clip / "scene.json",
        tmp_path / "summary.json",
    ]
    for path in derived:
        path.write_text("stale")
    review = clip / "review.json"
    review.write_text("manual review")

    objects.write_objects(clip, "clip", [], objects.configured_models({}))

    assert (clip / "objects.json").is_file()
    assert all(not path.exists() for path in derived)
    assert review.read_text() == "manual review"
