from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from spatial_pilot import geometry


class GeometryTest(unittest.TestCase):
    def test_whole_clip_sampling_records_source_pts(self):
        pts = np.arange(1800) / 30 + 7.0
        indices, timestamps = geometry.sample_frames(pts, 60.0, 5.0)
        self.assertEqual(len(indices), 300)
        np.testing.assert_array_equal(indices[[0, 1, -1]], [0, 6, 1794])
        np.testing.assert_allclose(timestamps[[0, 1, -1]], [0, 0.2, 59.8])

    def test_truncated_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            geometry.sample_frames(np.arange(1500) / 30, 60.0, 5.0)

    def test_relative_c2w_and_depth_share_same_undo_scale(self):
        first = np.array([[0, -1, 0, 2], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        second = first.copy()
        second[1, 3] = 4
        images = np.zeros((2, 6, 8, 3), dtype=np.uint8)
        depth = np.full((2, 6, 8), 6.0)
        intrinsic = np.array([[10, 0, 4], [0, 12, 3], [0, 0, 1]])
        bundle = geometry.normalize_geometry(images, depth, intrinsic, [first, second], 2.0, 2)
        np.testing.assert_allclose(bundle["camera_to_world"][0], np.eye(4))
        np.testing.assert_allclose(bundle["camera_to_world"][1, :3, 3], [2, 0, 0])
        np.testing.assert_allclose(bundle["depth"], 3.0)
        np.testing.assert_allclose(bundle["intrinsics"][1], intrinsic)
        self.assertEqual(bundle["camera_to_world"].dtype, np.float64)
        self.assertEqual(bundle["depth"].dtype, np.float32)

    def test_misaligned_and_invalid_products_are_rejected(self):
        images = np.zeros((2, 6, 8, 3), dtype=np.uint8)
        depth = np.full((2, 6, 8), 6.0)
        transforms = np.tile(np.eye(4), (2, 1, 1))
        with self.assertRaisesRegex(ValueError, "shape"):
            geometry.normalize_geometry(images, depth[:, :, :-1], np.eye(3), transforms, 1, 2)
        transforms[1, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, "rotation"):
            geometry.normalize_geometry(images, depth, np.eye(3), transforms, 1, 2)


    def test_export_uses_cvd_pixel_grid_and_invalidates_previous_labels(self):
        count = 2
        indices = np.array([0, 6], dtype=np.int64)
        timestamps = np.array([0, 0.2], dtype=np.float64)
        lock = {
            "spatialvid": {"repo": "example", "commit": "spatialvid_sha"},
            "base": {"commit": "base_sha"},
            "adapter_revision": "adapter",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage = root / "stage"
            destination = root / "sample_001"
            (stage / "reconstructions").mkdir(parents=True)
            (destination / "frames").mkdir(parents=True)
            (destination / "frames/000002.jpg").touch()
            dependent = ["objects.json", "objects_3d.json", "spatial_relations.json", "scene.json"]
            for name in dependent:
                (destination / name).touch()
            np.save(stage / "reconstructions/normalization_scale.npy", 2.0)
            np.savez(
                stage / "sgd_cvd_hr.npz",
                images=np.zeros((count, 6, 8, 3), dtype=np.uint8),
                depths=np.full((count, 6, 8), 8.0, dtype=np.float32),
                intrinsic=np.array([[10, 0, 4], [0, 10, 3], [0, 0, 1]]),
                cam_c2w=np.tile(np.eye(4), (count, 1, 1)),
            )
            geometry.export_geometry(stage, destination, indices, timestamps, 5.0, lock, "sample_001")
            index = geometry.read_json(destination / "frame_index.json")
            self.assertEqual(index[1], {
                "frame_id": 1, "source_frame_index": 6,
                "timestamp": 0.2, "image_path": "frames/000001.jpg",
            })
            with np.load(destination / "geometry.npz", allow_pickle=False) as result:
                with Image.open(destination / index[1]["image_path"]) as image:
                    self.assertEqual(result["depth"][1].shape, (image.height, image.width))
                    np.testing.assert_allclose(result["depth"][1], 4.0)
            self.assertEqual(sorted(p.name for p in (destination / "frames").iterdir()),
                             ["000000.jpg", "000001.jpg"])
            self.assertFalse(any((destination / name).exists() for name in dependent))
