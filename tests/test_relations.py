import unittest
import numpy as np

from spatial_pilot.relations import (
    camera_path_stats, world_anchor, local_speed, validate_geometry, decode_rle,
    build_relations,
)


class RelationTests(unittest.TestCase):
    def test_camera_path_is_not_endpoint_displacement(self):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, :3, 3] = [[0, 0, 0], [3, 0, 0], [3, 4, 0]]
        result = camera_path_stats(poses, np.array([0., 1., 2.]))
        self.assertAlmostEqual(result['path_length'], 7.)
        self.assertAlmostEqual(result['endpoint_displacement'], 5.)

    def test_camera_compensation_keeps_static_anchor_stationary(self):
        k = np.array([[5., 0., 0.], [0., 5., 0.], [0., 0., 1.]])
        positions = []
        for camera_x, pixel_x in [(0., 5), (1., 4), (2., 3)]:
            pose = np.eye(4); pose[0, 3] = camera_x
            mask = np.zeros((2, 6), bool); mask[0, pixel_x] = True
            point = world_anchor(np.full((2, 6), 5.), k, pose, mask, min_pixels=1)
            np.testing.assert_allclose(point, [5., 0., 5.])
            positions.append(point)
        speed = local_speed([0., .2, .4], positions, center=.2, window=1.)
        self.assertAlmostEqual(speed['value'], 0.)

    def test_speed_uses_timestamps_and_rejects_large_gaps(self):
        speed = local_speed([0., .2, .4], [[0., 0., 0.], [.4, 0., 0.], [.8, 0., 0.]], .2, 1.)
        self.assertAlmostEqual(speed['value'], 2.)
        self.assertIsNone(local_speed([0., .2, 2.], [[0, 0, 0], [1, 0, 0], [2, 0, 0]], 1., 3.))

    def test_frame_and_pose_mismatch_is_an_error(self):
        data = {'depth': np.ones((3, 2, 2)), 'intrinsics': np.repeat(np.eye(3)[None], 3, 0),
                'camera_to_world': np.repeat(np.eye(4)[None], 2, 0),
                'timestamps': np.array([0., .2, .4]), 'source_frame_indices': np.array([0, 6, 12])}
        with self.assertRaisesRegex(ValueError, 'camera_to_world'):
            validate_geometry(data)

    def test_invalid_depth_cannot_produce_fake_position(self):
        self.assertIsNone(world_anchor(np.full((2, 2), np.nan), np.eye(3), np.eye(4),
                                       np.ones((2, 2), bool), min_pixels=1))

    def test_rle_is_c_order_and_requires_exact_pixel_count(self):
        mask = decode_rle({'size': [2, 3], 'counts': [1, 2, 2, 1]})
        np.testing.assert_array_equal(mask, [[False, True, True], [False, False, True]])
        with self.assertRaises(ValueError):
            decode_rle({'size': [2, 3], 'counts': [1, 2]})

    def test_export_does_not_invent_metric_scale_or_ground_plane(self):
        n = 3
        data = {'depth': np.ones((n, 2, 2)), 'intrinsics': np.repeat(np.eye(3)[None], n, 0),
                'camera_to_world': np.repeat(np.eye(4)[None], n, 0),
                'timestamps': np.array([0., .2, .4]), 'source_frame_indices': np.array([0, 6, 12])}
        frames = [{'frame_id': i, 'source_frame_index': i*6, 'timestamp': i*.2,
                   'image_path': 'frames/%06d.jpg' % i} for i in range(n)]
        facts, objects = build_relations('sample', data, {'scale_status': 'unknown', 'length_unit': None,
                                          'pose_convention': 'camera_to_world', 'depth_convention': 'z'},
                                        {'objects': []}, frames, {})
        self.assertFalse(any(f.get('unit') in ('m', 'm/s') for f in facts['facts']))
        self.assertIsNone(facts['trajectory_shape']['value'])
        self.assertEqual(facts['review_status'], 'unreviewed')
        self.assertEqual(objects['objects'], [])

    def test_lazy_geometry_members_are_loaded_once(self):
        class ReadOnce(dict):
            def __getitem__(self, key):
                self.reads[key] = self.reads.get(key, 0) + 1
                return super().__getitem__(key)
        data = ReadOnce(depth=np.ones((3, 2, 2)), intrinsics=np.repeat(np.eye(3)[None], 3, 0),
                        camera_to_world=np.repeat(np.eye(4)[None], 3, 0), timestamps=np.array([0., .2, .4]),
                        source_frame_indices=np.array([0, 6, 12]))
        data.reads = {}
        frames = [dict(frame_id=i, source_frame_index=i*6, timestamp=i*.2) for i in range(3)]
        build_relations('sample', data, dict(scale_status='unknown', depth_convention='z',
                        pose_convention='camera_to_world'), {'objects': []}, frames, {})
        self.assertTrue(all(count == 1 for count in data.reads.values()), data.reads)


if __name__ == '__main__':
    unittest.main()
