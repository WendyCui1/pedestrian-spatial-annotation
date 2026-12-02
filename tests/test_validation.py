import unittest
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from spatial_pilot.validate import validate_facts, validate_sample
from spatial_pilot.relations import build_relations
from spatial_pilot.common import write_json, read_json


class ValidationTests(unittest.TestCase):
    def test_scene_export_and_stale_relation_detection(self):
        data = dict(depth=np.ones((3, 2, 2)), intrinsics=np.repeat(np.eye(3)[None], 3, 0),
                    camera_to_world=np.repeat(np.eye(4)[None], 3, 0), timestamps=np.array([0., .2, .4]),
                    source_frame_indices=np.array([0, 6, 12]))
        meta = dict(sample_id='sample', scale_status='estimated', length_unit='m',
                    depth_convention='z', pose_convention='camera_to_world')
        frames = [dict(frame_id=i, source_frame_index=i*6, timestamp=i*.2,
                       image_path='frames/%06d.jpg' % i) for i in range(3)]
        objects = dict(sample_id='sample', objects=[dict(object_id='obj1', category='bench', observations=[
            dict(frame_id=i, timestamp=i*.2,
                 mask_rle=dict(size=[2, 2], counts=[0, 4])) for i in range(3)])])
        config = dict(geometry_fps=5, minimum_mask_pixels=1)
        sample = dict(sample_id='sample', duration_seconds=.6, source_url='https://example.org/fixture',
                      start_seconds=0, end_seconds=.6, sha256='fixture')
        prepared = dict(video_path='videos/sample.mp4', training_video=dict(width=640, height=360, duration_seconds=.6, fps=30))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'frames').mkdir()
            for frame in frames:
                Image.new('RGB', (2, 2)).save(folder / frame['image_path'])
            np.savez(folder / 'geometry.npz', **data)
            facts, anchors = build_relations('sample', data, meta, objects, frames, config)
            for filename, value in [('geometry.json', meta), ('frame_index.json', frames),
                                    ('objects.json', objects), ('objects_3d.json', anchors),
                                    ('spatial_relations.json', facts)]:
                write_json(folder / filename, value)
            summary = validate_sample(folder, sample, prepared, config)
            self.assertEqual(summary['tracklet_count'], 1)
            scene = read_json(folder / 'scene.json')
            self.assertTrue({'camera_poses', 'depth', 'objects', 'spatial_relations'} <= scene.keys())
            self.assertFalse({'width', 'height', 'duration_seconds'} & scene['video'].keys())
            self.assertEqual(scene['video']['fps'], 30)
            facts['facts'][0]['value'] = 100
            write_json(folder / 'spatial_relations.json', facts)
            with self.assertRaisesRegex(ValueError, 'Stale'):
                validate_sample(folder, sample, prepared, config)
            self.assertFalse((folder / 'scene.json').exists())

    def test_rejects_nonexistent_evidence(self):
        fact = dict(evidence_frame_ids=[99], time_range=[0., 0.], object_ids=[],
                    review_status="unreviewed", scale_status="estimated")
        with self.assertRaisesRegex(ValueError, "evidence"):
            validate_facts({"facts": [fact]}, [], np.array([0., .2]))

    def test_rejects_unknown_object_reference(self):
        fact = dict(evidence_frame_ids=[0], time_range=[0., 0.], object_ids=["missing"],
                    review_status="unreviewed", scale_status="estimated")
        with self.assertRaisesRegex(ValueError, "object"):
            validate_facts({"facts": [fact]}, [], np.array([0., .2]))

    def test_rejects_time_range_without_matching_evidence(self):
        fact = dict(evidence_frame_ids=[0], time_range=[.2, .2], object_ids=[],
                    review_status="unreviewed", scale_status="estimated")
        with self.assertRaisesRegex(ValueError, "time"):
            validate_facts({"facts": [fact]}, [], np.array([0., .2]))


if __name__ == "__main__":
    unittest.main()
