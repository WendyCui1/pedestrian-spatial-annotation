"""Exercise the real shell entry point without loading GPU models."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class Batch50Test(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for relative in ('scripts/run_batch50.sh', 'scripts/run_pilot5.sh',
                         'configs/batch50.json', 'manifests/batch50.json'):
            source = ROOT / relative
            if source.exists():
                target = self.root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        # GPU inference is the external boundary. Each invocation records its
        # actual argv, and object inference materializes the selected scene IDs.
        interpreter = '''#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
module = args[args.index('-m') + 1]
config_path = args[args.index('--config') + 1]
config = json.loads(pathlib.Path(config_path).read_text())
with open('calls.jsonl', 'a') as stream:
    stream.write(json.dumps({'module': module, 'config': config_path, 'args': args}) + '\\n')
if module == os.environ.get('FAIL_MODULE'):
    sys.exit(7)
if module == 'spatial_pilot.objects':
    manifest = json.loads(pathlib.Path(config['manifest']).read_text())
    for row in manifest['samples']:
        target = pathlib.Path(config['output_root']) / row['sample_id']
        target.mkdir(parents=True)
        (target / 'objects.json').write_text('{}')
'''
        for name in ('.venv-geometry', '.venv-objects'):
            binary = self.root / name / 'bin/python'
            binary.parent.mkdir(parents=True)
            binary.write_text(interpreter)
            binary.chmod(0o755)

    def run_pipeline(self, **extra_env):
        result = subprocess.run(['bash', 'scripts/run_batch50.sh'], cwd=self.root,
                                env={**os.environ, 'SOURCE_DIR': '', **extra_env},
                                text=True, capture_output=True)
        path = self.root / 'calls.jsonl'
        calls = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return result, calls

    def test_full_batch_uses_fifty_scenes_and_isolated_outputs(self):
        result, calls = self.run_pipeline()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([c['module'] for c in calls], [
            'spatial_pilot.preflight', 'spatial_pilot.prepare',
            'spatial_pilot.geometry', 'spatial_pilot.objects', 'spatial_pilot.qa'])
        self.assertEqual({c['config'] for c in calls}, {'configs/batch50.json'})
        actual = sorted(p.parent.name for p in (self.root/'outputs/batch50').glob('*/objects.json'))
        self.assertEqual(actual, [f'sample_{i:03d}' for i in range(1, 51)])
        self.assertFalse((self.root/'outputs/pilot5').exists())

    def test_existing_source_directory_with_spaces_is_one_argument(self):
        source = str(self.root / 'existing videos')
        result, calls = self.run_pipeline(SOURCE_DIR=source)
        self.assertEqual(result.returncode, 0, result.stderr)
        prepare = next(c['args'] for c in calls if c['module']=='spatial_pilot.prepare')
        self.assertIn('--source-dir', prepare)
        self.assertEqual(prepare[prepare.index('--source-dir')+1], source)

    def test_failed_geometry_stops_objects_and_qa(self):
        result, calls = self.run_pipeline(FAIL_MODULE='spatial_pilot.geometry')
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual([c['module'] for c in calls], [
            'spatial_pilot.preflight', 'spatial_pilot.prepare', 'spatial_pilot.geometry'])
        self.assertFalse((self.root/'outputs/batch50').exists())


if __name__ == '__main__':
    unittest.main()
