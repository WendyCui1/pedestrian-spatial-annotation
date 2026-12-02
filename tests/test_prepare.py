import hashlib
import io
import os
import re
import tempfile
import unittest
import zipfile
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import patch


class PrepareTest(unittest.TestCase):
    def setUp(self):
        from spatial_pilot import prepare, remote_zip

        self.prepare = prepare
        self.remote_zip = remote_zip
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name
        self.root = Path(self.directory)
        self.payload = b'expected clip bytes'
        self.row = {
            'sample_id': 'sample_001',
            'videoFile': 'test.mp4',
            'archive_member': 'test.mp4',
            'bytes': len(self.payload),
            'sha256': hashlib.sha256(self.payload).hexdigest(),
        }
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w') as archive:
            archive.writestr('unselected.bin', os.urandom(100_000))
            archive.writestr('test.mp4', self.payload)
        self.archive = zip_buffer.getvalue()
        self.requests = []
        self.response_mode = 'ok'

    def start_server(self):
        class FakeSocket:
            def __init__(self, wire_bytes):
                self.wire_bytes = wire_bytes

            def makefile(self, *_args, **_kwargs):
                return io.BytesIO(self.wire_bytes)

        def open_range(request, *, timeout):
            range_header = request.get_header("Range")
            start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", range_header).groups())
            self.requests.append((start, end))
            mode = self.response_mode
            total = len(self.archive) + (mode == "wrong_total")
            status = "200 OK" if mode == "ignored" else "206 Partial Content"
            body = self.archive[start:end + (mode != "short")]
            headers = f"HTTP/1.0 {status}\r\nContent-Range: bytes {start}-{end}/{total}\r\n\r\n"
            response = HTTPResponse(FakeSocket(headers.encode("ascii") + body))
            response.begin()
            return response

        opener = patch("urllib.request.urlopen", side_effect=open_range)
        opener.start()
        self.addCleanup(opener.stop)
        return "http://localhost/part.zip"

    def test_remote_extracts_only_selected_member(self):
        url = self.start_server()
        target = self.root / 'source.mp4'
        with self.remote_zip.RemoteZipFile(url, len(self.archive)) as remote:
            with zipfile.ZipFile(remote) as archive:
                self.prepare.extract_source(archive, self.row, target)
        self.assertEqual(target.read_bytes(), self.payload)
        self.assertTrue(self.requests)
        self.assertLess(sum(end - start + 1 for start, end in self.requests), 1000)

    def test_range_requires_exact_206_and_length(self):
        url = self.start_server()
        for mode in ('ignored', 'wrong_total', 'short'):
            with self.subTest(mode=mode):
                self.response_mode = mode
                with self.remote_zip.RemoteZipFile(url, len(self.archive)) as remote:
                    with self.assertRaises(OSError):
                        remote.read(50)

    def test_source_rejects_whole_archive_read(self):
        url = self.start_server()
        with self.remote_zip.RemoteZipFile(url, len(self.archive)) as remote:
            with self.assertRaises(OSError):
                remote.read()
        self.assertEqual(self.requests, [])

    def test_crc_failure_leaves_no_partial_source(self):
        target = self.root / 'source.mp4'
        damaged = self.archive.replace(self.payload, b'X' * len(self.payload), 1)
        with zipfile.ZipFile(io.BytesIO(damaged)) as archive:
            with self.assertRaises(zipfile.BadZipFile):
                self.prepare.extract_source(archive, self.row, target)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_hash_failure_leaves_no_partial_source(self):
        target = self.root / 'source.mp4'
        row = dict(self.row, sha256='0' * 64)
        with zipfile.ZipFile(io.BytesIO(self.archive)) as archive:
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                self.prepare.extract_source(archive, row, target)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_prefixed_local_source_reuse_requires_identity(self):
        local = self.root / 'sample_001_test.mp4'
        local.write_bytes(self.payload)
        target = self.root / 'source.mp4'
        self.prepare.copy_source(self.root, self.row, target)
        self.prepare.copy_source(self.root, self.row, target)
        self.assertEqual(target.read_bytes(), self.payload)
        target.write_bytes(b'X' * len(self.payload))
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.prepare.copy_source(self.root, self.row, target)
        self.assertEqual(local.read_bytes(), self.payload)
        self.assertEqual(target.read_bytes(), b'X' * len(self.payload))


if __name__ == '__main__':
    unittest.main()
