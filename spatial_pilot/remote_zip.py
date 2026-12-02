"""Expose a pinned, range-readable HTTP ZIP to Python's ZIP64 reader."""

import io
import urllib.request


class RemoteZipFile(io.RawIOBase):
    def __init__(self, url, size):
        super().__init__()
        self.url = url
        self.size = size
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        if self.closed:
            raise ValueError("Remote ZIP is closed")
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        position = self.tell()
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position += offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"Invalid seek mode: {whence}")
        if position < 0:
            raise OSError("Negative ZIP seek position")
        self.position = position
        return position

    def read(self, count=-1):
        start = self.tell()
        remaining = self.size - start
        count = remaining if count < 0 else min(count, remaining)
        if count <= 0:
            return b""
        if count == self.size:
            raise OSError("Refusing to fetch the entire remote ZIP")

        end = start + count - 1
        request = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
                "User-Agent": "PedestrianSpatialPilot/1.0",
            },
        )
        expected = f"bytes {start}-{end}/{self.size}"
        with urllib.request.urlopen(request, timeout=120) as response:
            actual = response.headers.get("Content-Range")
            if response.status != 206 or actual != expected:
                raise OSError(
                    f"Expected HTTP 206 and Content-Range {expected!r}; "
                    f"received HTTP {response.status} and {actual!r}"
                )
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise OSError("Unexpected Content-Encoding for ZIP byte range")
            payload = response.read(count + 1)
        if len(payload) != count:
            raise OSError(f"Expected {count} bytes for {expected}; received {len(payload)}")
        self.position += count
        return payload
