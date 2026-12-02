"""Fetch the pinned pilot clips and produce verified training MP4s."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import quote

from .remote_zip import RemoteZipFile

BLOCK_SIZE = 1024 * 1024
TRAINING_FORMAT = {
    "width": 640,
    "height": 360,
    "fps": 30,
    "duration_seconds": 60.0,
    "frame_count": 1800,
    "codec": "h264",
    "pixel_format": "yuv420p",
    "audio": False,
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def temporary_path(target):
    # Same filesystem as the target for atomic publication.
    with tempfile.NamedTemporaryFile(
        prefix=f".{target.stem}-", suffix=target.suffix, dir=target.parent, delete=False
    ) as stream:
        path = Path(stream.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def verify_source(path, row):
    if path.stat().st_size != row["bytes"]:
        raise ValueError(f"{path}: source size differs from the pinned manifest")
    if sha256(path) != row["sha256"]:
        raise ValueError(f"{path}: source SHA-256 differs from the pinned manifest")


def write_source(stream, row, target):
    if target.exists():
        verify_source(target, row)
        return
    with temporary_path(target) as staged:
        written = 0
        with staged.open("wb") as output:
            for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
                written += len(block)
                if written > row["bytes"]:
                    raise ValueError(f"{target}: source size exceeds the pinned manifest")
                output.write(block)
        verify_source(staged, row)
        try:
            os.link(staged, target)
        except FileExistsError:
            verify_source(target, row)


def copy_source(source_dir, row, target):
    if target.exists():
        verify_source(target, row)
        return
    original = row["videoFile"]
    candidates = (source_dir / original, source_dir / f'{row["sample_id"]}_{original}')
    for candidate in candidates:
        if candidate.is_file():
            with candidate.open("rb") as stream:
                write_source(stream, row, target)
            return
    raise FileNotFoundError(f"Expected {candidates[0]} or {candidates[1]}")


def extract_source(archive, row, target):
    info = archive.getinfo(row["archive_member"])
    if info.file_size != row["bytes"]:
        raise ValueError(f"{info.filename}: ZIP member size differs from the pinned manifest")
    # Reading to EOF also checks the CRC against the ZIP directory.
    with archive.open(info) as stream:
        write_source(stream, row, target)


def archive_url(row):
    repo = quote(row["mirror_repo"], safe="/")
    revision = quote(row["mirror_revision"], safe="")
    archive = quote(row["archive"], safe="/")
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{archive}"


def run_ffmpeg(executable, arguments):
    result = subprocess.run(
        [executable, "-hide_banner", "-nostdin", *arguments],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"FFmpeg exited with code {result.returncode}\n{result.stderr[-3000:]}")
    return result


def validate_video(path, ffmpeg):
    result = run_ffmpeg(ffmpeg, [
        "-xerror", "-err_detect", "explode", "-i", str(path), "-map", "0:v:0",
        "-fps_mode", "passthrough", "-progress", "pipe:1", "-nostats", "-f", "null", "-",
    ])
    input_header = result.stderr.split("Stream mapping:", 1)[0]
    video = re.findall(r"^\s*Stream #\S+.* Video: (.+)$", input_header, re.M)
    frames = re.findall(r"^frame=(\d+)$", result.stdout, re.M)
    good_video = len(video) == 1 and all(
        re.search(pattern, video[0]) for pattern in (
            r"^h264\b", r"\byuv420p\b", r", 640x360\b", r"(?<![\d.])30(?:\.0+)? fps\b",
        )
    )
    if not (
        good_video
        and re.search(r"Duration: 00:01:00\.00,", input_header)
        and "Audio:" not in input_header
        and "progress=end" in result.stdout
        and frames and int(frames[-1]) == TRAINING_FORMAT["frame_count"]
    ):
        raise ValueError(f"{path}: expected a decodable 60-second H.264 640x360/30fps clip with no audio")


def normalize(source, target, ffmpeg):
    with temporary_path(target) as staged:
        run_ffmpeg(ffmpeg, [
            "-y", "-xerror", "-err_detect", "explode", "-i", str(source),
            "-map", "0:v:0", "-an", "-map_metadata", "-1",
            "-vf", "fps=30,scale=640:360:flags=lanczos,setsar=1",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-fps_mode", "cfr", "-movflags", "+faststart", str(staged),
        ])
        validate_video(staged, ffmpeg)
        media = {**TRAINING_FORMAT, "bytes": staged.stat().st_size, "sha256": sha256(staged)}
        staged.replace(target)
    return media


def prepare(config, source_dir=None, ffmpeg="ffmpeg"):
    pinned = json.loads(Path(config["manifest"]).read_text(encoding="utf-8"))
    data_root = Path(config["data_root"])
    manifest = data_root / "manifest.json"
    (data_root / "source").mkdir(parents=True, exist_ok=True)
    (data_root / "videos").mkdir(parents=True, exist_ok=True)
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    previous = {row["sample_id"]: row for row in previous.get("samples", [])}
    rows = []
    with ExitStack() as stack:
        archives = {}
        for row in pinned["samples"]:
            base = row["sample_id"] + ".mp4"
            source = data_root / "source" / base
            video = data_root / "videos" / base
            url = archive_url(row)
            if source.exists():
                verify_source(source, row)
            elif source_dir is not None:
                copy_source(Path(source_dir), row, source)
            else:
                if url not in archives:
                    remote = stack.enter_context(RemoteZipFile(url, pinned["archive_size"]))
                    archives[url] = stack.enter_context(zipfile.ZipFile(remote))
                extract_source(archives[url], row, source)

            old = previous.get(row["sample_id"], {})
            media = old.get("training_video", {})
            if not (
                video.is_file()
                and all(old.get(key) == value for key, value in row.items())
                and all(media.get(key) == value for key, value in TRAINING_FORMAT.items())
                and media.get("bytes") == video.stat().st_size
                and media.get("sha256") == sha256(video)
            ):
                media = normalize(source, video, ffmpeg)

            rows.append({
                **row,
                "archive_url": url,
                "source_path": source.relative_to(data_root).as_posix(),
                "video_path": video.relative_to(data_root).as_posix(),
                "training_video": media,
            })
            print(f'{row["sample_id"]} ready', flush=True)

    with temporary_path(manifest) as staged:
        result = {**pinned, "samples": rows}
        staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        output = prepare(config, args.source_dir, args.ffmpeg)
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
