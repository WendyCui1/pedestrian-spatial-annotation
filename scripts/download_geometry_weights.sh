#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python="${PYTHON_BIN:-python3.10}"
"$python" - "${1:-configs/pilot5.json}" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

config = json.loads(Path(sys.argv[1]).read_text())
weights = json.loads(Path("configs/upstream-lock.json").read_text())["weights"]
directory = Path(config["spatialvid_root"]) / "checkpoints"
if not (directory.parent / ".pilot-geometry-adapter").is_file():
    raise SystemExit("Install the pinned SpatialVID adapter with scripts/setup_h100.sh first.")

def expected_file(path, weight):
    if not path.is_file() or path.stat().st_size != weight["bytes"]:
        return False
    if "sha256" in weight:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == weight["sha256"]
    if "git_blob_sha1" in weight:
        digest = subprocess.check_output(["git", "hash-object", str(path)], text=True).strip()
        return digest == weight["git_blob_sha1"]
    # The upstream RAFT Google Drive link provides a byte length but no digest.
    # Reject an HTML response and incomplete or unrecognized checkpoint headers.
    with path.open("rb") as handle:
        header = handle.read(4)
    return header.startswith((b"PK\x03\x04", b"\x80\x02"))

for weight in weights:
    path = directory / weight["path"]
    if expected_file(path, weight):
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as partial:
        temporary = Path(partial.name)
    try:
        print(f"Downloading {weight['path']}", flush=True)
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "3", "--output", str(temporary), weight["url"]],
            check=True,
        )
        if not expected_file(temporary, weight):
            raise SystemExit(f"Checkpoint failed integrity validation: {weight['path']}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
PY
