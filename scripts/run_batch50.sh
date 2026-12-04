#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -ne 0 ]]; then
  echo "Usage: [SOURCE_DIR=/path/to/original/videos] bash scripts/run_batch50.sh" >&2
  exit 1
fi
exec bash scripts/run_pilot5.sh configs/batch50.json
