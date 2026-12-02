#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
input_root="${1:?Usage: bash scripts/repair_qa.sh /path/to/results [configs/pilot5.json]}"
config="${2:-configs/pilot5.json}"
objects_python="${OBJECTS_PYTHON:-.venv-objects/bin/python}"
qa_root="${QA_ROOT:-outputs/baseline_checked}"
reviews="${SEMANTIC_REVIEWS:-outputs/semantic_reviews_checked}"
[[ -x "$objects_python" ]] || { echo "Missing $objects_python; run scripts/setup_objects.sh" >&2; exit 1; }
"$objects_python" -c 'import sys; from pathlib import Path; from spatial_pilot.qa_quality import invalidate_output; invalidate_output(Path(sys.argv[1]))' "$qa_root/accepted"
"$objects_python" -u -m spatial_pilot.qa auto --config "$config" --input-root "$input_root" --qa-root "$qa_root"
"$objects_python" -u -m spatial_pilot.semantic_review infer --input-root "$input_root" --qa-root "$qa_root" --output "$reviews"
"$objects_python" -u -m spatial_pilot.qa_quality --input-root "$input_root" --qa-root "$qa_root" --reviews "$reviews" --output "$qa_root/accepted" --regenerate
# Exit 2 is intentional until all seven tasks have supported accepted questions.
