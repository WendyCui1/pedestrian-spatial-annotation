#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
config="${1:-configs/pilot5.json}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
geometry_python=".venv-geometry/bin/python"
objects_python=".venv-objects/bin/python"
for binary in "$geometry_python" "$objects_python"; do
  [[ -x "$binary" ]] || { echo "Missing $binary; run bash scripts/setup_h100.sh first" >&2; exit 1; }
done
mkdir -p outputs/logs
log_path="outputs/logs/pilot5-$(date -u +%Y%m%dT%H%M%SZ).log"
{
  "$geometry_python" -u -m spatial_pilot.preflight --config "$config"
  "$geometry_python" -u -m spatial_pilot.prepare --config "$config"
  "$geometry_python" -u -m spatial_pilot.geometry --config "$config"
  "$objects_python" -u -m spatial_pilot.objects --config "$config"
  if [[ "${2:-}" == "--legacy-dense-relations" ]]; then
    "$geometry_python" -u -m spatial_pilot.relations --config "$config"
    "$geometry_python" -u -m spatial_pilot.validate --config "$config"
  else
    "$geometry_python" -u -m spatial_pilot.qa auto --config "$config"
    echo "QA proposals only. Run scripts/repair_qa.sh on the results directory for semantic verification and strict acceptance."
  fi
} 2>&1 | tee "$log_path"
echo "Finished. See qa_baseline/summary.json (or legacy summary); log: $log_path"
