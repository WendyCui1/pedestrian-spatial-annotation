#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python3.10}"
export PYTHON_BIN
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo "This installer requires x86_64 Linux." >&2
  exit 1
fi
for binary in "$PYTHON_BIN" git curl ffmpeg nvcc c++ nvidia-smi; do
  command -v "$binary" >/dev/null || { echo "Missing executable: $binary" >&2; exit 1; }
done
"$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else "Python 3.10 is required")'
nvcc_version="$(nvcc --version)"
if [[ "$nvcc_version" != *"release 12.6,"* ]]; then
  echo "CUDA Toolkit 12.6 is required to match the cu126 PyTorch binaries." >&2
  exit 1
fi

"$PYTHON_BIN" -m venv .venv-geometry
python="$PWD/.venv-geometry/bin/python"
"$python" -m pip install 'pip==25.1.1' 'setuptools==75.8.2' 'wheel==0.45.1'
cuda_index=https://download.pytorch.org/whl/cu126
"$python" -m pip install --index-url "$cuda_index" 'torch==2.7.0+cu126' 'torchvision==0.22.0+cu126'
"$python" -m pip install --index-url "$cuda_index" --no-deps 'xformers==0.0.30'
"$python" -m pip install --no-deps --only-binary=:all: --no-index \
  --find-links 'https://data.pyg.org/whl/torch-2.7.0+cu126.html' 'torch-scatter==2.1.2+pt27cu126'
"$python" -m pip install \
  'numpy==1.26.4' 'scipy==1.15.2' 'pandas==2.2.3' 'opencv-python-headless==4.11.0.86' \
  'pillow==11.2.1' 'imageio==2.37.0' 'einops==0.8.1' 'matplotlib==3.10.0' \
  'timm==1.0.15' 'tqdm==4.67.1' 'kornia==0.8.0' 'OpenEXR==3.3.3' \
  'ninja==1.11.1.3' 'wandb==0.19.8' 'huggingface-hub==0.30.2' 'safetensors==0.5.3'
"$python" -m pip check
bash scripts/install_spatialvid.sh "${1:-configs/pilot5.json}"
bash scripts/setup_objects.sh
