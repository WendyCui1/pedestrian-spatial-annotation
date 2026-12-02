#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-python3.10}"
"$python_bin" -m venv .venv-objects
objects_python=".venv-objects/bin/python"
"$objects_python" -m pip install --index-url https://download.pytorch.org/whl/cu126 \
  'torch==2.7.0' 'torchvision==0.22.0'
"$objects_python" -m pip install 'setuptools>=61' wheel \
  'transformers==4.51.3' 'numpy==1.26.4' 'tqdm==4.67.1' \
  'hydra-core==1.3.2' 'iopath==0.1.10' 'Pillow>=9.4.0'
# SAM 2's build system otherwise installs its own PyTorch in a build environment.
SAM2_BUILD_CUDA=0 "$objects_python" -m pip install --no-build-isolation --no-deps \
  'sam-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
"$objects_python" -m pip check
