#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

config="${1:-configs/pilot5.json}"
python="$PWD/.venv-geometry/bin/python"
read_setting() {
  "$python" -c 'import json,sys; value=json.load(open(sys.argv[1])); print(value[sys.argv[2]][sys.argv[3]] if len(sys.argv)==4 else value[sys.argv[2]])' "$@"
}

spatialvid_root="$(read_setting "$config" spatialvid_root)"
repo="$(read_setting configs/upstream-lock.json spatialvid repo)"
revision="$(read_setting configs/upstream-lock.json spatialvid commit)"
base_revision="$(read_setting configs/upstream-lock.json base commit)"
adapter_revision="$(read_setting configs/upstream-lock.json adapter_revision)"

if [[ ! -e "$spatialvid_root" ]]; then
  mkdir -p "$(dirname "$spatialvid_root")"
  git clone --no-checkout "$repo" "$spatialvid_root"
  git -C "$spatialvid_root" checkout --detach "$revision"
fi
if [[ "$(git -C "$spatialvid_root" rev-parse HEAD)" != "$revision" ]]; then
  echo "Existing SpatialVID clone must be at $revision: $spatialvid_root" >&2
  exit 1
fi
git -C "$spatialvid_root" submodule update --init -- camera_pose_annotation/base
base="$spatialvid_root/camera_pose_annotation/base"
if [[ "$(git -C "$base" rev-parse HEAD)" != "$base_revision" ]]; then
  echo "Unexpected SpatialVID base revision in $base" >&2
  exit 1
fi

# Verify each replacement against the committed pinned upstream source. Preserve
# local edits and accept files already patched by a previous install attempt.
"$python" - "$spatialvid_root" <<'PY'
import ast
from pathlib import Path
import subprocess
import sys
from textwrap import indent

root = Path(sys.argv[1]) / "camera_pose_annotation"
base = root / "base"

def original(tree, name):
    return subprocess.check_output(["git", "-C", str(tree), "show", f"HEAD:{name}"]).decode()

def replace_exact(source, text, replacement, expected=1):
    if source.count(text) != expected:
        raise SystemExit(f"Unexpected pinned source for replacement: {text[:100]}")
    return source.replace(text, replacement)

def write_patch(tree, filename, patch):
    path = tree / filename
    source = original(tree, filename)
    updated = patch(source)
    ast.parse(updated, filename=str(path))
    if path.read_bytes() not in (source.encode(), updated.encode()):
        raise SystemExit(f"Local modifications prevent patching {path}")
    path.write_bytes(updated.encode())

def sm90(source):
    # PyTorch does not use TORCH_CUDA_ARCH_LIST if -gencode is set explicitly.
    arch_lines = [line for line in source.splitlines(keepends=True) if "'-gencode=" in line]
    if len(arch_lines) != 12:
        raise SystemExit("Unexpected base CUDA extension architecture list")
    for line in arch_lines:
        if "compute_89,code=sm_89" in line:
            source = source.replace(line, line.replace("compute_89,code=sm_89", "compute_90,code=sm_90"))
        else:
            source = source.replace(line, "")
    return source

def tracking_scale(source):
    return replace_exact(
        source,
        "    aligns = (align_scale, align_shift, normalize_scale)\n",
        "    if not np.isfinite(normalize_scale) or normalize_scale <= 0:\n"
        "        raise ValueError('Invalid clip-wide disparity normalization')\n"
        "    output_dir = os.path.join(args.dir_path, 'reconstructions')\n"
        "    os.makedirs(output_dir, exist_ok=True)\n"
        "    np.save(os.path.join(output_dir, 'normalization_scale.npy'), normalize_scale)\n"
        "    aligns = (align_scale, align_shift, normalize_scale)\n",
    )

def cvd_iterations(source):
    # At this pinned revision the loss loops call zero_grad, then leave the
    # loop before backward/step. Indent those expressions into each loop.
    for block in (
        """    loss.backward()
    uncertainty.grad = torch.nan_to_num(uncertainty.grad, nan=0.0)
    log_scale_.grad = torch.nan_to_num(log_scale_.grad, nan=0.0)
    shift_.grad = torch.nan_to_num(shift_.grad, nan=0.0)

    optim.step()
    print("step ", i, loss.item())
""",
        """    loss.backward()
    disp_data.grad = torch.nan_to_num(disp_data.grad, nan=0.0)
    uncertainty.grad = torch.nan_to_num(uncertainty.grad, nan=0.0)

    optim.step()
    print("step ", i, loss.item())
    losses.append(loss)
""",
    ):
        guarded = block.replace(
            "    loss.backward()\n",
            "    if not torch.isfinite(loss):\n"
            "        raise ValueError('Non-finite CVD optimization loss')\n"
            "    loss.backward()\n",
        )
        source = replace_exact(source, block, indent(guarded, "    "))
    # Release each autograd graph after its update and avoid fp16 depth quantization.
    source = replace_exact(source, "    losses = []\n", "")
    source = replace_exact(source, "        losses.append(loss)\n", "")
    source = replace_exact(
        source,
        "depths=np.clip(np.float16(1.0 / disp_data_opt), 1e-3, 1e2),",
        "depths=(1.0 / np.clip(disp_data_opt, 1e-3, 1e3)).astype(np.float32),",
    )
    return source

write_patch(base, "setup.py", sm90)
write_patch(root.parent, "camera_pose_annotation/camera_tracking/camera_tracking.py", tracking_scale)
write_patch(root.parent, "camera_pose_annotation/cvd_opt/cvd_opt.py", cvd_iterations)
PY

# The upstream setup.py makes two setup() calls. Build both in place and use
# the built modules from the pinned tree instead of asking pip for one wheel.
(
  cd "$base"
  export MAX_JOBS="${MAX_JOBS:-2}"
  "$python" setup.py build_ext --inplace
)

base="$(cd "$base" && pwd)"
annotation="$(dirname "$base")"
PYTHONPATH="$base:$base/thirdparty/lietorch:$annotation/depth_estimation/UniDepth" \
  "$python" - <<'PY'
import torch
import droid_backends
import Imath
import lietorch
import OpenEXR
import torch_scatter
from unidepth.models import UniDepthV2

assert torch.version.cuda == "12.6", torch.version.cuda
if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (9, 0):
    raise SystemExit("Expose exactly one H100 (SM90) with CUDA_VISIBLE_DEVICES for the geometry setup.")
# Run the compiled lietorch CUDA path on a trivial transform.
v = torch.tensor([[0, 0, 0, 0, 0, 0, 1]], dtype=torch.float32, device="cuda")
torch.testing.assert_close(lietorch.SE3(v).matrix(), torch.eye(4, device="cuda").unsqueeze(0))
PY

printf '%s\n' "$adapter_revision" > "$spatialvid_root/.pilot-geometry-adapter"
