"""Fail early on missing H100, CUDA extensions, tools or model files."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .common import ROOT, load_config, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot5.json")
    args = parser.parse_args()
    config = load_config(args.config)
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("H100 inference environment requires Python 3.10")
    for tool in ("ffmpeg", "git"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Missing executable: {tool}")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU, e.g. CUDA_VISIBLE_DEVICES=0")
    if torch.cuda.get_device_capability(0) != (9, 0):
        raise RuntimeError("This pilot installer targets H100 / SM90")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}; VRAM {props.total_memory / 2**30:.1f} GiB; torch {torch.__version__}")
    if props.total_memory < 75 * 2**30:
        raise RuntimeError("The full 60-second pilot targets an H100 80GB")
    from .geometry import check_install
    upstream = Path(config["spatialvid_root"])
    check_install(upstream, read_json(ROOT / "configs/upstream-lock.json"))
    base = upstream / "camera_pose_annotation/base"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(base), str(base / "thirdparty/lietorch"), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, "-c", "import torch; import droid_backends, lietorch, torch_scatter, xformers"], env=env, check=True)
    objects_python = ROOT / ".venv-objects/bin/python"
    subprocess.run([str(objects_python), "-c",
                    "import torch, transformers; from sam2.sam2_video_predictor import SAM2VideoPredictor; "
                    "assert torch.cuda.is_available(); print('Object environment imports OK')"], check=True)
    print("Preflight passed. Model inference and accuracy still require the pilot run.")


if __name__ == "__main__":
    main()
