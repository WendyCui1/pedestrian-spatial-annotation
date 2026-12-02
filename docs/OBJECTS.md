# Object tracklets

From the repository root on the H100 server, after geometry has exported its frame index and JPEGs:

```bash
bash scripts/setup_objects.sh
.venv-objects/bin/python -m spatial_pilot.objects --config configs/pilot5.json
```

The setup script uses Python 3.10. Set `PYTHON_BIN` to select a specific Python 3.10 executable. It installs PyTorch 2.7.0 and torchvision 0.22.0 from the CUDA 12.6 wheel index, Transformers 4.51.3 and Meta SAM 2 at commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` in the separate `.venv-objects` environment. The server needs an NVIDIA driver compatible with the CUDA 12.6 wheels. Set `CUDA_VISIBLE_DEVICES` to select one card. Grounding DINO uses its PyTorch attention path. SAM 2's optional connected-components CUDA extension and postprocessing are disabled.

The default weights are `IDEA-Research/grounding-dino-tiny` and `facebook/sam2.1-hiera-small`. Their Hugging Face commit hashes are pinned by `detection_revision` and `sam2_revision` in `configs/pilot5.json`. A custom model ID requires an explicit full commit hash. Weights and the DINO processor are fetched into the Hugging Face cache when inference first runs, so ensure the server can reach the model hub or has a populated cache. To reuse an existing cache location, set `HF_HOME`. DINO runs across the clips before SAM 2 loads, then SAM 2 processes one clip at a time using CUDA bfloat16 autocast. Resized frame images reside in host memory during SAM 2 tracking.

The module follows geometry's exact frame order and timestamps. With the default 5 fps geometry export, DINO typically runs every fifth frame. It re-detects at the first available frame at or after each one-second interval. DINO phrases must map to the configured category names, and overlapping duplicates within a category are filtered. At each detection frame, same-category boxes are matched one-to-one against the SAM 2 mask boxes at that timestamp. Assignment maximizes the number of matches above the IoU threshold, then their total IoU. Unmatched detections start tracklets. Masks smaller than `minimum_mask_pixels` end the tracklet and a later detection receives a fresh ID. Tracking drift, missed entrants between detection frames, and overlapping outputs across categories are possible. IDs do not carry across clips or resume after loss.

Each clip writes `<output_root>/<sample_id>/objects.json`, including both model IDs and commit hashes under `models`. Observations carry the geometry frame ID and clip-local timestamp, normalized half-open `xyxy` box from the visible mask, and a row-major mask RLE beginning with a zero run. A DINO score is included only where a detection supplied same-frame evidence. The referring description uses the category and coarse horizontal position at the first visible observation. Outputs are unreviewed pseudo-labels. Rewriting a clip invalidates its scene and relation outputs and the aggregate summary. Any human review file is preserved.

Local tests cover mask RLE, box bounds, timestamps, category-gated association, newly entering objects and ID assignment after lost masks. CUDA inference and H100 resource usage still need server validation.

- [Transformers Grounding DINO 4.51.3](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/grounding-dino)
- [Pinned Meta SAM 2 predictor](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/sam2/sam2_video_predictor.py)

对象观察只导出 `frame_id`、`timestamp`、`mask_rle` 和可选检测分数。框可由掩码的非零像素边界恢复，因此不重复保存。检测与匹配内部仍使用框。`observations` 是同一个轨迹 ID 按时间排列的观察序列；其身份连续性是模型估计，不保证跨遮挡全局去重。
