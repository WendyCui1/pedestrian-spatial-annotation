# H100 80GB：处理已选的 50 段视频

本入口固定处理 sample_001–sample_050，共50个来源视频、每段60秒。30段城市步行、16段公共室内、4段公园／广场。所有原始片段来自同一个固定版本的公开 Sekai 镜像，清单包含各文件的 SHA-256 和字节数，不需要把本机视频上传到 GitHub。

## 已有原先的 H100 环境

在服务器仓库根目录执行：

```bash
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0 bash scripts/run_batch50.sh
```

推荐在 tmux 会话中运行。脚本前台执行，输出同时写入 `outputs/logs/batch50-<UTC时间>.log`。运行顺序是环境检查、视频准备、几何、对象、QA候选；任一阶段出错即停止，日志保留。它不会启动模型训练，也不会自动做 VLM 复核。

如果是新服务器，先按 README 安装两个Python环境、CUDA扩展及下载几何权重：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/setup_h100.sh
bash scripts/download_geometry_weights.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/run_batch50.sh
```

## 数据获取和本地文件复用

默认通过 HTTP Range 读取公开镜像的 ZIP 成员，不下载整个约32.9GB归档。50个原始片段合计约1.64GB，标准化副本约0.65GB；模型、几何中间文件和输出需额外磁盘空间，这两个数字不是总磁盘需求。

若 H100 无法访问该镜像，可将已有50段原始视频传到服务器，然后执行：

```bash
SOURCE_DIR=/path/to/original/videos CUDA_VISIBLE_DEVICES=0 \
  bash scripts/run_batch50.sh
```

SOURCE_DIR内的文件名须为清单的 `videoFile` 或 `sample_001_<videoFile>` 形式。不要传640×360标准化副本代替原始视频：来源哈希不同，且几何需要原始图像。路径包含空格时用引号包住。

数据准备可复用本次已下载并校验的原始文件，以及格式、大小、哈希一致的标准化副本。旧 `data/pilot5` 和 `outputs/pilot5` 不会被全量入口覆盖。

## 配置和输出

| 内容 | 位置或设置 |
|---|---|
| 固定来源清单 | `manifests/batch50.json` |
| 执行配置 | `configs/batch50.json` |
| 原始文件 | `data/batch50/source/sample_001.mp4` 等 |
| 标准化副本 | `data/batch50/videos/sample_001.mp4` 等；640×360、30 FPS、60秒、H.264、无音轨 |
| 几何采样 | 从原始视频抽5 FPS，每段300帧 |
| 几何和对象结果 | `outputs/batch50/sample_001/` 等50个目录 |
| 统一场景元信息 | `outputs/batch50/qa_baseline/unified_scenes/` |
| QA候选 | `outputs/batch50/qa_baseline/qa_proposals.json` |
| 题量、各场景覆盖及跳过原因 | `outputs/batch50/qa_baseline/summary.json` |

每个样本目录包含 `geometry.npz`、`geometry.json`、`frame_index.json`、`frames/` 和 `objects.json`。不默认生成密集关系表。

每场景每题型最多2道；内部每场景每题型最多40个候选。最终候选在各非空题型间按最少题型总量均衡，所以理论上限700道，不保证达到700道，也不保证每段或每类有题。模型、类别、阈值、均衡方式和5段试跑保持一致。

## 如需继续执行语义复核及验收

已有几何和对象结果后，可以单独执行下列命令；不重跑几何模型。Qwen2.5-VL权重首次使用需要下载。

```bash
QA_ROOT=outputs/batch50/qa_checked \
SEMANTIC_REVIEWS=outputs/batch50/semantic_reviews \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/repair_qa.sh outputs/batch50 configs/batch50.json
```

最终规则通过的题目在 `outputs/batch50/qa_checked/accepted/qa.json`，状态在同目录 `acceptance.json`。七类不齐时退出码为2，这是验收不完整的信号；标注结果不会因此被删除。路线人工依据、完整尺寸证据和类别盘点不能靠增加视频数量自动补齐。VLM复核入口及50段全量GPU推理尚未在本次本地验证中实机执行。

## 失败后的分阶段运行

一键入口没有对已完成几何/对象自动跳过的逻辑。下载中断可重新运行，已校验文件会复用；若几何全部完成、对象或QA失败，可只运行后续阶段：

```bash
# 仅在50段几何都完成时执行对象阶段
CUDA_VISIBLE_DEVICES=0 .venv-objects/bin/python -m spatial_pilot.objects \
  --config configs/batch50.json

# 仅在50段对象都完成时执行QA阶段
.venv-geometry/bin/python -m spatial_pilot.qa auto --config configs/batch50.json
```

若几何只完成了一部分，当前完整入口重跑会重新计算几何；请保留日志定位失败原因。不要把部分输出误当成50段全部完成。

## 查看是否完成50段及实际题量

在仓库根目录执行以下只读检查：

```bash
.venv-geometry/bin/python - <<'PY'
import json
from pathlib import Path
root = Path('outputs/batch50')
required = ('geometry.npz', 'geometry.json', 'frame_index.json', 'objects.json')
missing = {f'sample_{i:03d}': [n for n in required if not (root/f'sample_{i:03d}'/n).is_file()]
           for i in range(1, 51)}
missing = {sid: names for sid, names in missing.items() if names}
print('缺失标注文件:', missing)
summary = json.loads((root/'qa_baseline/summary.json').read_text())
print('QA覆盖的场景数:', len(summary['coverage']))
print('候选总量:', summary['proposal_total'])
print('各题型数量:', summary['task_counts'])
print('注意：文件齐全和候选生成成功不等于语义或七任务验收通过。')
PY
```

本地验证覆盖50个原文件哈希、配置dry-run、真实shell入口的阶段顺序/路径/失败停止及CPU测试；轻量模型替身用于测试编排，不作为H100推理成功的证明。
