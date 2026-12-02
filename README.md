# 行人视频空间标注：七任务小规模 QA 基线

把 5 段 **60 秒的 Sekai 步行视频**转成几何和对象证据，再构建七类少量、均衡的 QA。默认每场景每任务最多 2 题，总计不超过 70 题；没有可靠依据的任务留空。主入口不再导出逐时刻的海量关系候选。

**已有 GPU 结果时无需重新推理**：按 [QA 基线说明](docs/QA_BASELINE.md) 执行 `spatial_pilot.qa auto`，使用自动完整出现近似筛选，直接生成少量伪标签 QA，无需人工确认。自动模式已支持七类任务：自动关联实例、估计向上方向与三维框，并从实际相机轨迹提取路线。条件不满足的场景/题型仍留空。可选的 `prepare` / `build` 人工模式保留，用于之后对比。

**验证状态：74 项 CPU 测试通过；复用返回的五段 GPU 标注生成 14 题，七类各 2 题、每段 2–3 题，未重新运行 GPU 推理。** 数值标注仍是待审核的模型估计；安装和 GPU 推理说明见相应文档。

## 在 H100 上运行

环境：Linux x86_64、单张 H100 80GB、Python **3.10**、CUDA Toolkit **12.6**（需要 `nvcc`，只有驱动不够），以及 `git`、`curl`、**FFmpeg 5.1+**、C++ 编译器。Ubuntu 22.04 自带的 FFmpeg 4.4 需要升级。准备足够空间存放模型权重、几何中间文件和结果。安装过程需要访问 GitHub、PyTorch wheels 和 Hugging Face；RAFT 权重使用上游公开下载链接。

```bash
git clone https://github.com/WendyCui1/pedestrian-spatial-annotation.git
cd pedestrian-spatial-annotation

# 1. 安装并编译；几何和对象模型使用两个隔离环境
CUDA_VISIBLE_DEVICES=0 bash scripts/setup_h100.sh

# 2. 下载固定版本的几何模型权重
bash scripts/download_geometry_weights.sh

# 3. 准备 5 段视频 → 几何 → 对象 → 自动筛选 → 少量 QA
CUDA_VISIBLE_DEVICES=0 bash scripts/run_pilot5.sh
```

服务器的 Python 3.10 不是 `python3.10` 时，安装命令前加 `PYTHON_BIN=/path/to/python3.10`。这不是训练脚本，不会启动模型微调。

数据准备会按固定清单从公开镜像提取相应 ZIP 成员，校验原始 SHA-256；**不会下载整个 32.9 GB ZIP**。若镜像不支持 Range 或不可用，命令会明确失败。也可先传入已有原视频：

```bash
.venv-geometry/bin/python -m spatial_pilot.prepare \
  --config configs/pilot5.json --source-dir /path/to/existing/videos
```

之后运行主入口即可复用已经校验的原文件和标准化副本。使用 `tmux` 保持会话即可；本仓库不自动后台启动任务。

## 试跑选了哪些视频

| 样本 | 场景 | 用途 |
|---|---|---|
| sample_001 | 城市步行 | 静态设施、车辆与行人 |
| sample_002 | 城市步行 | 比较另一段城市空间 |
| sample_026 | 公共室内 | 门、柱、桌椅等室内目标 |
| sample_028 | 公共室内 | 检查室内深度与遮挡 |
| sample_041 | 公园／广场 | 开阔空间与较远目标 |

精确来源、原视频时间段、镜像 revision、成员名、原文件大小及 SHA-256 在 [manifests/pilot5.json](manifests/pilot5.json)。这 5 段是流程试跑样本，不是验证集，也没有依据这 5 段声称性能提升。

原视频存于 `data/pilot5/source/`；训练副本为 `data/pilot5/videos/` 下的 **640×360、30 FPS、H.264/MP4、无音轨**文件。几何模型从原始 720p 视频按 **5 FPS** 抽取完整 60 秒，即 300 帧；训练副本仍保留 1800 帧。每个几何帧都记录其原始 30 FPS 帧号和片段内时间。模型实际输出分辨率由 `geometry.json` 记录，深度、内参、证据帧与对象掩码严格对齐。

## 当前输出与标注依据

每段保留 `geometry.npz`、`geometry.json`、`frame_index.json`、证据帧和 `objects.json`，用于追溯模型预测。默认不再计算或导出旧的密集 `spatial_relations.json` / `objects_3d.json`。

`qa_baseline/` 包含对象筛选记录、统一元信息、`qa.json` 和题量/缺失原因汇总。七类任务：对象计数、相对距离、相对方向、出现顺序、对象尺寸、绝对距离、路线规划。前六类来自统一元信息；自动路线采用 VSI-Bench 风格的转向填空，依据视频已走过的轨迹生成。**完整出现采用不触边/面积筛选近似；计数与唯一性来自自动实例关联，尺寸是可见表面三维框代理，均不是人工真值。** 方法和阈值见 [自动元信息](docs/AUTO_METADATA.md)。

每题记录问题 ID、数据集、任务、视频路径、问题、A–D 选项、字母答案和数值/文字基本事实，以及对象 ID 和证据帧。各可用任务总题数相同，场景配额受限，MCA 答案字母均衡。缺少任务会明确报告，不补题凑数。自动答案仍是待审核的伪标签。

几何采用第一帧相机坐标，x 向右、y 向下、z 向前。深度为轴向 Z，单位写米仍是学习模型估计。对象三维锚点代表可见表面，不是完整物体中心。对象观察仅保存 RLE 掩码，计算时才恢复框。场景说明不重复导出视频时长、宽高，内部处理仍保留必要参数。

详见 [QA 操作与规则](docs/QA_BASELINE.md)、[安装与几何](docs/H100_SETUP.md)、[数据获取](docs/DATA.md)、[对象跟踪](docs/OBJECTS.md)。旧密集导出仅通过 `--legacy-dense-relations` 显式启用。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

## 来源与许可

方法参考 [SpatialVID 官方仓库](https://github.com/NJU-3DV/SpatialVID)，视频来源于 [Sekai](https://github.com/Lixsp11/sekai-codebase) 的 Walking 数据与清单记录的公开视频镜像。本仓库不复制课程仓库的训练代码，不包含私有密钥、视频、模型权重或真实 GPU 标注结果。

本仓库新增代码采用 MIT 许可。SpatialVID、Depth Anything、UniDepth、Mega-SAM、RAFT、Grounding DINO、SAM 2 及视频各自遵循原作者的许可；本仓库的 MIT 不重新授权第三方资产。SpatialVID 使用的 UniDepth 代码标有 CC BY-NC 4.0。具体上游版本见 [configs/upstream-lock.json](configs/upstream-lock.json)，对象模型版本随 `objects.json` 输出。
