# 行人视频空间标注：七任务小规模 QA 基线

把已选的 **50 段、每段 60 秒的 Sekai 步行视频**转成几何和对象证据，再构建七类少量、均衡的 QA。使用 `scripts/run_batch50.sh` 运行全量；原来的 5 段试跑入口仍保留。每场景每任务最多 2 题，50 段理论上限 700 题（5 段上限 70 题）；全局均衡和验收会进一步减少数量，没有可靠依据的任务留空。主入口不再导出逐时刻的海量关系候选。

**当前验收状态：尚未达到七任务要求。** 原先的 14 题在视觉检查中发现类别错标、重复实例和来源不符，已撤销其训练导出资格。本地重新核验后只有 2 道绝对距离题通过当前规则，仍使用估计几何；`release_ready=false`。代码测试通过不代表标注准确率达标。

**已有 GPU 结果可复用几何与对象文件**：`spatial_pilot.qa auto` 现在只生成 `qa_proposals.json`，不会直接填充训练 `qa.json`。新增语义复核和严格验收步骤见 [修复与运行说明](docs/QUALITY_REPAIR.md)。VLM 复核需要额外的标注推理，但不增加模型训练预算；全局盘点、完整尺寸依据和人工路线仍须独立补齐。

**验证范围：CPU 测试、50 段配置演练与来源文件校验；50 段 H100 全量推理尚未执行。** 用户自行运行服务器脚本。原视频与原始 GPU 标注保持不变。

## 在 H100 上运行

环境：Linux x86_64、单张 H100 80GB、Python **3.10**、CUDA Toolkit **12.6**（需要 `nvcc`，只有驱动不够），以及 `git`、`curl`、**FFmpeg 5.1+**、C++ 编译器。Ubuntu 22.04 自带的 FFmpeg 4.4 需要升级。准备足够空间存放模型权重、几何中间文件和结果。安装过程需要访问 GitHub、PyTorch wheels 和 Hugging Face；RAFT 权重使用上游公开下载链接。

```bash
git clone https://github.com/WendyCui1/pedestrian-spatial-annotation.git
cd pedestrian-spatial-annotation

# 1. 安装并编译；几何和对象模型使用两个隔离环境
CUDA_VISIBLE_DEVICES=0 bash scripts/setup_h100.sh

# 2. 下载固定版本的几何模型权重
bash scripts/download_geometry_weights.sh

# 3. 准备 50 段视频 → 几何 → 对象 → 自动筛选 → QA 候选
CUDA_VISIBLE_DEVICES=0 bash scripts/run_batch50.sh
```

服务器的 Python 3.10 不是 `python3.10` 时，安装命令前加 `PYTHON_BIN=/path/to/python3.10`。这不是训练脚本，不会启动模型微调。

数据准备会按固定清单从公开镜像提取相应 ZIP 成员，校验原始 SHA-256；**不会下载整个 32.9 GB ZIP**。若镜像不支持 Range 或不可用，命令会明确失败。也可先传入已有原视频：

```bash
.venv-geometry/bin/python -m spatial_pilot.prepare \
  --config configs/batch50.json --source-dir /path/to/existing/videos
```

之后运行主入口即可复用已经校验的原文件和标准化副本。也可用 `SOURCE_DIR=/path/to/existing/videos bash scripts/run_batch50.sh` 一次启动。使用 `tmux` 保持会话即可；本仓库不自动后台启动任务。

50 段的来源清单在 [manifests/batch50.json](manifests/batch50.json)，配置在 [configs/batch50.json](configs/batch50.json)。结果保存于 `outputs/batch50/`，候选为 `outputs/batch50/qa_baseline/qa_proposals.json`。**候选文件旁的 `qa.json` 保持为空，必须另行验收。** 已安装环境的更新命令、输出说明和失败后分阶段重跑方式见 [50 段运行指南](docs/BATCH50.md)。

仅试跑原来的 5 段时，仍使用 `bash scripts/run_pilot5.sh`。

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

`qa_baseline/` 包含对象筛选记录、统一元信息、`qa_proposals.json` 和题量/缺失原因汇总。七类任务：对象计数、相对距离、相对方向、出现顺序、对象尺寸、绝对距离、路线规划。前六类来自统一元信息；自动路线采用 VSI-Bench 风格的转向填空，依据视频已走过的轨迹生成。**完整出现采用不触边/面积筛选近似；计数与唯一性来自自动实例关联，尺寸是可见表面三维框代理，均不是人工真值。** 方法和阈值见 [自动元信息](docs/AUTO_METADATA.md)。

每题记录问题 ID、数据集、任务、视频路径、问题、A–D 选项、字母答案和数值/文字基本事实，以及对象 ID 和证据帧。各可用任务总题数相同，场景配额受限，MCA 答案字母均衡。缺少任务会明确报告，不补题凑数。训练导出只位于验收输出目录，详见 `accepted/acceptance.json`；AI 复核仍不等同实测真值。

几何采用第一帧相机坐标，x 向右、y 向下、z 向前。深度为轴向 Z，单位写米仍是学习模型估计。对象三维锚点代表可见表面，不是完整物体中心。对象观察仅保存 RLE 掩码，计算时才恢复框。场景说明不重复导出视频时长、宽高，内部处理仍保留必要参数。

详见 [QA 操作与规则](docs/QA_BASELINE.md)、[安装与几何](docs/H100_SETUP.md)、[数据获取](docs/DATA.md)、[对象跟踪](docs/OBJECTS.md)。旧密集导出仅通过 `--legacy-dense-relations` 显式启用。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

## 来源与许可

方法参考 [SpatialVID 官方仓库](https://github.com/NJU-3DV/SpatialVID)，视频来源于 [Sekai](https://github.com/Lixsp11/sekai-codebase) 的 Walking 数据与清单记录的公开视频镜像。本仓库不复制课程仓库的训练代码，不包含私有密钥、视频、模型权重或真实 GPU 标注结果。

本仓库新增代码采用 MIT 许可。SpatialVID、Depth Anything、UniDepth、Mega-SAM、RAFT、Grounding DINO、SAM 2 及视频各自遵循原作者的许可；本仓库的 MIT 不重新授权第三方资产。SpatialVID 使用的 UniDepth 代码标有 CC BY-NC 4.0。具体上游版本见 [configs/upstream-lock.json](configs/upstream-lock.json)，对象模型版本随 `objects.json` 输出。
