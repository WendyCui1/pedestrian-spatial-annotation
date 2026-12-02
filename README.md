# 行人视频空间标注：H100 五样本试跑

把 5 段 **60 秒的 Sekai 步行视频**转成相机位姿、深度、对象轨迹、空间关系四类标注，供课程的数据构建实验使用。主入口是 `bash scripts/run_pilot5.sh`，默认只处理清单中的 5 段。

**验证状态：已做 CPU 单测和本机真实视频准备检查；尚未完成 H100 端到端推理。** 安装脚本含 SpatialVID 的 CUDA 扩展，首次在服务器运行仍需确认编译、显存和上游模型推理。失败会停止并保留日志，不会把空结果报告为完成。

## 在 H100 上运行

环境：Linux x86_64、单张 H100 80GB、Python **3.10**、CUDA Toolkit **12.6**（需要 `nvcc`，只有驱动不够），以及 `git`、`curl`、**FFmpeg 5.1+**、C++ 编译器。Ubuntu 22.04 自带的 FFmpeg 4.4 需要升级。准备足够空间存放模型权重、几何中间文件和结果。安装过程需要访问 GitHub、PyTorch wheels 和 Hugging Face；RAFT 权重使用上游公开下载链接。

```bash
git clone https://github.com/WendyCui1/pedestrian-spatial-annotation.git
cd pedestrian-spatial-annotation

# 1. 安装并编译；几何和对象模型使用两个隔离环境
CUDA_VISIBLE_DEVICES=0 bash scripts/setup_h100.sh

# 2. 下载固定版本的几何模型权重
bash scripts/download_geometry_weights.sh

# 3. 准备 5 段视频 → 几何 → 对象 → 空间关系 → 结构检查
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

## 输出在哪里、代表什么

```text
outputs/pilot5/
  summary.json                  # 5 段的结构检查与数量汇总
  sample_001/
    scene.json                  # 每个场景的统一元信息入口
    geometry.npz                # camera_to_world、depth、intrinsics、timestamps、source_frame_indices
    geometry.json               # 坐标约定、模型版本、尺度状态
    frame_index.json             # 证据帧映射
    frames/000000.jpg ...
    objects.json                # 类别、ID、C-order RLE 掩码、逐帧轨迹
    objects_3d.json              # 可见表面三维锚点轨迹
    spatial_relations.json      # 有证据的空间关系候选及被拒绝原因
outputs/logs/                   # 主流程日志
```

| 属性 | 方法 | 当前边界 |
|---|---|---|
| `camera_poses` | SpatialVID：Depth Anything V2 + UniDepth V2 + Mega-SAM + RAFT/CVD | 单目估计，可能漂移；第一帧相机为世界坐标原点 |
| `depth` | 与位姿联合处理的轴向 Z 深度 | 尺度来自学习模型，标为 `estimated`，不是测量真值 |
| `objects` | Grounding DINO 定期检测 + SAM 2 传播和匹配 | ID 是片段内连续轨迹；长时间消失后不声称全局去重 |
| `spatial_relations` | 掩码、深度、内参与位姿计算 | 输出左右、深度前后、同帧可见锚点距离、锚点速度、相机路径长度与位移 |

相机使用 x 向右、y 向下、z 向前的坐标；`camera_to_world` 把相机点变换到第一帧相机坐标。几何深度和位姿的尺度一致，长度单位写作米时仍带 `scale_status: estimated`。对象三维位置是**可见表面点的中位锚点**，不是物体完整三维中心，也不是三维框。

因此老师示例中的问题需要分开看：

- 相机行进距离：提供相邻位姿的路径长度，同时提供起终点位移；原始路径容易受抖动影响。
- 骑行者速度：提供局部时间窗内、扣除相机运动后的锚点速度候选，需检查遮挡、身份交换和表面变化；不能直接称为骑行者真实速度。
- 跨时间垃圾桶到花坛的中心距离：先人工确认静态目标身份与稳定锚点；本版不自动生成“精确中心距离”答案。
- 直线／L 形／Z 形／闭环：保存完整轨迹供检查，默认地面方向未知，`trajectory_shape.value` 留空，不自动猜标签。

所有自动结果均为 `review_status: unreviewed`。`summary.json` 通过意味着字段、帧号、时间与文件一致，**不意味着标注准确**。

场景导出 schema 1.1 不再重复保存视频的 `duration_seconds`、`width`、`height`。数据准备清单和几何内部仍保留采样、校验与坐标计算需要的参数。对象观察仅保存 `mask_rle`，不再输出 `bbox_xyxy_norm`；显示框、匹配和左右关系计算时临时从掩码得到边界。旧对象文件仍可读取，关系计算以掩码为准。已有结果不会因更新代码自动改写。

## 跑完 5 个后先检查这些

1. 从每段视频选 3–5 个时刻，核对 `frame_index.json`、证据图片和对象掩码；检查是否漏检、重 ID、身份交换。
2. 看 `objects_3d.json` 中静态目标的位置是否随相机移动明显漂移；查看动态目标速度拟合残差和拒绝记录。深度错误、位姿错误和分割错误应分别记录。
3. 手工复核少量左右／远近问题，记录通过率与失败原因，再决定是否扩展到 50 段。人工记录另存为 `review.json`，避免覆盖自动输出。

比较策略时使用相同视频、相同 QA 数量和相同训练预算。这里先验证标注质量，不自动增加数据量或调整模型架构。

## 单独运行和验证

```bash
# 只看几何计划，不导入 CUDA 模型、不下载权重
python -m spatial_pilot.geometry --config configs/pilot5.json --dry-run

# 分阶段运行，均在仓库根目录执行
.venv-geometry/bin/python -m spatial_pilot.preflight --config configs/pilot5.json
.venv-geometry/bin/python -m spatial_pilot.geometry --config configs/pilot5.json
.venv-objects/bin/python -m spatial_pilot.objects --config configs/pilot5.json
.venv-geometry/bin/python -m spatial_pilot.relations --config configs/pilot5.json
.venv-geometry/bin/python -m spatial_pilot.validate --config configs/pilot5.json

# CPU 测试，不安装几何模型
python -m pip install -e '.[test]'
python -m pytest -q
```

几何阶段会重新计算；失败后可从失败阶段重跑。更改几何采样或模型后，应重新运行对象与关系阶段，不能复用旧标注。详细说明：[安装与几何](docs/H100_SETUP.md)、[数据获取](docs/DATA.md)、[对象跟踪](docs/OBJECTS.md)、[字段约定](docs/INTERFACES.md)。

## 来源与许可

方法参考 [SpatialVID 官方仓库](https://github.com/NJU-3DV/SpatialVID)，视频来源于 [Sekai](https://github.com/Lixsp11/sekai-codebase) 的 Walking 数据与清单记录的公开视频镜像。本仓库不复制课程仓库的训练代码，不包含私有密钥、视频、模型权重或真实 GPU 标注结果。

本仓库新增代码采用 MIT 许可。SpatialVID、Depth Anything、UniDepth、Mega-SAM、RAFT、Grounding DINO、SAM 2 及视频各自遵循原作者的许可；本仓库的 MIT 不重新授权第三方资产。SpatialVID 使用的 UniDepth 代码标有 CC BY-NC 4.0。具体上游版本见 [configs/upstream-lock.json](configs/upstream-lock.json)，对象模型版本随 `objects.json` 输出。
