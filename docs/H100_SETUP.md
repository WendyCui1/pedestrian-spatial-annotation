# 单张 H100 80 GB 几何标注

建议使用 Ubuntu 22.04 或 24.04 x86_64、Python 3.10、CUDA Toolkit 12.6（包含 `nvcc`）、支持 CUDA 12.6 的 NVIDIA 驱动、C++ 编译器、Git、curl 和FFmpeg 5.1 或更新版本。编译器需在 CUDA Toolkit 的支持范围内，Ubuntu 22.04 可用 GCC 11。Python 3.10 需要能创建 venv。安装和数据下载需要访问 PyTorch、PyG、PyPI、GitHub、Hugging Face 和 Google Drive。权重约 2.8 GB，另需为两套虚拟环境、原视频、含逐帧深度的输出和单片临时数组留出磁盘空间。建议预留 40 GB 可用磁盘并使用有充足主存和临时存储的机器。

在仓库根目录运行：

```bash
nvidia-smi
nvcc --version
CUDA_VISIBLE_DEVICES=0 bash scripts/setup_h100.sh
bash scripts/download_geometry_weights.sh
.venv-geometry/bin/python -m spatial_pilot.prepare --config configs/pilot5.json
CUDA_VISIBLE_DEVICES=0 .venv-geometry/bin/python -m spatial_pilot.geometry --config configs/pilot5.json
```

用 `PYTHON_BIN=/path/to/python3.10` 指定 Python。选择其他 GPU 时替换 `CUDA_VISIBLE_DEVICES=0`。安装脚本使用 `.venv-geometry` 和 `.venv-objects` 两套环境，几何依赖的 xFormers、torch-scatter 和自定义 CUDA 扩展与对象环境隔离。两套环境的 PyTorch 都使用 cu126 构建。无需安装 PaddlePaddle 或 GPU 版 FFmpeg。模型和源码固定信息见 [upstream-lock.json](../configs/upstream-lock.json)。

`setup_h100.sh` 编译跟踪扩展并用单个 CUDA 齐次变换检查 LieTorch。脚本终止且扩展未安装时，先确认 CUDA Toolkit、宿主编译器、GPU 可见性和错误日志，再重新运行。权重下载验证固定字节数以及上游公布的 SHA-256 或 Git blob ID。RAFT 使用 SpatialVID 指定的 Google Drive 文件，公开下载只提供字节数，脚本还检查 PyTorch checkpoint 文件头。下载失败时会保留错误退出状态。

## 运行方式

CPU FFmpeg 根据原片 PTS 在 5 Hz 时间格上选择最近的真实源帧。每个 60 秒样本选取约 300 张 720p JPEG，保留每帧的解码顺序索引与原片内 PTS。一个完整样本依次执行 Depth Anything V2、UniDepth V2、MegaSAM/DROID 跟踪、RAFT 光流、CVD。两个深度模型走上游单图片入口，五个阶段在单 GPU 上分别运行，阶段结束即释放进程显存。阶段错误会中止命令并显示上游日志。重新执行几何将计算全片，成功覆盖后需重新生成该片的对象与关系。输出以跟踪阶段按比例缩放并裁齐到 8 的倍数后的图像网格为准，每张 JPEG 与相应深度和像素内参对齐。

## 输出尺度与上游适配

- CUDA 扩展的两组显式架构参数从上游的 SM61–SM89 改为 SM90。PyTorch 扩展构建在显式指定 `-gencode` 时会跳过 `TORCH_CUDA_ARCH_LIST` 的自动架构选择。
- 跟踪保留上游用于初始化深度的整片 `normalize_scale`。当上游以 `normalized_depth = normalize_scale / aligned_disparity` 初始化几何时，导出在同一坐标约定下将 CVD 深度和相机平移均除以该正尺度。以第一帧相机作为世界参考，结果仍为 UniDepth 锚定的尺度估计。世界上方向未知。
- 上游 CVD 的两个循环在固定提交中把反向传播与 Adam 更新缩进到了循环外。适配把更新放回各自循环，实际执行源码指定的 100 次尺度/偏移更新和 400 次深度更新。CVD 输出在优化使用的正视差范围内取倒数并保留 float32。CVD 用 `Z × inv(K) × [u, v, 1]` 反投影，导出的深度是轴向 Z。
- 输出为 `geometry.npz`、`geometry.json`、`frame_index.json`、`frames/`。同一 clip 的图像、深度、内参、姿态和源帧时间数目必须吻合。缺帧、无效的内参、非有限视差导致的无效深度、非刚体旋转或缺失跟踪产品会报错。通过这些结构检查是后续模型质量复核的前提。

CPU 验证覆盖全段采样、帧数校验、首相机参考系以及一致缩放。当前开发机器没有 CUDA，H100 上五段端到端速度、峰值显存和标签质量仍待试跑。CVD 对完整序列进行优化，长片段会增加光流与优化的内存占用和运行时间。遇到 CUDA OOM 或跟踪失败时，保留报错并记录样本和阶段。
