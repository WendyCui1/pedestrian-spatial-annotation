# 准备五段 Sekai 视频

从仓库根目录运行。需要 Python 3.10 和支持 `libx264`、`-fps_mode` 的 FFmpeg。可用 `--ffmpeg /path/to/ffmpeg` 指定可执行文件。

```bash
python -m spatial_pilot.prepare --config configs/pilot5.json
```

默认从 `manifests/pilot5.json` 指定的 Hugging Face 社区镜像 revision 读取 ZIP 索引和五个 MP4 成员。下载要求 HTTP 206 和精确的 `Content-Range`，按 ZIP CRC、预期文件大小及 SHA-256 验证成员。准备过程使用公开访问。如果镜像暂时不可用或需要访问权限，请从有权访问的来源提供对应原视频。

```bash
python -m spatial_pilot.prepare --config configs/pilot5.json --source-dir /path/to/originals
```

本地目录接受原始 `videoFile` 文件名或 `<sample_id>_<videoFile>`，以清单中的大小和 SHA-256 验证文件。准备好的源视频会在重跑时再次验哈希。发现已有源视频校验失败时，检查该文件并移出准备目录，随后重跑。

| 路径 | 内容 |
| --- | --- |
| `data/pilot5/source/<sample_id>.mp4` | 原始 1280×720 HEVC 视频，字节与固定清单一致，供几何与实例处理使用 |
| `data/pilot5/videos/<sample_id>.mp4` | 640×360、30 FPS、60 秒、1800 帧的 H.264 MP4，yuv420p，无音轨 |
| `data/pilot5/manifest.json` | 来源 URL、视频时间范围、固定镜像和 ZIP 成员，以及准备好的相对路径和编码副本校验值 |

FFmpeg 对编码副本完整解码并检查帧数、时长、分辨率、编码、帧率和音轨。准备完五段后写出清单，其中 `source_path` 和 `video_path` 都相对于 `data/pilot5`。转码覆盖整段视频，标注使用片段内时间，源视频的起止时间保留在清单里。重跑时会复用与已有清单匹配且哈希一致的训练副本。
