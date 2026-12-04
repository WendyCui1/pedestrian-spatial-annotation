# H100 50 段视频接入

用户要求将当前 GitHub 仓库配置为可在其 H100 80GB 上处理已选的50段视频；代理不连接服务器。

采用独立 `configs/batch50.json`、`manifests/batch50.json` 与 `scripts/run_batch50.sh`，复用现有模型与QA流程，保留pilot5。清单从已验证本地来源生成，固定镜像revision、ZIP成员、原始大小和SHA256；50段均来自同一个part_0.zip。下载仍为HTTP Range，不提交视频。

选择复用原有脚本，而非复制整条流水线或改写默认5段配置，避免两套算法分歧及覆盖旧产物。独立data/batch50和outputs/batch50。支持SOURCE_DIR导入已有原视频；默认从公开镜像取回。

QA配额、全局均衡、候选与验收区分保持原样。默认生成候选；复核单独执行，不能承诺700道或七类达标。没有新增续跑调度、训练或远程连接。

验证清单50个ID和哈希、源码入口的批量路径与失败退出；本地可运行所有CPU测试与geometry dry-run。发布GitHub main；明确GPU全量推理由用户运行。
