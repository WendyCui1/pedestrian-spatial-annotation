# 七任务小基线

**2026-12-03 修正：此前 14 题未通过视觉验收。** 下面的生成规则描述候选构建，不能据此认定输出合格。现在 `qa auto/build` 导出 `qa_proposals.json`，训练 `qa.json` 保持空数组；只有独立验收后才写入 `accepted/qa.json`。完整运行方法和当前缺口见 [QUALITY_REPAIR.md](QUALITY_REPAIR.md)。

默认每场景每任务最多 2 题，5 个场景最多 70 题。先在每个任务内对有合格题的场景采用相同配额，再把各个有题任务的总数降到共同最小值；优先分配可用场景较少的任务，其余任务优先选总体题量较少的场景，MCA 答案字母单独循环均衡。不复制问题填补短缺。缺失任务/场景明确记录，不能把部分覆盖称为七任务完整数据集。

## 现有结果直接生成候选，无需重跑几何

当前默认采用自动筛选，将不触边且面积足够作为完整出现的近似条件，不再等待人工 confirmed。直接执行：

```bash
python -m spatial_pilot.qa auto --input-root /path/to/results --qa-root outputs/baseline_auto
```

输出 `qa_proposals.json`、候选预览 `qa_preview.txt`、`summary.json`、`auto_selection/` 和 `unified_scenes/`。自动实例仍保留 `confirmed: false`，用 `qa_eligible: true` 和 `visibility_status: auto_filtered` 标明候选用途。自动模式补齐实例关联、静态性、向上方向、可见表面三维框与轨迹路线；这些估计只能产生提案。语义错误、完整尺寸证据缺失和非人工路线会被独立验收拒绝。方法见 [AUTO_METADATA.md](AUTO_METADATA.md)。设置 `qa.auto_complete_metadata: false` 可保留只使用原有元信息的自动模式，供消融实验使用。

对象用同一参考帧中的类别和从左到右序号定位；参考帧是自动筛选的完整出现候选，并非首次出现时间。出现顺序的四个选项必须引用同一帧，避免不同引用时间提示答案。漏检、误检或跟踪分裂仍可能使引用和答案出错，因此所有 QA 均标为未审核伪标签。

## 可选：人工确认模式（用于后续对比实验）

从仓库根目录执行（将 /path/to/results 替换为压缩包解压后的 results 文件夹）：

```bash
python -m pip install -e '.[test]'
python -m spatial_pilot.qa prepare --input-root /path/to/results --qa-root outputs/baseline
# 编辑 outputs/baseline/reviews/sample_*.json，核查后才改 confirmed
python -m spatial_pilot.qa build --input-root /path/to/results --qa-root outputs/baseline
```

prepare 每场景最多选 24 个对象轨迹供复核，按类别轮转、优先选择较大的不触边掩码。重复 prepare 保留已有人工文件。选取数量是工作量上限，**不是场景里物体数量**；需要完整盘点某个类别时，应补入遗漏实例。

结果：

- `reviews/sample_*.json`：人工确认文件，初始全部 `confirmed: false`。
- `unified_scenes/sample_*.json`：少量已确认实例及其三维采样点、首次出现时间、完整框和人工路线。
- `qa_proposals.json`：少量、均衡抽样的候选 QA，带选项、基本事实和证据；还须独立验收。
- `summary.json`：候选题量、缺失条件、抽样参数、源输入指纹。当前阶段 `status: awaiting_semantic_and_task_acceptance`，训练 `qa.json` 为空是预期行为。

## 如何确认对象

一个 review 对象形如：

```json
{
  "instance_id": "obj_0001",
  "tracklet_ids": ["obj_0001"],
  "category": "person",
  "reference": "视频开头右侧穿红衣的人",
  "confirmed": false,
  "static": false,
  "full_view_frame_id": 0,
  "bbox3d": null
}
```

`reference` 初始留空，请填写不含答案的外观描述；`proposal_description` 仅辅助复核，不能直接作为题目描述。尤其出现顺序题不要把首次出现时间写入选项。

检查该帧和周围帧，确认对象完整、没有出画截断或遮挡、描述能唯一指代、轨迹身份一致，才把 confirmed 改为 true。不触边是必要的自动候选条件，不能代替遮挡判断。无法确认就保留 false。对象只须在整个视频中至少完整出现一次；首次出现时间仍从所有归属轨迹中按面积阈值计算，不是“首次完整出现”。

同一物体被拆成多条轨迹时，将这些 ID 放进同一个 `tracklet_ids`，删除重复实例记录。不要把多个真实物体合并。类别必须一致。确认不可移动的静态物体后，才设置 `static: true`；跨时间空间比较需要它。

`complete_categories` 中的类别表示**整个视频中该类别的全部真实实例已经盘点、正确去重，而且每一个至少完整出现过一次**。不能只审核抽样列表后就填这个字段。对象计数和“唯一对象”判断都依赖它。若该类别还有不完整实例，就不要把它放入 complete_categories。

`world_up` 是统一世界坐标系中的向上单位方向，需要几何依据或人工标定；不得根据画面上方直接填写。缺失时跳过相对方向。

对象尺寸需要 `bbox3d: {"extent": [长, 宽, 高], "confirmed": true}`，单位米；这三个边长必须来自完整对象的三维定向框。可见表面点云的范围不能冒充完整框，没有则保留 null。

## 七个任务的规则（人工确认模式）

下表是人工模式的严格依据要求。默认自动模式使用估计的实例盘点、静态性和向上方向；对象尺寸明确使用可见表面 OBB 代理，路线使用已走过的相机轨迹。两种模式均保留来源标记，不能把自动元信息当作人工确认。

| 任务 | 答案类型 | 条件与计算 |
|---|---|---|
| object_count | NA | 完整盘点后的物理实例数；必须大于 1 |
| relative_distance | MCA | 主体类别唯一；四个选项是四类对象，同类多实例取最小采样表面距离；任意两项距离过近则丢弃 |
| relative_direction | MCA | 唯一的静态参照对象 A/B/C；站 A 面向 B 判断 C 的前/右/后/左；需要 world_up，排除距离越界和靠近方向边界 |
| appearance_order | MCA | 四个已确认对象第一次掩码面积超过阈值的时间；任意两项时间过近则丢弃 |
| object_size | NA | 唯一对象完整三维框的最长边，不使用可见表面范围替代 |
| absolute_distance | NA | 各掩码有效深度像素中均匀无放回采样，投影到统一坐标，取点对最小欧氏距离；不同帧只比较已确认静态对象 |
| route_planning | MCA | 人工路线，独特起点/终点和路标，2–5 个动作，一处转向替换为 [请填写] |

NA 也保存四个选项和字母答案。默认数值干扰项在真值的 0.5–2 倍内采样，保留两位小数；计数使用正整数。两选项差必须大于较大值的 15%，否则重采样，仍不成功就跳过。保存未取整的 raw_value 便于检查。

默认参数（均可配置，不声称是某个 benchmark 官方常数）：首次出现面积 >100 像素；完整出现候选面积至少 100 像素、离画面边缘至少 2 像素；首次出现时间差至少 1 秒；表面采样最多 128 点；相对方向任意两对象距离 0.5–50 米、离角度分界至少 15°。候选题每场景每任务最多暂存 40 条，只导出均衡后的少量 QA。

尺度来自单目模型，仍是 estimated。绝对距离是采样的可见表面距离估计，不是精确完整物体表面真值。相对方向使用静态可见表面锚点。生成的 QA 仍为 `qa_unreviewed`；候选必须通过独立验收后才能进入当前训练出口，不能把旧候选的题型覆盖当成验收通过。

## 人工路线示例

在 review 的 routes 中添加（替换为已确认且类别唯一的真实 instance_id）：

```json
{
  "confirmed": true,
  "start": "bench_1",
  "end": "door_1",
  "start_facing": "lamp_1",
  "actions": [
    {"action": "turn", "direction": "left"},
    {"action": "forward", "target": "door_1"}
  ]
}
```

允许 `turn: left/right/back` 和 `forward: target`。最后一个动作必须前进到终点；至少一次转向。`start_facing` 指定初始面向的唯一对象，避免没有初始朝向却询问左右。程序只将第一处转向挖空，每条路线最多生成一道题。四个选项为左、右、后、无需转向；第四项仅为干扰项，不会被当作合法人工转向动作。路线能否通行、是否与视频一致由人工确认，程序不能判断障碍物。

## 评估

预测 JSON 是 `{ "question_id": "B", "另一个question_id": 3.2 }`：MCA 提交字母，NA 提交数值。NA 的字母答案仅用于多选版本，不混入数值评分。

```bash
python -m spatial_pilot.evaluate_qa \
  --qa outputs/baseline/accepted/qa.json --predictions predictions.json \
  --thresholds 0.05,0.10,0.15,0.20 --output outputs/baseline/evaluation.json
```

上述阈值仅示例，实验前固定所需阈值。MCA 为字母准确率。NA 对每题计算 `abs(pred-truth)/truth`，在每个给定阈值下判断是否命中，再对阈值和问题平均得到 MRA。缺失或无法解析的预测按错题计入分母；各任务单独报告，无样本时返回 null，不冒充零准确率。

## 对比实验

冻结源视频分组、review 文件、随机种子、每任务配额与评价阈值；同一源 YouTube 视频的片段归同一划分，避免训练/验证泄漏。当前 5 段只用于构建流程试验，没有自动生成训练/验证划分，也没有启动微调。比较数据来源、标注或清洗方法时，保持最终 QA 数量、任务构成和训练预算一致。

旧的密集关系导出仅供诊断，需显式运行 `bash scripts/run_pilot5.sh configs/pilot5.json --legacy-dense-relations`。现有 ZIP 和旧结果不会自动删除。

输入证据变化会使原 review 指纹失效。先备份旧 reviews，再对新输入执行 prepare 并重新审核；不应复制旧 confirmed 标记绕过检查。
