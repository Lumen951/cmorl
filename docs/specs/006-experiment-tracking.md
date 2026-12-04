# SPEC-006：实验配置、训练轨迹与本地查看

状态：轻量记录、可选归档与 FTN 短时接入已实现。日期：2026-12-03。

用户要求使用 Git 记录源码，因此已移除源码复制能力及其配置开关。实验目录保存数据与版本元信息；checkpoint、权重直方图和逐偏好详情仍默认关闭，按需开启。旧运行保留，不能因此自动删除历史产物。

## 范围与现有规格的关系

实现 [SPEC-005](005-open-source-workflow.md) 的 D1 记录能力，不执行其中 GitHub 发布、hooks 或 CI。在线训练和 FTN 接入沿用 [SPEC-004](004-core3-neuron-recycling.md)；FTN 环境接入不自动意味着已经完成忠实 CORE3 复现。

输入配置使用 TOML，保存到 `configs/`；每次运行另存完整解析参数和 SHA-256。保留旧 JSON 摘要兼容性，但不能依赖训练结束后一次写 JSON 来记录轨迹。

[SPEC-008](008-ftn-diagnostics.md) 增量加入默认关闭的 diagnostics 配置与 evaluation/diagnostics.jsonl，保存固定偏好路径、补全审计及真实 Avalanche 评价/拟合结果。它不改变本规格的源码、checkpoint 或历史结果保存规则。

## 产物协议

每次运行独占新目录 `runs/<run-id>/`，已有目录拒绝使用。目录包含：

- `manifest.json`：状态、时间、配置哈希、代码来源、设备/依赖、进度、产物相对路径与哈希。
- `config.resolved.toml`：配置、环境来源、阶段日程与指标口径；不作为训练 replay。
- manifest 记录 Git commit、dirty 状态与代码文件哈希；不创建 `sources/`，也不提供源码快照开关。正式结果使用已提交且干净的版本；脏工作区运行只用于排查，文件哈希不能恢复未提交代码。Git 尚无首次提交时记录空 commit，不使日志初始化失败。
- `train/scalars.csv`：逐更新 loss、阶段/交互/更新坐标、逐 episode 可见奖励、定期神经元统计；仅训练可见信息。
- `train/events.jsonl`：阶段变化与神经元替换索引、操作扰动。
- `evaluation/scalars.csv`：默认保存固定偏好集合的汇总效用/regret。完整逐偏好 `evaluation/records.jsonl` 仅在 `detailed_evaluation=true` 时保存；均属特权评价，不能当作训练数据。
- `checkpoints/stage-*.pt`：仅在 `checkpoints=true` 时保存阶段末模型、target、优化器、replay、CBP 年龄/效用/预算、各 RNG；不保存 live Python module。
- `tensorboard/`：本地事件文件，用同一环境交互坐标看训练与评价。训练 loss 的 CSV 保留每次更新；TensorBoard 可按间隔降采样，不能声称记录了每一步全部张量。
- `summary.json`：只保存阶段末摘要、配置引用与实现限制，不重复完整曲线、叶奖励表和单元事件。显式 `--output` 仍可导出兼容的完整旧格式。

checkpoint 首版支持重新加载与数值一致的后续更新测试，但不提供中途断点 CLI 自动恢复；进程意外终止时只能保留最后成功写出的阶段快照。磁盘记录逐步 flush，失败/中断状态尽可能写入 manifest；强制杀进程或机器断电不能保证完成最后状态更新。

## 本地工具与绘图

默认提供 TensorBoard，用于训练期间查看标量曲线和参数文本；权重直方图仅在 `weight_histograms=true` 时保存，服务只绑定回环地址。Avalanche 自带 TensorboardLogger，可用于既有监督诊断；在线 RL 通过同一事件格式记录自定义 MORL 指标。TensorBoard 不替代 CSV、配置与 checkpoint。

MLflow 可在后续需要检索大量运行时另接本地 SQLite 后端；本次不安装 MLflow/W&B，不联网上传实验。绘图从 CSV 重建，输出 PNG/SVG/PDF 与对应统计表。旧 JSON 可导出已有阶段评价，但不能补造未保存的逐更新 loss、权重或训练轨迹。

方法颜色、线型与标记固定。不同环境、日程、评价口径或非方法配置不兼容时拒绝混合比较。多个独立 seed 才统计误差带；重复同 seed 不算独立实验。已遇全集随维数变化的平均值按阶段分段展示，固定旧目标组可纵向比较。单 seed 图明确标记，无显著性结论。

## FTN 接入增量

正式 FTN-7 使用固定来源和 SHA-256 校验的外部奖励资产，源码文本只经 AST 字面量解析，不执行；下载需显式调用入口，存入 `runs/assets/`，不写进项目源码。环境复用奖励 mask 和树转移，目标顺序、深度与奖励按官方表验证。训练采用坐标状态、目标 ID/偏好 GRU、向量动作头和表格奖励补全；尚未对齐的训练时序、预算或配置显式记录。

首次验收执行短时 FTN 接入和记录工具验证；2026-12-04 按用户明确授权完成单种子 70k 步基线校准，见 [校准记录](../changelog/2026-12-04-ftn-calibration.md)。500k 步正式实验与多种子整批仍未启动。

## 验收

1. TOML 可完整配置现有训练参数，未知字段或非法值拒绝；保存解析配置与哈希。
2. 不覆盖旧 run；成功、异常和可捕获中断分别记录状态，已写指标可直接读。
3. 实际标量能由 TensorBoard event reader 读出，CSV 坐标与数值一致；日志开关不改变模型数值。
4. checkpoint 在同架构重建后恢复模型、优化器、replay、RNG 和回收器；同一后续更新给出相同结果。
5. 正式 FTN 奖励资产校验、坐标、五阶段 mask、表格记忆持久性均有测试。
6. 生成并目视检查短时运行图，附表可重建；旧 JSON 只导出已有评价并注明缺失。

关联：[运行约定](../runbook/README.md)、[架构](../architecture/README.md)、[来源](../vendor/README.md)。
