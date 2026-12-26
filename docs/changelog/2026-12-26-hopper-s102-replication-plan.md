# 2026-12-26 Hopper seed 102 同相位年龄复现（启动记录）

本次按[3M 结果记录](2026-12-24-hopper-age3m-results.md)与[复现准备](../wiki/blue-print/hopper-plasticity-reproduction-plan.md)继续执行。seed 101 在 1.5M 与 3.0M 的同相位、同 `low_forward` 末段比较中出现了候选年龄相关学习变慢，但当时只有单种子，且 3.0M 分支的起点行为和旧偏好分布不同。规格要求在单个 seed 的方向比较后，先用 seed 102 检查可重复性，再决定是否进入学习率、Adam 重置或 CBP 对照。

## 预注册设计

从零训练 seed 102 的同顺序父历史，共 3.0M 步，每 500k 切换一次阶段，顺序重复两轮：`forward_energy → energy_low → low_forward → forward_energy → energy_low → low_forward`。这样 1.5M（第 3 阶段末）与 3.0M（第 6 阶段末）都以 `low_forward` 结束，最近任务和阶段相位相同；训练器配置、阶段预算和评价节奏与 seed 101 的 D3 历史一致。配置为 [hopper-d3-age3m-history-s102.toml](../../configs/hopper-d3-age3m-history-s102.toml)。

历史完成后，从三个父快照分别运行 50k `energy_jump` 分支，均使用与阶段 1／2 相同的干净协议：`paired_seed=20261224`、偏好混合 0.4 精确当前两目标／0.4 已遇网格／0.2 Dirichlet、每 5k 保存检查点，固定面板种子仍为 9300～9319。三个分支分别是 [1M（阶段 2）](../../configs/hopper-s102-1m-energy-jump-50k.toml)、[1.5M（阶段 3）](../../configs/hopper-s102-1p5m-energy-jump-50k.toml) 和 [3.0M（阶段 6）](../../configs/hopper-s102-3m-energy-jump-50k.toml)。

## 判定指标

主复现比较是 seed 102 的 1.5M 与 3.0M 分支，次要是 1M 与 1.5M 分支。固定面板门槛沿用 `mean_jump>0` 且平均长度不低于 400；同时报告 jump 增量、增量梯形 AUC、首次达标步数、末点 jump／energy／length／height、配对种子差异，以及 `forward_energy` 0.5／0.7、`energy_low`、`low_forward` 的旧偏好保持和偏好覆盖。

若 seed 102 的 1.5M 未学会 `energy_jump`，按规则记录为场景或种子未校准，不据此判断年龄。若 1.5M 过门槛且 3.0M 再次出现首次达标更晚、增量 AUC 更低或末点更低，则记作跨两个同顺序种子的候选年龄相关学习变慢；若两条曲线相近或 3.0M 不慢，则记录为 seed 101 的方向未在 seed 102 复现。无论结果如何，下一步在复现结论出来前不启动学习率、Adam 重置或 CBP；这些对照只在跨种子方向稳定后按规格进入。

## 运行位置

父历史写入 `runs/hopper-d3-age3m-history-s102`，三个分支分别写入 `runs/hopper-s102-1m-energy-jump-50k`、`runs/hopper-s102-1p5m-energy-jump-50k` 与 `runs/hopper-s102-3m-energy-jump-50k`。四个运行都会保存配置解析、manifest、训练标量、检查和摘要；完成后用固定面板脚本评价 11 个检查点，再用分析脚本分别比较 1M 对 1.5M 与 1.5M 对 3.0M。

## 完成情况

父历史和三个分支都已完成，固定面板与比较表也已生成。完整结果、配对种子差异、旧偏好表与限制见 [seed 102 结果记录](2026-12-26-hopper-s102-results.md)。
