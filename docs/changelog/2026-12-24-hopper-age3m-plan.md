# 2026-12-24 Hopper 阶段 2 后的同相位 3M 年龄扩展（启动记录）

本次在[阶段 2 记录](2026-12-24-hopper-phase2-age-comparison.md)之后决定下一步研究。阶段 2 在 seed 101 的 H2／H3 50k 配对中没有观察到 H3 学习更慢，但两条父历史的最近任务不同：H2 最近练 `energy/low`，H3 最近练 `low/forward`。因此当前结果既不能确认年龄效应，也不能排除最近任务带来的迁移差异。按[复现准备](../wiki/blue-print/hopper-plasticity-reproduction-plan.md)第 2 节的规则，短年龄阶梯没有出现差异时不继续堆同一 50k 预算，而是在同一历史相位增加年龄。

## 研究问题与设计

接下来检验的问题是：在最近任务和阶段相位相同的条件下，继续训练到 3.0M 步的快照，是否比 1.5M 快照更慢学会新目标 `energy_jump`。为此从 seed 101 的 D3 快照 `stage_3_low_forward.pt`（1.5M 步，末阶段 `low_forward`）继续三段，每段 500k 步，顺序保持原三阶段循环：`forward_energy`（1.5M→2.0M）、`energy_low`（2.0M→2.5M）、`low_forward`（2.5M→3.0M）。这样 1.5M 与 3.0M 两个比较点都以 `low_forward` 结束，最近任务和阶段相位相同，年龄差为 1.5M 步；`jump` 仍未进入过训练。

三段续训配置分别是 [s4 forward_energy](../../configs/hopper-d3-age3m-s4-forward-energy-500k-s101.toml)、[s5 energy_low](../../configs/hopper-d3-age3m-s5-energy-low-500k-s101.toml) 和 [s6 low_forward](../../configs/hopper-d3-age3m-s6-low-forward-500k-s101.toml)。续训沿用 D3 的训练器配置、500k 阶段预算和评价节奏，只在 `[run]` 指定上一段快照与新输出目录，不启用配对覆盖；每段保存 `stage_4_forward_energy.pt`、`stage_5_energy_low.pt` 与 `stage_6_low_forward.pt`。

完成 3.0M 续训后，从 `stage_6_low_forward.pt` 启动 50k `energy_jump` 分支，配置为 [hopper-age3m-energy-jump-50k-s101.toml](../../configs/hopper-age3m-energy-jump-50k-s101.toml)。该分支使用与阶段 1／2 相同的干净协议：`paired_seed=20261224`、偏好混合 0.4 精确当前两目标／0.4 已遇网格／0.2 Dirichlet、每 5k 保存快照、固定面板种子 9300～9319。之后把它与阶段 2 的 1.5M H3 分支在相同种子和偏好上比较。

## 预注册指标与判定

主指标仍是 `energy_jump` 各半偏好在固定面板上的 `mean_jump`、平均长度、jump 增量与增量梯形 AUC／每步；达标门槛沿用 `mean_jump>0` 且平均长度不低于 400。旧偏好继续报告 `forward_energy` 0.5／0.7、`energy_low` 与 `low_forward` 的中点长度和 low 回报。

判定预先分为三种情况：如果 1.5M 分支过门槛而 3.0M 在 50k 内未过门槛，记为候选年龄相关学习困难；如果两者都过门槛但 3.0M 的增量 AUC 更低或首次达标更晚，记为候选学习变慢；如果 3.0M 的曲线相近或更高，则在这个同一相位、单种子、50k 窗口内仍未检出年龄劣势。无论结果如何，这只提供 seed 101 的一个同顺序比较，不能代替 seed 102、交换任务顺序或更长历史的复现。当前只启动续训与分支，尚未看到 3.0M 结果，也未启动学习率、Adam 重置或 CBP 对照。

## 运行位置

续训与分支按顺序写入 `runs/hopper-d3-age3m-s4-forward-energy-500k-s101`、`runs/hopper-d3-age3m-s5-energy-low-500k-s101`、`runs/hopper-d3-age3m-s6-low-forward-500k-s101` 与 `runs/hopper-age3m-energy-jump-50k-s101`。前三个运行目录各自保存配置解析、manifest、训练标量和阶段快照，最后的分支保存 50k 检查点。结果完成后再补固定面板、分析表和结论。


## 运行进度检查

截至本次检查，前两段续训已完成：`forward_energy` 到 2.0M，末点滚动评价 forward +577.9、energy +2488.2、长度 500；`energy_low` 到 2.5M，末点滚动评价 energy +288.8、low +301.5、长度 68.8。第三段 `low_forward` 正在从 2.5M 继续，日志已到 2.845M 步，预计约 3.13M 左右；之后还需运行 3.0M 快照的 50k `energy_jump` 分支。续训仍是同一后台任务，未启动其他训练。

## 22:39 的进度与预计完成时间

截至 2026-12-24 22:39，前两段已完成并写入 completed manifest：`forward_energy` 用 1,660 秒完成 500k 步，`energy_low` 用 1,729 秒完成 500k 步。第三段 `low_forward` 已完成约 365k／500k，按最近约 167 步／秒估算剩余约 13.5 分钟，预计 22:52 左右结束；之后 50k `energy_jump` 分支按前两次 50k 运行的 300～330 步／秒估算需 2.5～3 分钟，预计 22:55～22:56 完成。若评测较密集则可能顺延数分钟。

从已有标量看，续训段的状态与首轮 D3 不同：2.0M 的 `forward_energy` 末点滚动评价 forward +577.9、energy +2488.2、长度 500；2.5M 的 `energy_low` 末点 energy +288.8、low +301.5、长度 68.8；正在运行的 2.85M～2.86M `low_forward` 评价大多只有十几到四十几步的短局，只有个别点出现 500 步。首轮 D3 的同阶段末点则分别是 `forward_energy` 长度 79、`energy_low` 长度 19、`low_forward` 长度 20.8。这些滚动评价只来自各段的 3 局单种子，不能替代 9300～9319 固定面板，也提示 3.0M 快照与 1.5M 快照的起点状态并不等价；在固定面板结果出来前，不能先推断年龄方向。

22:48 巡检：第三段已到 2,950,000 步，距 3.0M 约 50k 步，预计 22:53 左右完成。滚动评价在 2.94M～2.95M 仍以 10～53 步短局和负回报为主，训练损失同时偏高，说明 `low_forward` 末段本身并不稳定，不能把这一段行为直接与首轮 D3 末点相减来推断年龄。最终仍以固定面板为准。

22:58 起运行已全部完成：三段续训和 50k 分支都写入 completed manifest，50k 分支生成 `stage_7_energy_jump.pt` 与 `summary.json`。固定面板与年龄比较结果见[3M 结果记录](2026-12-24-hopper-age3m-results.md)；本页保留为启动与预注册依据。