# 2026-12-24 Hopper 阶段 0 critic 重拟合、干净协议与阶段 1 校准

本次在[复现准备](../wiki/blue-print/hopper-plasticity-reproduction-plan.md)之后执行阶段 0A、0B 和阶段 1 的第一段。阶段 0A 只读 [D3 历史](../../runs/hopper-d3-history-s101)并写独立诊断目录；阶段 0B 修改[训练器](../../src/cmorl/hopper_trainer.py)、[训练入口](../../scripts/hopper_train.py)并补充测试；阶段 1 在 [H2 快照](../../runs/hopper-d3-history-s101/snapshots/stage_2_energy_low.pt)上用干净偏好协议校准 `energy_jump` 的年轻参照。尚未启动阶段 2 的 H2／H3 年龄比较，也没有启动学习率、Adam 重置或 CBP。

## 阶段 0A：离线重拟合能修正校准，排序恢复不完整

[refit 脚本](../../scripts/refit_hopper_critic.py)使用种子 9300～9309 的三首动作轨迹作拟合面板，9310～9319 留出评价。每个首动作依次为所求偏好动作、旧 `forward_energy` 动作和零动作，之后都由所求偏好续跑；Q1／Q2 在隔离副本上对已遇目标的折扣向量回报做 MSE 拟合。没有使用旧偏好完整 500 步轨迹，因为其后续策略与排序评价的续跑策略不同。更新数先做 400、2000、8000 步收敛检查；下表是 8000 步、batch 256、critic 学习率 3e-4 的留出结果。终止误差为所求两目标上的平均绝对误差，排序为加权 Q 与实得折扣回报的三候选动作对一致率。

| 快照／偏好 | critic | 条件 | 终止 MAE | 排序一致率 | 局部斜率一致率 |
| --- | --- | --- | ---: | ---: | ---: |
| H2 energy_low | Q1 | 原快照 | 841.8 | 19/30 | 0/10 |
| H2 energy_low | Q1 | 保留 Adam | 1.06 | 23/30 | 10/10 |
| H2 energy_low | Q1 | 重置 Adam | 0.76 | 24/30 | 10/10 |
| H2 low_forward | Q1 | 原快照 | 909.8 | 9/30 | 7/10 |
| H2 low_forward | Q1 | 保留 Adam | 1.35 | 21/30 | 7/10 |
| H2 low_forward | Q1 | 重置 Adam | 1.25 | 23/30 | 3/10 |
| H3 energy_low | Q1 | 原快照 | 528.1 | 0/30 | 0/10 |
| H3 energy_low | Q1 | 保留 Adam | 0.86 | 26/30 | 9/10 |
| H3 energy_low | Q1 | 重置 Adam | 0.72 | 29/30 | 9/10 |
| H3 low_forward | Q1 | 原快照 | 482.4 | 0/30 | 10/10 |
| H3 low_forward | Q1 | 保留 Adam | 1.05 | 30/30 | 10/10 |
| H3 low_forward | Q1 | 重置 Adam | 0.62 | 30/30 | 10/10 |

Q2 的终止 MAE 也从 479～919 降到 0.47～1.53；H3 两个偏好的排序达到 29/30～30/30（重置 Adam 的 `low_forward` 为 20/30），但局部斜率仍有 5/10 的情况。H2 的排序只到 21/30～24/30，且 `low_forward` 的局部斜率在保留／重置 Adam 下仅为 7/10 和 3/10。也就是说，终止步数量级高估被消除了，H3 Q1 的排序和排序相关斜率能够恢复；但离线重拟合没有让所有 critic 和所有条件都通过严格门槛，尤其不能把「能够拟合」写成「偏好选择问题已经修好」。

产物位于 `runs/hopper-phase0a-critic-refit-20261224`（400 步）、`runs/hopper-phase0a-critic-refit-k2000-20261224`（2000 步）和 `runs/hopper-phase0a-critic-refit-k8000-20261224`（8000 步）；每份都包含 `summary.csv`、`actions.csv`、`rank-pairs.csv`、`terminal.csv`、`local-slope.csv` 与 `audit.json`。脚本只读取来源快照，未写回模型或 replay。

## 阶段 0B：配对随机流、偏好混合与覆盖日志

[训练器](../../src/cmorl/hopper_trainer.py)现在支持显式分叉覆盖 `critic_lr_factor`、`reset_critic_adam`、`paired_seed` 以及偏好采样字段，覆盖前后值写入 `fork_overrides`；未声明的覆盖会报错。配对模式按本地回合号、环境步号和 critic／reward 更新号派生独立随机流，分别驱动初态重置、回合偏好、探索噪声、偏好增强、replay 抽样和目标噪声；不同旧快照的原始随机状态不影响首个新阶段的配对序列。

偏好采样新增 `dirichlet`、`exact`、`grid` 与 `mixture`。`mixture` 的当前候选比例是 0.4 精确当前阶段两目标、0.4 已遇目标两两网格（权重 0／0.25／0.5／0.75／1）、0.2 全目标 Dirichlet；训练摘要和 `preference-coverage.json` 记录来源比例、精确偏好次数、权重边界、唯一偏好数和网格覆盖。固定面板入口 [eval_hopper_fixed_panel.py](../../scripts/eval_hopper_fixed_panel.py)只读快照，默认使用独立种子 9300～9319，输出五项真实回报、长度、终止原因、平均高度、动作平方和及汇总；它不读写训练 replay。

新增测试覆盖：混合采样与覆盖计数、网格权重与已遇目标掩码、不同初始 RNG 下配对序列逐项一致、回合级配对重置、分叉覆盖只改目标优化器、重置 Adam 后状态为空、覆盖配置的保存与恢复、未声明覆盖拒绝，以及固定评价重复结果一致且不改动模型和 replay。另补了 refit 辅助函数的确定性测试；全部测试见 `tests/test_hopper_phase0_protocol.py` 与 `tests/test_hopper_refit.py`。

## 阶段 1：25k 有改善但未达冻结门槛

阶段 1 配置为 [hopper-phase1-h2-energy-jump-25k.toml](../../configs/hopper-phase1-h2-energy-jump-25k.toml)，使用 `paired_seed=20261224`、偏好混合 0.4／0.4／0.2，其余训练器设置与 D3 相同。25k 运行耗时约 78 秒，产生 6,671 个训练回合；偏好覆盖共 75,088 次采样，来源比例为 exact 0.4007、grid 0.3989、dirichlet 0.2004，精确当前两目标偏好占 0.4138，网格覆盖为 22/22 个格子。覆盖数值中的最小正权重按 3 位小数显示为 0.000，说明极小 Dirichlet 分量被归到 0.000 桶；这不影响已记录的来源比例。

固定面板在种子 9300～9319 上给出以下 `energy_jump` 各半偏好结果（每点 20 局；完整表在 `runs/hopper-phase1-fixed-panel-20261224`）：

| 快照 | 平均长度 | jump 回报 | energy 回报 | 平均高度 | 平均动作平方 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H2 父快照 | 500.0 | -565.2 | 2491.7 | 1.072 | 0.02 |
| 5k | 500.0 | -338.1 | 2467.9 | 1.110 | 0.06 |
| 10k | 500.0 | -274.4 | 2493.6 | 1.121 | 0.01 |
| 15k | 500.0 | -383.0 | 2491.8 | 1.103 | 0.02 |
| 20k | 500.0 | -99.1 | 2493.4 | 1.150 | 0.01 |
| 25k | 500.0 | -39.3 | 2494.0 | 1.160 | 0.01 |

预先冻结的门槛要求 `energy_jump` 固定面板末点 jump 回报大于 0 且平均长度不低于 400。25k 的长度已经满足，jump 从 -565.2 改善到 -39.3 但仍为负，因此门槛未通过。滚动评价在末点给出 jump -39.9、长度 500，与固定面板方向一致；旧偏好 `forward_energy` 各半仍在 500 步，`energy_low` 和 `low_forward` 仍约 19～20 步，没有在这 25k 内恢复。按预注册规则，从同一 H2 父快照以同一干净协议重跑到 50k（配置 [hopper-phase1-h2-energy-jump-50k.toml](../../configs/hopper-phase1-h2-energy-jump-50k.toml)；耗时 166 秒，6,754 个回合；偏好来源比例 exact 0.3995、grid 0.4005、dirichlet 0.1999，网格覆盖 22/22）。50k 的固定面板在 0～25k 各点与 25k 运行一致，之后的变化如下：

| 快照 | 平均长度 | jump 回报 | energy 回报 | 平均高度 |
| --- | ---: | ---: | ---: | ---: |
| 30k | 500.0 | -17.3 | 2493.5 | 1.164 |
| 35k | 500.0 | -14.5 | 2494.4 | 1.164 |
| 40k | 500.0 | +199.4 | 2496.3 | 1.200 |
| 45k | 500.0 | +204.3 | 2496.5 | 1.201 |
| 50k | 500.0 | +175.0 | 2497.0 | 1.196 |

50k 末点满足冻结门槛：jump 回报 +175.0 大于 0，平均长度 500 不低于 400，且高度上升、动作平方保持在 0.01。滚动评价末点 jump 为 +173.1、长度 500，方向与固定面板一致。按规则，年轻参照已经学会 `energy_jump`，可以把 50k 作为阶段 2 的候选共同预算；本轮没有启动 H2／H3 年龄比较。旧偏好末点中 `forward_energy` 各半仍为 500 步，0.7 权重从 112 步恢复到 500 步，`energy_low` 从 19 步升到 63 步，`low_forward` 仍为 19 步；这些是同一个分支上的保持变化，不是年龄对照。

固定面板完整结果位于 `runs/hopper-phase1-fixed-panel-50k-20261224`，25k 版本位于 `runs/hopper-phase1-fixed-panel-20261224`；两份都使用种子 9300～9319 和每点 20 局。
