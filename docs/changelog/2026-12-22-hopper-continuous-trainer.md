# 2026-12-22：MO-Hopper 连续控制训练器与 D1／D2 开发运行

本次实现 SPEC-025 的连续控制训练器候选，并完成 D1 链路检查与 D2 可学性探索。仍然只是开发诊断，不是方法结果；没有启动 1.5M 历史、CBP 分支或长程实验。

## 现有代码核对

- 此前没有连续控制训练器；FTN 训练循环均为自定义实现（`core3_probe.py`、`age_retention_probe.py`）。
- Avalanche 只出现在固定数据的监督探针中（`avalanche_probe.py`、`avalanche_diagnostics.py`、`decoupled_probe.py`），使用 `Naive`、`benchmark_from_datasets`、`EvaluationPlugin` 等，没有在线强化学习 strategy。
- 新的 `HopperTrainer` 目前是直接循环，尚未接入 Avalanche 自定义 strategy；后续生命周期调度仍按 SPEC-025 §8.5 处理。

## 实现

- `src/cmorl/hopper_trainer.py`：`HopperTrainerConfig`（SPEC-025 §8.1 候选：2×256、batch 256、lr 3e-4、gamma 0.99、tau 0.005、每环境步一次 critic 更新、每两次 critic 更新一次 actor 更新、10k 预热，开发配置可覆盖）；`HopperReplay`；`VectorCritic` 双 critic 与 target（按偏好加权的 Q 选择 min）；`MultiObjectiveRewardModel`（共享编码器、状态头与每目标奖励头，只监督可见目标；第一阶段后冻结编码器与状态头，只训练当前目标头）；`set_stage` 清空 replay 并累积 `encountered`；偏好只在已遇目标上采样；TD3 目标策略平滑与软更新；`evaluate` 用独立环境做贪心、只报告可见目标的确定性评价。
- `scripts/hopper_train.py`：读取 TOML 配置，写入 `RunTracker` 目录（`tensorboard/`、`train/scalars.csv`、`live/actor.pt`、`summary.json`），支持 `--eval-every`／`--eval-episodes`。
- `configs/hopper-d1-link.toml`、`configs/hopper-d2-learn-forward-energy.toml`、`configs/hopper-d2-learn-jump-energy.toml`。
- `tests/test_hopper_trainer.py`：10 项测试覆盖 replay、阶段切换清空与冻结、偏好只覆盖已遇目标、奖励补全（可见真实、旧目标预测、未来目标为零）、更新有限且参数移动、冻结后编码器不变、学习循环的更新计数，以及截断不写入终止 bootstrap 标志。

## D1 链路检查（run: `runs/hopper-d1-link-s101`）

- 配置：种子 101，`forward_energy`，10,000 环境步，256 步预热，4 线程。
- 结果：9,744 次 critic 更新、4,872 次 actor 更新、9,744 次 reward 更新，160 个 episode，58.7 秒（约 170 环境步/秒）；`tensorboard/` 事件文件、`live/actor.pt` 与 `train/scalars.csv` 均已写出，`manifest.json` 状态为 `completed`。
- 限制：这是链路检查，不构成学习效果结论。

## D2 可学性探索（种子 101，各 100,000 环境步）

两个运行在修改前启动（当时命令行还没有确定性评价），因此用保存的最终 `live/actor.pt` 做离线贪心评价（5 个 episode、偏好 0.5/0.5），随机基线用固定种子均匀随机动作 5 个 episode。

- `runs/hopper-d2-learn-forward-energy-s101`（forward + energy）
  - 学习曲线：训练期末 episode 回报（可见目标）从约 `forward=109, energy=-50` 的初始窗口升到末窗口约 `forward=548, energy=2445`，但单 episode 噪声大。
  - 最终贪心评价：`forward=+572.1, energy=2469.6`，episode 长度 500；随机基线 `forward=+93.2, energy=-264.4`。forward 与 energy 均高于随机，达到“超过随机策略回报”的初步信号。
- `runs/hopper-d2-learn-jump-energy-s101`（energy + jump）
  - 最终贪心评价：`energy=2479.8, jump=-43.2`，episode 长度 500；随机基线 `energy=-264.4, jump=+14.1`。策略主要学会站立省力，jump 仍低于随机，未达到可学性关卡。
  - 训练期回报噪声大；纯偏好（权重 1/0 或 0/1）属于 Dirichlet 采样的分布外输入，贪心评价出现早倒，不能作为能力结论。
- 吞吐：两个 100k 运行并行时约 81–106 环境步/秒，单个 D1 约 170 环境步/秒；4 线程与 1 线程在短测中差异很小。

## 限制与下一步

- jump 尚未在 100k 步内学到，不进入 D3 的 1.5M 历史与 CBP 分支；先排查 jump 奖励量级、探索与预算，或按 SPEC-025 增加诊断后再决定。
- 训练器尚未接入 Avalanche strategy 生命周期，也尚未接入 CBP（NeuronRecycler）适配。
- 本次仅记录开发结果，不改动 SPEC-025 的冻结判据；后续运行的确定性评价日志会写入 `evaluation/scalars.csv` 与 TensorBoard。
