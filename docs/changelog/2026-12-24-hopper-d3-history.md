# 2026-12-24：Hopper 1.5M 多阶段历史启动与 EWC 质疑补记

用户同意启动 SPEC-025 的共同历史，并要求先解释后续计划再执行。本轮实现并启动了 seed 101 的 1.5M 历史，同时补记 EWC 后续质疑与任务顺序文献。

## 代码改动

- [hopper_trainer.py](../../src/cmorl/hopper_trainer.py)：新增 `reset_environment`、`snapshot_state`、`load_snapshot_state`、`save_snapshot` 与 `from_snapshot`。快照包含在线与目标网络、actor／critic／reward 优化器、奖励模型、阶段与已遇目标、统计计数、NumPy 与 Torch 随机数状态、环境重置随机数。恢复时按快照配置校验，并重建当前阶段的奖励头可训练掩码；replay 不保存，恢复后从保存的环境随机数状态开始新 episode。`learn` 在阶段切换时也重置环境并重新采样偏好，单阶段既有配置行为不变。
- [mo_hopper.py](../../src/cmorl/mo_hopper.py)：新增环境重置随机数的 `get_rng_state`／`set_rng_state`。
- [hopper_train.py](../../scripts/hopper_train.py)：新增 `--stages`、`--stage-steps`、`--restore-snapshot` 以及 `[run]` 的 `stages`、`stage_steps`、`restore_snapshot`、`snapshot_dir`。多阶段运行在每个阶段结束保存 `snapshots/stage_<序号>_<名称>.pt`，最后另存 `snapshots/final.pt`；恢复快照后的新阶段索引接在快照阶段之后。
- [test_hopper_trainer.py](../../tests/test_hopper_trainer.py)：新增快照往返、两次恢复的确定性延续、阶段切换后冻结编码器与优化器参数一致、配置不一致拒绝，以及阶段切换重置环境与 replay 的测试。

## 启动的历史

配置 `configs/hopper-d3-history-s101.toml`：H1 forward/energy、H2 energy/low、H3 low/forward，各 500k，共 1.5M 环境步，seed 101，固定摩擦，不启用 CBP。训练器沿用 D2 第二轮稳定的 core3cadence 设置（hidden 256、layers 2、gamma 0.99、replay 1M、actor 延迟 10、目标网络只在 actor 更新时软更新、偏好增广 3、xavier 初始化、按动作维度缩放探索噪声）。输出目录 `runs/hopper-d3-history-s101`，日志 `runs/hopper-d3-history-s101.log`。

## 文档

- [EWC 阅读卡](../wiki/papers/ewc.md) 新增后续质疑与任务顺序一节，记录 Huszár 2018 的累积问题与作者回复、对角 Fisher 与单点估计的批评、共享输出头场景的失败、任务顺序实验以及 Continual World 的 RL 结果。
- [运行约定](../runbook/README.md) 补充多阶段配置、快照内容与恢复限制。

## 验证

- `uv run --locked python -m unittest discover -s tests`：176 项通过。
- 用 3 阶段各 8 步的临时配置走通多阶段运行、快照写入，并从 `final.pt` 恢复后运行 8 步 energy_jump 分支。
- 历史训练在后台运行，启动后前 140k 步吞吐约 220 步/秒；完成情况以后续日志与 summary.json 为准。

## 限制

- 1.5M 历史尚未完成，本轮没有新的可塑性结论。
- D2b 的 CBP 校准分支还没有启动，要等历史完成并确认快照与机制指标后再执行。
- 快照恢复要求训练器配置完全一致；修改 CBP 相关字段后需要新版本的快照或显式兼容规则。
