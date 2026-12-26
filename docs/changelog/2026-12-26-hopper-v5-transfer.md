# 2026-12-26 Hopper 冻结策略迁移与触地复查

[比较与投稿笔记](../wiki/blue-print/hopper-v5-comparison-and-venues.md)列出完整均值、来源和局限。本次只读 seed 101 的五个已完成快照，加载前检查 manifest 和 SHA-256。五个快照均来自未提交干净版本的开发运行。没有重训、改写快照或修改 [SPEC-026](../specs/026-hopper-plasticity-diagnosis.md) 的预注册门槛。

本地诊断位于 `runs/hopper-v5-transfer-20261226/`，按仓库约定不提交运行产物。`compare.py` 生成 `episodes.csv`、`summary.csv`、`audit.json`，`contact_check.py` 重放末点并生成 `contacts.csv`。两个脚本只向新文件写入。评价环境是 macOS arm64、Gymnasium 1.4.0、MuJoCo 4.2.0，脚本使用 CPU 单线程。

- Gymnasium Hopper-v5 共 3328 局。用第 1、3、6 阶段末的 actor，在纯前进和前进／省力各半偏好下分别执行动作缩放和裁剪，另测一组零动作。每组用 60040000～60040255，所有提前结束的回合计入均值。只复用[原表](https://trinkle23897.github.io/beating-neural-nets/results/mujoco11.csv)的种子编号和任务名，未复现 EnvPool 或运行外部模型。
- MO-Hopper 共 180 局。三个父快照各测两种偏好，另测零动作与两个 50k 分支末点的省力／跳跃各半偏好。每组用 9300～9319。共 22 组、3508 局，检查了种子集合、唯一性和回报有限性。与历史面板重叠的 80 局逐局核对长度、forward、jump 和 energy，绝对差均小于 1e-6。
- 另对两条 50k 分支的 40 局做独立重放，每个控制步包含五个 2 ms 子步。每个子步在原 `mj_step` 执行后检查地面是否出现在有效接触中（`efc_address >= 0`）。每局均为 2500 个子步，jump 总回报与首轮差异小于 1e-6。首次触地后 40 局均未出现有效地面接触从有到无的转换。这里测的是模拟器接触状态，没有测地面反作用力阈值。

因此 [3M 结果](2026-12-24-hopper-age3m-results.md) 的候选年龄差异仍按原奖励报告。解释运动能力时应额外说明，两个受测末点都能维持较高姿态，未看到重复起跳。该检查不能推断其他检查点或其他训练种子也有相同行为。
