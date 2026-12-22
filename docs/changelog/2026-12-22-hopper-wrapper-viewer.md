# 2026-12-22：MO-Hopper 包装（D0）与实时查看基础设施

日期：2026-12-22。类型：实现与测试；没有启动任何训练，也没有实现训练器。

## 完成内容

- 新增 [mo_hopper.py](../../src/cmorl/mo_hopper.py)：在 `mujoco 4.2.0` 上封装 CORE3 Hopper 的奖励与终止。
  - 五项奖励顺序为 `forward, jump, backward, energy, low`。`forward = 1.5·Δqpos[0]/dt + bonus`，`jump = 12·(qpos[1] − qpos0[1]) + bonus`，`backward = −40·Δxpos`，`energy = 5 − Σa²`，`low = −12·(xpos_z − reset_xpos_z)`；`bonus = 1 − 2e−4·Σa²`。
  - 健康终止条件与 500 步截断分开返回；动作先按 `[−2,−2,−4]..[2,2,4]` 裁剪再进入物理。
  - `get_body_com` 按旧 Gym 0.17.2 的 `data.get_body_xpos` 语义取 `data.xpos[torso]`，不是 `subtree_com`。
  - 提供 `CORE3_STAGES`、`PILOT_HISTORY_STAGES`、`preference_vector` 与 `mask_rewards` 辅助函数。
- 新增 [hopper_policy.py](../../src/cmorl/hopper_policy.py)：2×256 偏好条件 actor（SPEC-025 接口候选）与原子写入的 live checkpoint 读写；`save_live_actor` 写 `<run>/live/actor.pt`，含 config、state_dict、step 与 preference，`load_live_actor` 重建并加载。
- 新增 [hopper_live_viewer.py](../../scripts/hopper_live_viewer.py)：在 MuJoCo 交互窗口中显示 MO-Hopper。它每约 1 秒检查一次 `--run-dir` 或 `--checkpoint` 指向的 actor 文件，发现更新就重新加载；没有 checkpoint 时退回脚本化正弦动作。macOS 需用 `.venv/bin/mjpython` 启动。
- 新增 [test_mo_hopper.py](../../tests/test_mo_hopper.py)：10 项测试覆盖形状、可复现、奖励公式、动作裁剪、截断与终止、阶段常量、actor 动作边界与 checkpoint 往返。
- 修复环境测试初版对 qpos[1] 的断言：reset 会加 ±0.005 扰动，改为核对 `qpos0[1] = 1.25` 与扰动范围。
- Hopper 模型来自固定 CORE3 快照的 `hopper.xml`，用 MuJoCo 2.3.3 重存为 `hopper_converted.xml` 以兼容现代后端；文件位于忽略的 `runs/assets/core3-mujoco-17473bc2-20261221/`。

## 验证

- `uv run --locked python -m unittest discover -s tests`：156 项全部通过。
- `uv run --locked python -m unittest discover -s tests -p "test_mo_hopper.py" -v`：10 项通过。
- 在 `mjpython` 下用 checkpoint 与无 checkpoint 两种路径各启动查看器数秒，确认能加载 actor 并持续显示。
- TensorBoard 已在 127.0.0.1:6006 运行（`--logdir runs`）；Hopper 训练一旦写入 `<run>/tensorboard` 就能在同一页面看到标量。

## 尚未实现

没有偏好 actor 训练循环、双 critic、奖励模型、Avalanche strategy 或 CBP 适配，也没有执行 D1/D2 或任何训练；SPEC-025 的 D0 只完成包装与基础测试，D0 要求的其余标签边界检查将随训练器一并补齐。
