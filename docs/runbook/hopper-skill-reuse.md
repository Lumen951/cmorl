# 交接手册 · 冻结 Hopper 快照评价

本页只执行 [SPEC-027](../specs/027-mujoco-skill-reuse.md) Phase 0 输入检查与 Phase 1 只读评价。它们与 [SPEC-026](../specs/026-hopper-plasticity-diagnosis.md) 的同名阶段独立。无需重训父历史，无需加载 `energy_jump` 分支。后续 Phase 2～4 需另行开发和冻结，当前命令不启动这些任务。

## 可直接交给执行窗口的说明

> 请按本手册依次做预检和一次完整的 Phase 1 评价。使用新的输出目录，保留原始 run。核验行数、哈希、每个种子的 H3／H6 四个请求和速度档变化，再复核 H2／H5 与 H1／H4。把逐种子结果、异常和下一步建议写入 changelog。完成后停止，不启动新训练，不调参重选留出集。

## 输入准备

在项目根目录运行。入口只接受本地可信快照，加载时会完整反序列化。文件哈希只检查文件是否与本地记录一致，不能证明陌生文件安全。新机器须带上原目录结构，包括每份 run 的 `manifest.json`、`config.resolved.toml`、`summary.json`、`evaluation/scalars.csv` 和对应阶段的 `.pt`，以及 `runs/assets/core3-mujoco-17473bc2-20261221/hopper_converted.xml`。

| 训练种子 | 阶段 | 相对 runs 的目录 |
| --- | --- | --- |
| 101 | H1～H3 | `hopper-d3-history-s101` |
| 101 | H4 | `hopper-d3-age3m-s4-forward-energy-500k-s101` |
| 101 | H5 | `hopper-d3-age3m-s5-energy-low-500k-s101` |
| 101 | H6 | `hopper-d3-age3m-s6-low-forward-500k-s101` |
| 102 | H1～H6 | `hopper-d3-age3m-history-s102` |

阶段文件按 `snapshots/stage_序号_目标对.pt` 定位。两轮顺序都是 `forward_energy → energy_low → low_forward`。本次是历史快照的探索性复查，历史清单记录了 dirty 状态。记录执行时的 Git 版本和工作区状态，正式实验按[仓库约定](README.md)使用干净提交。

## 第一步只检查输入

```sh
git status --short
git rev-parse HEAD
uv run --locked python -m unittest discover -s tests -p 'test_hopper_skill_reuse.py' -v
uv run --locked python -m scripts.eval_hopper_skill_reuse --check-only
```

单测使用合成数据。预检只读取真实快照和清单，不运行回合，不建输出目录。应返回 `snapshots=12`、`episodes=0`、`choices=0`、`grids=[11,30,30]`。若文件丢失或恢复路径不符，先排查输入。不要修改原清单来绕开校验。

## 第二步由执行窗口启动一次评价

首批评价已使用 `runs/hopper-skill-reuse-p1-20261226`。如需复核，先读已有输出。只有在需要独立重跑时才执行下面的命令，并将 `replicate-01` 换成未使用的后缀。

```sh
uv run --locked python -m scripts.eval_hopper_skill_reuse --out runs/hopper-skill-reuse-p1-20261226-replicate-01
```

脚本使用单个 Torch 线程，每完成一个阶段打印一次进度。两组初态固定为 9400～9431 和 9500～9531。每局最多 500 步，完整面板至多 9,088,000 个控制步，全部用于评价。输出目录须不存在且位于输入 run 之外。中断后保留旧目录，用新后缀重跑，不合并半成品。

| 文件 | 必查项 |
| --- | --- |
| `audit.json` | 最后生成。12 个输入快照、原清单状态与哈希、XML 和代码哈希、候选向量、初态、耗时。应有 `episodes=18176`、`choices=1280` |
| `episodes.csv` | 不含表头共 `2 × 2 × (11+30+30) × 64 = 18176` 行。按训练种子、阶段、z、初态唯一。核对回合长度、终止、均速、位移、每米代价。净前进 ≤0.1 m 时每米代价留空 |
| `choices.csv` | 不含表头共 `2 × 2 × (2+4+4) × 32 = 1280` 行。只有留出初态。每个种子、阶段、请求只有一个 `selected`，每行 `gap = available − direct`。`uniform` 为均匀选取候选的期望 |
| `summary.json` | 12 份阶段结果和 6 份年龄差值。`101/H3-H6` 等键的 `old_minus_young` 使用 H6 减 H3。`retained`、`lost`、`gained` 分开列出 |

## 写结果时

先逐种子逐请求抄录 H3 与 H6 的 D、B、B−D、均匀参照和各自差值。随后用 `episodes.csv` 查相同留出种子下直接与选中偏好的运动、存活和两项原始回报。即使效用增加，也要说明是否仅靠更长时间近静止获得。再报告两组复核是否同向，H1／H4 只比较共同的两个请求。

最后说明三个均速档各自的留出成功率，标出失去的旧档。若两边都只会近静止，记录为无法检验技能累积，转到[任务校准计划](../specs/027-mujoco-skill-reuse.md)。本批没有速度跟踪误差或子步触地测量，不能据此宣称会跳跃或确认可塑性损失。两个训练种子分别报告，评价初态不增加独立训练次数。
