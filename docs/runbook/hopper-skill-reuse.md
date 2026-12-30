# 交接手册 · Hopper 快照评价与运动校准

[SPEC-027](../specs/027-mujoco-skill-reuse.md) 的 Phase 0 输入检查与 Phase 1 只读评价独立于 [SPEC-026](../specs/026-hopper-plasticity-diagnosis.md)。标准环境的 [Phase 2A 已单独完成](../changelog/2026-12-27-hopper-v5-phase2a-results.md)。原生环境的 Phase 2B 已完成但[未通过验收](../changelog/2026-12-27-hopper-phase2b-results.md)，2C～4 未启动。

## Phase 2B：检查进度与复算

先读[开发协议](../changelog/2026-12-27-hopper-phase2b-protocol.md)。五条训练使用根项目环境，从零开始，不加载已有历史。每个目录的 `manifest.json` 记录状态、进度与最近开发评价。若长时间未更新，先核对进程，不要仅凭 running 判定存活。每 5k 查看 `train/scalars.csv`；每 25k 查看 `evaluation/dev_curve.csv` 和逐局记录，其中 C 的成功数尚未计入降高条件。

在五个 manifest 均为 completed 后执行以下只读复算。分析目录必须尚不存在。

```sh
uv run --locked python scripts/analyze_hopper_phase2b.py \
  --run A=runs/hopper-phase2b-expert-a-s202-20261227 \
  --run B=runs/hopper-phase2b-expert-b-s202-20261227 \
  --run C=runs/hopper-phase2b-expert-c-s202-20261227 \
  --run J=runs/hopper-phase2b-expert-j-s202-20261227 \
  --run shared=runs/hopper-phase2b-shared-s202-20261227 \
  --output runs/hopper-phase2b-analysis-s202-20261227
```

五种训练完成后，先看 `acceptance_checks.csv` 和 `summary.json`，再用 `dev_curve.csv` 核对最后三个不同检查点。最终结果见[Phase 2B 结果](../changelog/2026-12-27-hopper-phase2b-results.md)及其失稳分析。只有获准重训时才使用 [Phase 2B 训练入口](../../scripts/hopper_phase2b.py)，用 `--config` 指向对应 TOML，并用 `--out` 指向新目录。不得覆盖历史或直接将 2B 快照用于年龄比较。

## Phase 2B 的 925k 只读诊断

[R1a 结果和图表](../changelog/2026-12-28-hopper-925k-r1a.md)已包含全部 3,360 局。通常只需重算配对表和图片，下面的命令不加载权重，也不启动环境。两个入口的输出都须是 `runs/` 直属的新目录。

```sh
uv run --locked python -m scripts.plot_hopper_925k \
  --source runs/hopper-925k-r1a-20261228 --output runs/example-hopper-925k-figures
```

先核对 `audit.json` 和四份数据的 SHA-256，再查看 `paired.csv`。`lost` 只数 925k 成功而候选失败的初态，`gained` 反过来。姿态均值只用双方在该时刻都还存活的样本，分母在对应的 `_n` 列。`reference.npz` 只能用于评价。

如需另行复现实验，`uv run --locked python -m scripts.probe_hopper_925k --output runs/example-hopper-925k-probe` 会重新消耗完整评价预算。它固定读取 `runs/hopper-phase2b-shared-s202-20261227/`，检查来源、版本、XML、奖励、快照及开发初态。若本地有 `runs/hopper-925k-probe-20261228/`，还会核对旧脚本和重叠逐局记录。先检查 288 局端点，再开始扰动。若核验失败，保留现场并查明差异，不改哈希或覆盖原目录。不要直接执行旧目录的脚本。

## Hopper 925k R1b：偏好调用诊断

[R1b 结果](../changelog/2026-12-28-hopper-925k-r1b.md)已包含全部 3,424 局。下面两条命令都不加载权重，也不启动环境，输出须为 `runs/` 直属的新目录。

```sh
uv run --locked python -m scripts.plot_hopper_925k_retrieval \
  --source runs/hopper-925k-r1b-20261228 --output runs/example-r1b-figures
```

先核对 `audit.json` 的 `choices_sha256` 与 `choices.csv` 一致，再查看 `recovery.csv`。`return_delta` 是相对同一对象直接调用的差，区间只由留出初态重采样得到，不覆盖选择或训练种子的不确定性。`gate` 只含基础门槛，C 的降高另看 `cross_gap`，其分母是同对象直接 A。

如需另行复现，`uv run --locked python -m scripts.probe_hopper_925k_retrieval --output runs/example-r1b-probe` 会重新消耗 3,424 局。它先核对 R1a 与共享运行的指纹，再检查两个构造对象能否复现 R1a 的位移与动作差。校准 32000～32031 与留出 32100～32131 会与已登记面板比对初始物理状态，出现重复即停止。选择表写盘并记哈希之后才读取留出结果，中途失败时保留现场，不改哈希也不覆盖目录。

## 冻结扩容与历史复算

[冻结扩容检查](../changelog/2026-12-29-hopper-frozen-expansion.md)依赖共享运行和 R1a 的本地可信产物。复算时从项目根目录执行下列命令，指定 `runs/` 直属的新目录。

```sh
uv run --locked python -m unittest discover -s tests -p 'test_hopper_expansion.py' -v
uv run --locked python -m scripts.check_hopper_expansion --output runs/example-hopper-expansion
```

测试用合成数据检查梯度与参数隔离。脚本只做前向计算和日志汇总，不创建环境或优化器。`actions.csv` 对照相同批次的 925k 动作，`bias_test` 只改变扩容副本的输出偏置。`history.csv` 按 25k 步汇总真实采集量和开发表现。`audit.json` 保存哈希、参数量、连续达标次数和运行版本。真实评价观测不得用于更新。

## 真实更新方向诊断

[诊断入口实现](../changelog/2026-12-29-hopper-update-audit-entry.md)已运行完成，[1M 结果与分析](../changelog/2026-12-29-hopper-update-audit-results.md)记为变更记录。正式输出位于 `runs/hopper-update-audit-s202-20261229/`，manifest 状态为 `completed`，并如实记录 `dirty: true`。先核对输入和工作区状态，再运行专项测试：

```sh
uv run --locked python -m unittest discover -s tests -p 'test_hopper_update_audit*.py' -v
```

合成测试覆盖每请求梯度份额、A-GEM 投影、训练记忆的参考／核验分区、八候选单步分支、关闭与打开记录器的训练路径一致性、完整状态恢复和副本重放。

如需复现完整运行，先把 `configs/hopper-update-audit.toml` 中的 `[run].output` 指向尚不存在的新目录，再从项目根目录执行：

```sh
uv run --locked python scripts/hopper_update_audit.py --config configs/hopper-update-audit.toml
```

脚本上限为 1M 环境步、6,912 局评价和 3,456,000 个评价控制步，保存 900010／925010／950010／975010 四个位置的完整状态、四处副本重放校验、逐更新标量、开发曲线和候选逐局表。输出不覆盖已有目录，不启动验收面板、额外训练或 A-GEM／AGN／CBP 干预。读取结果时先看 `manifest.json` 的状态、预算、代码哈希与 `results`；训练曲线看 `evaluation/dev_curve.csv`，更新审计看 `train/audit_updates.csv`，候选汇总看 `evaluation/candidates_summary.csv`，副本重放看 `positions/step_*/replay.json`。

[plot_hopper_update_audit.py](../../scripts/plot_hopper_update_audit.py) 只读核对上述表并生成四张图和四张紧凑表，现有产物在 `docs/changelog/figures/hopper-update-audit/`，解释见[1M 结果与分析](../changelog/2026-12-29-hopper-update-audit-results.md#五训练曲线与数据解读)。如需重新生成，把 `--output` 指向尚不存在的新目录：

```sh
uv run --locked python -m scripts.plot_hopper_update_audit \
  --source runs/hopper-update-audit-s202-20261229 \
  --output runs/example-update-audit-figures
```

## 激活功能地图与 C 调用替换

[第一阶段 I1／I2 结果](../changelog/2026-12-29-hopper-activation-recovery.md)已完成，正式输出位于 `runs/hopper-activation-recovery-20261229/`，为 57 组、1,824 局、561,991 个评价控制步，零训练更新。计划与锁定规则见[从激活恢复到 AGN 生长](../wiki/blue-print/hopper-activation-to-agn.md)。先跑专项测试：

```sh
uv run --locked python -m unittest discover -s tests -p 'test_hopper_activation_recovery.py' -v
```

专项测试使用合成网络和假环境，覆盖整层替换、单单元遮蔽与替换、选择排序、随机前缀、等幅系数门槛、预算与逐局配对汇总。复算正式评价时，以下命令会核验输入、先写 `lock.json` 再创建环境并把结果写入尚不存在的新目录；它不会覆盖已有运行，也不会启动训练：

```sh
uv run --locked python -m scripts.probe_hopper_activation_recovery \
  --output runs/example-hopper-activation-recovery
```

先看 `audit.json` 的状态、预算、输入与代码哈希、固定输入最大误差和闭环一致性；再看 `gates.csv` 的三项直接参照、`checks.csv` 与 `closed_loop_checks.csv`。I1 读 `function_map.csv`、`coverage.csv`、`swap_summary.csv`、`swap_units.csv`、`response_summary.csv`、`selection_scores.csv` 与 `selection_groups.csv`；I2 读 `episodes.csv` 与 `summary.csv`。运行目录已记录 `dirty: true`，这是含未提交改动的工作区；正式重跑前应使用已提交版本并把新目录放在 `runs/` 下。第一阶段完成后按计划停止。随后已单独批准第二阶段，第三阶段 AGN 仍待确认。

第二层 8 单元的[离线补充分析](../changelog/2026-12-30-hopper-activation-prefix-analysis.md)不创建环境，也不增加评价步。需要复核前缀几何时，把 `--output` 指向尚不存在的新目录：

```sh
uv run --locked python -m scripts.analyze_hopper_activation_prefix \
  --output runs/example-hopper-activation-prefix
```

脚本只读核对第一阶段运行、参考状态与 1M 快照的哈希，在 15,822 条 C 状态上计算选定前缀和随机组的动作与原始输出几何，并统计 `episodes.csv` 的成功集合转移。

## AA 与 AB 配对训练

[第二阶段结果与曲线](../changelog/2026-12-30-hopper-switch-results.md)已完成，含只读复算命令。[启动记录](../changelog/2026-12-30-hopper-switch-start.md)列出运行目录和 Cliff 预警口径。先查看 `runs/hopper-switch-s202-20261230/{AA,AB}/manifest.json` 及 `evaluation/curve.csv`，短面板与完整面板分别比较。训练入口一次启动两条分支，共新增 1M 环境步，不用于查进度。复现实验须另计训练预算，使用新目录。

```sh
uv run --locked python -m unittest discover -s tests -p 'test_hopper_switch.py' -v
uv run --locked python -m scripts.hopper_switch --output runs/example-hopper-switch
```

## Hopper 增长对照

[实验记录](../changelog/2026-12-30-hopper-growth.md)列出额外预算。查进度只读 `runs/hopper-growth-s202-20261230/{Direct,AGN}/AB/manifest.json` 和 `evaluation/curve.csv`；根清单在两组完成后才汇总。`train/growth.csv` 记录增宽前后误差。完整评价在同一步的扩容之前，`micro/0.pt` 则在首次增宽之后。不要用固定宽度加载器读取 `hopper-growth-v1`。仅从可信本地目录按 `actor_meta` 还原 actor，不能用它恢复完整训练状态。

```sh
uv run --locked python -m unittest discover -s tests -p 'test_hopper_growth.py' -v
uv run --locked python -m scripts.plot_hopper_growth --through 50000 --output runs/example-growth-review
```

绘图入口只读本批固定路径。中期指定共同完成的 25k 倍数，末点省略 `--through`，须先完成末点偏好评价。输出必须是新目录。`scripts.hopper_growth` 的 `prefix` 和 `train` 都会实际训练；`scripts.probe_hopper_growth` 的三种模式只评价，但也会消耗环境步。不可用这些命令查进度。

离线路径反事实不加载环境，读取可信快照后输出到新目录；不要覆盖已有 runs 产物：

```sh
uv run --locked python -m scripts.analyze_hopper_growth_paths --output runs/hopper-growth-paths-v3-s202-20261230
uv run --locked python -m scripts.plot_hopper_growth_paths --source runs/hopper-growth-paths-v3-s202-20261230 --output runs/example-growth-paths-plot
```

## Phase 2B：完整曲线与快照动画

[已生成的图表、动画和解释](../changelog/2026-12-28-hopper-phase2b-visual-diagnosis.md)位于 `runs/hopper-phase2b-visual-analysis-20261228-v2/`；优先查看已有产物。如需独立复算，可在根项目环境运行：

```sh
uv run --locked python -m scripts.visualize_hopper_phase2b \
  --output runs/example-phase2b-visual-analysis --render
```

输出必须为 runs 下新的直接子目录。脚本只读五条已完成的 seed 202 运行，核验 manifest 所列产物与源码、XML 和相关版本；不构造训练器或调用优化器。默认总有 336 局 Q 检查，`--render` 再重放 25 局；分别新增 79,444 和 7,104 个评价控制步，零训练更新。动画固定初态 10000，按七个已存时点展示 ABC，提前终止后冻结并标注；它不是训练过程原始录像。

`critic-check.csv` 保存逐局 Q1／Q2 与自身在线策略的折扣回报，`shared-gates.csv` 才应用跨请求速度／降高门槛。TimeLimit 截断有尾项口径差异，详见记录。现有快照不含 replay，不能用于无损续训；原 manifest 对传递源码的覆盖也不完整，新增 provenance 只记录当前指纹，不补造原记录。

## 观看标准 SAC 的已有模型

标准基线权重使用独立 baseline 环境；不要用原生 MO-Hopper viewer 加载。已生成的动画与限制见[配置与预览记录](../changelog/2026-12-27-hopper-config-and-preview.md)。在仓库根目录可用以下命令生成最佳与末点的配对 GIF，目标目录必须尚不存在：

```sh
uv run --locked --project baselines/hopper-v5 python baselines/hopper-v5/preview.py \
  --algo sac --run runs/hopper-v5-p2a-sac-s201-20261227 \
  --seed 12100 --out runs/example-hopper-sac-preview
```

仅重放既有模型，无梯度更新。终止后对应画面冻结并标注，不自动重置；输出 GIF、静帧和逐局校验摘要。这是离屏预览，不会启动长期训练或留下交互式窗口。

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

[首批评价](../changelog/2026-12-27-hopper-skill-reuse-p1.md)已完成，使用 `runs/hopper-skill-reuse-p1-20261226`。如需复核，先读已有输出。只有在需要独立重跑时才执行下面的命令，并将 `replicate-01` 换成未使用的后缀。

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
