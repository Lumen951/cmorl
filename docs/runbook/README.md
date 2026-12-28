# 研发与实验约定


Windows 部署说明见[在 Windows 上部署 Hopper 训练](windows-deployment.md)。
## Identity / Boundary / Validation

- Identity：根目录 [AGENTS](../../AGENTS.md) 与 [CLAUDE](../../CLAUDE.md) 内容完全一致，都是 ≤120 行的入口地图；采用仓库地图、快速命令、约定速查表、当前状态表四块结构。规格负责验收，wiki 承载构想，架构记录接口与选择。
- Boundary：当前工作区内的源代码、测试与开发文档可随任务维护；外部论文库与原始素材只读。长期训练、外部发布、全局环境配置与历史结果删除不由文档初始化隐式启动。
- Validation：执行与变更相关的测试和文档检查；入口同步通过逐字节比较检查，不依赖人工记忆；报告未执行项与失败。

目前采用文档约定与本地检查，没有安装 collar skills、collar.yaml 执行器、Git hooks 或 CI。文章的多人平台/哨兵机按协作需要建设。

## Python 与依赖管理

统一使用 **uv**，项目环境为 `.venv`，Python 版本在 `.python-version`，依赖声明在 `pyproject.toml`，完整解析结果在 `uv.lock`。不直接运行系统 Python、不手工设置 PYTHONPATH、不在项目环境中直接 pip install。uv 以 editable 方式安装 src 包。

- 首次安装与复现：`uv sync --locked`。
- 增删依赖：`uv add 包名` / `uv remove 包名`，同时维护元数据和锁文件，重新测试。
- 升级：按需使用 `uv lock --upgrade-package 包名`，随后 `uv sync --locked` 并验证。
- 不提交 `.venv` 和 `runs/`；源码、配置、原创文档与锁文件使用本地 Git 记录。正式实验使用已提交且干净的版本，manifest 保存 commit 与 dirty 状态；不复制源码到实验目录。
- 当前研究环境：Python 3.11、Avalanche 0.6.0、Torch 2.5.1、torchvision 0.20.1、NumPy 1.26 系列。精确传递依赖见锁文件。

## 本地命令

在项目根目录执行：

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked cmorl-smoke --seed 0 --output runs/smoke-uv.json
uv run --locked cmorl-avalanche-probe --seed 0 --epochs 5 --output runs/avalanche-probe.json
uv run --locked python scripts/check_docs.py
```

结果文件已存在会拒绝覆盖；重复验证改用新文件名，或不带 `--output`。基础 smoke 是含特权评价字段的调试产物，不是训练集。Avalanche probe 运行短时持续回归训练，但没有 RL 交互与策略学习；不以这次运行判断遗忘/塑性机制。

## 配置、训练轨迹与图表

在线入口默认创建新 run 目录，支持 `--config configs/diagnostic.toml` 和 `--run-dir`；默认保存解析配置、代码哈希、逐更新 CSV、训练事件、TensorBoard 标量与简短摘要。源码由 Git 记录，不向实验目录复制；checkpoint、权重直方图与逐偏好详情默认关闭，按需显式开启。查看命令：`uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006`。完整目录、FTN 数据接入和绘图命令见 [实验记录指南](experiment-tracking.md)。固定结构的目标切换年龄诊断见 [SPEC-010](../specs/010-fixed-structure-age-probe.md)；运行后需报告单种子与固定结构限制。

旧 `--output` 仍额外写 JSON，但完整轨迹也会进入新 run 目录；不指定输出路径也会记录。直接 Python 调用 `run(config)` 保持内存返回，调用方需显式传记录器才落盘。checkpoint 可重建后续更新，当前无自动恢复 CLI。

## MuJoCo Hopper 预览与实时查看

[mo_hopper.py](../../src/cmorl/mo_hopper.py) 是 MO-Hopper 的现代 MuJoCo 包装（SPEC-025 D0）。静态渲染：`uv run --locked python scripts/mujoco_preview.py --task hopper --mode render --output runs/mujoco-preview-20261221/hopper.gif`。训练期间用 `.venv/bin/mjpython scripts/hopper_live_viewer.py --run-dir <run>` 查看：它每秒检查 `<run>/live/actor.pt` 并加载最新 actor，没有 checkpoint 时播放脚本正弦动作；macOS 必须用 mjpython 启动被动查看器。Hopper 训练把标量写入 `<run>/tensorboard` 后，TensorBoard 同一命令即可看到曲线。

连续控制训练器入口是 `uv run --locked python scripts/hopper_train.py --config configs/hopper-d1-link.toml`（开发链路检查）或 `configs/hopper-d2-learn-forward-energy.toml`／`configs/hopper-d2-learn-jump-energy.toml`（各 100k 步可学性探索）。运行目录不能已存在；脚本写入 `tensorboard/`、`train/scalars.csv`、`evaluation/scalars.csv`、`live/actor.pt`、`snapshots/` 与 `summary.json`。`--eval-every` 与 `--eval-episodes` 控制确定性贪心评价，训练过程中查看窗口仍是 `.venv/bin/mjpython scripts/hopper_live_viewer.py --run-dir <run>`。

多阶段历史在 `[run]` 写 `stages = ["forward_energy", "energy_low", "low_forward"]` 与 `stage_steps = 500000`（例如 `configs/hopper-d3-history-s101.toml`）。每阶段结束调用 `save_snapshot`，保存在线网络、目标网络、三个优化器、奖励模型、随机数状态与环境重置随机数；`snapshots/final.pt` 是最后一个阶段的快照。后续分支用单阶段配置加 `restore_snapshot = ".../final.pt"`，新阶段索引在快照阶段之后递增；`set_stage` 仍会清空 replay，并在阶段切换时重置环境开始新 episode。恢复要求 `[trainer]` 配置与快照完全一致，否则报错；恢复后的实验协议覆盖放在 `[run]` 或命令行，包括 `paired_seed`、`preference_sampling`／权重、`critic_lr_factor` 和 `reset_critic_adam`。覆盖值只允许这些声明字段，前后值写入 `fork_overrides`。`snapshot_every` 可每隔指定环境步保存一份带优化器状态的周期快照。

## 同相位 Hopper 技能调用评价

按 [SPEC-027 交接手册](hopper-skill-reuse.md)先核验 101、102 的 12 个父快照，再用独立校准集和留出集比较同一 actor 的偏好调用。参数与外部成绩见[基线表](../wiki/mujoco-baselines.md)。标准 Hopper-v5 使用独立环境，详见 [Phase 2A 训练与复算命令](../changelog/2026-12-27-hopper-phase2a.md)及[两条 1M 基线的验收结果](../changelog/2026-12-27-hopper-v5-phase2a-results.md)。

原生 Hopper 的 [Phase 2B 校准](../changelog/2026-12-27-hopper-phase2b-results.md)使用根项目环境，已完成但未通过验收。如何复算五条训练与检查失稳见[交接手册](hopper-skill-reuse.md)。

## 只读复查 Hopper 三阶段快照

仅使用来源可信且已完成的本地 D3 历史。脚本会校验三份阶段快照的哈希，但哈希不能证明文件来源可信。输出路径必须尚不存在，并位于原运行目录外。

```sh
uv run --locked python scripts/probe_hopper_snapshots.py --run runs/hopper-d3-history-s101 --out runs/example-hopper-probe-base
uv run --locked python scripts/probe_hopper_snapshots.py --run runs/hopper-d3-history-s101 --out runs/example-hopper-probe-small --lr-factor 0.1
```

核对两份 `audit.json` 的输入面板哈希及 `episodes.csv` 的 112 局轨迹。每份 `probe.csv` 应有 84 条曲线，每条 8 个点，起始 `held_ratio` 为 1。学习率倍率只改变隔离副本。该脚本会重建评价面板，不支持直接跨历史配对，也不启动在线训练。详见[结果和复查口径](../changelog/2026-12-24-hopper-snapshot-diagnosis.md)及 [SPEC-026](../specs/026-hopper-plasticity-diagnosis.md)。

[动作排序与复用复核](../../scripts/rank_hopper_actions.py)只换第一步动作，其余时刻统一执行所求偏好，并用同一初态重放不同持续时间的旧策略。它要求一个已有探针目录作参照，逐局核对基准轨迹与 `episodes.csv` 一致，输出目录须新建：

```sh
uv run --locked python -m scripts.rank_hopper_actions --history runs/hopper-d3-history-s101 \
  --reference runs/hopper-d3-probe-lr1-20261224 --out runs/example-hopper-ranking
```

`summary.csv` 是真实终止局上的排序一致率，分母为 48 个动作对；`local.csv` 记录首动作附近 1% 位移的符号；`policies.csv` 是分段沿用旧策略的回报。全部为只读评价，没有梯度更新。结果见[首动作排序记录](../changelog/2026-12-24-hopper-action-ranking.md)。

[离线 critic 重拟合](../../scripts/refit_hopper_critic.py)只读可信 D3 快照，在 9300～9309 面板上重拟合 Q1／Q2，再在 9310～9319 留出种子上检查终止校准、排序和局部斜率；输出目录须新建，最小示例：

```sh
uv run --locked python scripts/refit_hopper_critic.py --history runs/hopper-d3-history-s101 \
  --out runs/example-hopper-refit --updates 8000 --batch-size 256
```

[固定面板评价](../../scripts/eval_hopper_fixed_panel.py)只读快照，默认使用独立种子 9300～9319，并可给多个命名策略比较；`--profile` 展开三对旧目标的 0～1 权重剖面。阶段 1 的 25k 与 50k 校准配置分别是 `configs/hopper-phase1-h2-energy-jump-25k.toml` 和 `configs/hopper-phase1-h2-energy-jump-50k.toml`，阶段 2 的 H3 配对配置是 `configs/hopper-phase2-h3-energy-jump-50k.toml`；阶段 2 之后的同相位 3M 续训使用 `configs/hopper-d3-age3m-s{4,5,6}-*.toml`，3M 新分支使用 `configs/hopper-age3m-energy-jump-50k-s101.toml`。3M 固定面板与比较用 `uv run --locked python scripts/analyze_hopper_phase2.py --panel <面板目录> --out <新目录> --baseline H3 --candidate A3M`；结果见[3M 结果记录](../changelog/2026-12-24-hopper-age3m-results.md)。seed 102 复现使用 `configs/hopper-d3-age3m-history-s102.toml` 与 `configs/hopper-s102-{1m,1p5m,3m}-energy-jump-50k.toml`，记录见[seed 102 启动记录](../changelog/2026-12-26-hopper-s102-replication-plan.md)与[结果记录](../changelog/2026-12-26-hopper-s102-results.md)。阶段 2 比较用 `uv run --locked python scripts/analyze_hopper_phase2.py --panel <固定面板目录> --out <新目录>` 汇总两条分支；结果和隔离规则见[阶段 0／1 记录](../changelog/2026-12-24-hopper-phase0-phase1.md)与[阶段 2 记录](../changelog/2026-12-24-hopper-phase2-age-comparison.md)。

## FTN 训练前后的可塑性

[阶段测量协议](../specs/011-ftn-boundary-plasticity.md) 在训练前和各阶段末各测一次。开发配置使用 4 层、每层 64 个单元。每个进程用一个 Torch 线程，因此可按实测吞吐量并行分配不同 seed。下列命令在项目根目录运行，示例输出目录必须尚未存在。

```sh
uv run --locked cmorl-core3-probe --config configs/ftn7-boundary-plasticity.toml \
  --ftn-data runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py \
  --seed 1 --run-dir runs/boundary-example-s1
uv run --locked python -I scripts/refit_boundaries.py --run runs/boundary-example-s1 \
  --teacher-seed 271829 --stages 1 5 --output runs/refit-example-s1
```

使用已安装的 `cmorl-core3-probe` 或 `python -m cmorl.core3_probe`。`experiment_cli` 只定义函数，直接用 `-m` 加载它不会训练。完成后核对 manifest、训练步数与六条 `avalanche_fitting` 记录。复测仅加载可信的本地 checkpoint，结果见新目录的 `evaluation/refit.csv`。更改 `--updates` 可测试另一预算，最多 2,000 次。复测默认只选阶段 1 和 5，无需再交互。

训练完成后可用 `uv run --locked python -I scripts/summarize_boundaries.py runs/boundary-example-s1 runs/refit-example-s1 --output runs/boundary-tables-example` 核验哈希和曲线，生成各时点的表格与阶段 5 减阶段 1 的配对差值。汇总时只使用相同预算和训练设置，每个训练种子与教师组合只算一次。

方案 2 可在上述训练命令加 `--width 512 --steps-per-stage 100002 --eval-interval 10010`，并更换输出目录。10,010 是 7 的倍数，阶段内评价在整局结束后执行，每阶段共 11 次（含起点和终点）。相比照搬 700 步间隔，此设置减少了大网络的策略评价次数，六次拟合预算不变。前期适应如需密集采样，应缩短评价间隔。这个配置只对齐规模，协议差异仍见 [CORE3 来源记录](../vendor/core3.md)。

## 复用现有模型定位退化

[对照协议](../specs/012-ftn-attribution.md) 从可信的本地阶段模型出发。以下示例只运行一个种子和一种续训条件，用新的目录分别记录。

```sh
base=runs/ftn7-boundary-20261213-none-s1
uv run --locked python -I -m cmorl.ftn_attribution --run "$base" --output runs/example-attribution-s1
uv run --locked python -I -m cmorl.ftn_attribution --run "$base" --residual --output runs/example-residual-s1
uv run --locked python -I -m cmorl.ftn_extension --run "$base" --arm expand \
  --ftn-data runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py --output runs/example-extension-s1
```

续训选项 `fixed`、`cycle`、`expand` 分别固定最后一对、轮换旧目标和增加目标。阶段编号接续原训练，新增预算见 manifest。`--residual` 固定样本顺序，训练相对于原预测的增量。两种拟合口径分开分析。

[本批汇总脚本](../../scripts/compare_ftn_interventions.py) 以 20261213 三种子基线和已保存的复测为参照。使用 `uv run --locked python -I scripts/compare_ftn_interventions.py --mode attribution --output runs/example-compare`。另外两种模式为 `residual` 和 `extension`，每次更换输出路径。脚本按本批目录命名和默认预算核验，不能混合其他预算。续训的阶段 11 对应 `stage-10.pt`。用复测入口指定 `--stages 11` 及新的教师种子，结果目录按 `ftn7-extension-refit-20261213-{arm}-s{seed}-t{teacher}` 命名。完成 271829 和 271830 两组复测后，用 `--mode extension --repeats` 汇总。`vs-fixed.csv` 表示各条件减去同种子、同教师的固定组。旧策略的 regret 与教师无关，每个种子只算一次。

可用 `uv run --locked python -I scripts/probe_ftn_head_scale.py --run "$base" --output runs/example-head-scale-s1` 复测 0、0.1、0.3、1 倍随机头。正尺度各跑直接拟合和增量拟合，零头只拟合一次。结果见 `evaluation/head_scale.csv`；用相同种子和尺度对齐阶段 1 与阶段 5。先看配对差值，再跨种子平均。详细判据见 [预测增量拟合](../wiki/blue-print/ftn-residual-fitting.md)。

## 分开匹配权重和偏置

[步幅对照协议](../specs/013-ftn-adam-norm-control.md)使用本地可信的 FTN-7 快照。拆分实验需要同一种子首轮逐层匹配的记录 `runs/ftn7-wide-norm-20261214-s{seed}`。两轮共享同一套快照和教师。分析入口只读本批命名的三个种子，输出目录须尚未存在。若要重跑，使用新的父目录保存实验，按原命名组织对应的基线和参照，再给汇总命令传入 `--parent`。

```sh
uv run --locked python -I scripts/probe_ftn_norm.py --split-bias \
  --run runs/ftn7-wide-20261214-none-s1 --output runs/ftn7-wide-split-20261214-s1
# 种子 2、3 各用对应编号完成后汇总
uv run --locked python -I scripts/analyze_ftn_norm.py --split-bias --replay \
  --output runs/ftn7-wide-split-final-20261214
```

`--replay` 会读取可信的本地模型副本，重放头两次更新，核对参数、梯度和损失，生成 `second-step-replay.csv` 和方向对照图。只汇总记录时可省略此选项。先看 `split-summary.csv` 中的种子均值与总体降幅，再看 `split-comparisons.csv`。同一行的教师、快照和排列相同，`delta_average` 为拆分减合并，正数表示拆分后误差增加。再看 `norm_errors.csv` 核实分组精度。`second-step-allocation.csv` 只使用第 2 步，此时各组仍从同一参数和梯度出发。合并组的权重与偏置长度由提议值乘以共同缩放系数推算，未计入写回时的浮点舍入。拆分组记录的是实际位移。第 3 步起各分支可能已经走到不同位置，不能再这样反推。

## 宽 512 FTN-7 ReDo / CBP 对照（2026-12-15）

当前长程复测目录为 `runs/ftn7-wide-recycling-20261215-{none,redo,cbp}-s{1,2,3}`。每个种子依次运行三种方法；每种方法宽 512、五阶段各 100,002 步，共 500,010 交互与约 499,695 次更新。使用校准文件的 FTN-7 日程与基线超参数，评估每 10,010 步一次；只覆盖方法、种子、宽度、阶段预算、评价间隔、TensorBoard 和 checkpoint 记录设置。ReDo/CBP 使用 70k 探索性校准所用参数，尚未调参。此批用于检验三种训练种子下长期策略表现，不把旧的宽 64 单种子试验混作重复。

复跑或分析前须检查每份 manifest 为 completed、训练总步数和 55 个阶段内评价点齐全、产物哈希通过；不得覆盖上述目录。manifest 会记录代码是否 dirty。逐方法比较时核对 `src/`、配置与依赖的哈希相同；文档改动会影响 dirty 标记，但不会进入训练源码哈希。正式复现仍应在所有改动提交后的干净版本重新运行。

九组均已 completed，结果和分析见[宽 512 三种子对照](../changelog/2026-12-15-ftn-wide-recycling-results.md)。用以下命令复跑审计并生成图表；输出目录须尚未创建：

```sh
uv run --locked python -I scripts/plot_ftn_recycling.py --output runs/ftn7-wide-recycling-analysis-20261215
```

输出包含 `policy-curves`、`policy-endpoints`、`recycling-intensity` 和 `task-retention-curves` 四组 PNG、PDF、SVG，以及 `policy-summary.csv`、`stage-summary.csv`、`paired-differences.csv`、`recycling-summary.csv`、`task-retention-summary.csv`、`provenance.csv`。逐任务曲线参考 CORE3 图 3 的评价思路，每面板固定一个目标对，灰色是该任务训练期，未来留白；仍使用项目 regret，不是论文 HV。最新完整输出在 `runs/ftn7-core3-figure-comparison-final-20261215`。原图、解读和 Grid／Hopper／Ant 接入顺序见[四环境比较计划](../wiki/blue-print/core3-four-benchmark-comparison.md)。图分开展示当前阶段目标和始终固定的阶段 1 偏好，阴影是三个独立训练种子的最小—最大范围；回收强度图展示每个单元在全程平均被替换的次数。该图的替换总数来自各 run 的 `summary.json`，频率倒数不等于真实寿命。旧版图注已在 `runs/ftn7-wide-recycling-analysis-20261215-corrected` 修正，原输出保留。固定数据学习曲线和归因对照需另外报告，不从策略曲线单独推断机制。

### 逐事件机制审计与局部拆分

[本轮结果](../changelog/2026-12-15-recycling-mechanism-audit.md)补充了全部旧任务的保持、真实复选间隔和小面板过拟合。协议见 [SPEC-014](../specs/014-ftn-recycling-mechanism.md)。以下各命令的输出目录必须不存在：

```sh
uv run --locked python -I scripts/analyze_ftn_recycling_events.py --output runs/example-event-audit
uv run --locked python -I -m cmorl.recycling_probe --output runs/example-factorial
uv run --locked python -I scripts/plot_ftn_mechanism.py --events runs/example-event-audit --factorial runs/example-factorial --output runs/example-mechanism-figures
```

第一项只读事件和评价日志，核对产物哈希及替换总数。第二项读取六个 CBP 阶段 4／5 快照，执行一次同选择的参数×m/v 四组诊断，每组最多 100 次固定全批更新，不新增环境交互；它不等于原生 CBP 长程训练，也不测未见新奖励。结果保存输入与代码哈希，属于有界开发诊断；正式训练仍须使用干净提交和完整运行记录。第三项生成旧目标回退、重复选择与留出误差曲线。环境候选和后续面板修订见[研究安排](../wiki/blue-print/recycling-mechanisms-and-environments.md)。

## CBP-style 成熟期对照（2026-12-16）

协议见 [SPEC-015](../specs/015-ftn-cbp-maturity.md)，结果见[成熟期对照记录](../changelog/2026-12-16-ftn-cbp-maturity.md)。15 组目录为 `runs/ftn7-wide-maturity-20261216-mat{20,100,500,1000,5000}-s{1,2,3}`，每档三个训练种子；宽度 512、五阶段各 100,002 步、每 10,010 步评价、保存阶段快照，仅 `--cbp-maturity` 与种子、运行目录不同。启动时在干净提交 `b180e5e`；每个进程设 `OMP_NUM_THREADS=1`。复跑时输出目录必须不存在，避免覆盖：

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/cmorl-core3-probe \
  --config configs/ftn7-calibration.toml \
  --ftn-data runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py \
  --seed 1 --steps-per-stage 100002 --width 512 --eval-interval 10010 \
  --no-tensorboard --save-checkpoints --method cbp --cbp-maturity 100 \
  --run-dir runs/example-maturity-mat100-s1
uv run --locked python -I scripts/analyze_ftn_maturity.py --output runs/example-maturity-analysis
```

分析脚本核验 15 组 manifest、源码文件哈希、配置一致性、评价点和产物哈希，输出 `policy-summary.csv`、`stage-summary.csv`、`paired-differences.csv`、`recycling-summary.csv`、`event-summary.csv`、`dormancy-summary.csv`、`task-retention-summary.csv`、`provenance.csv` 及 `maturity-policy-curves`、`maturity-endpoints`、`maturity-recycling`、`maturity-task-retention` 四组 PNG、PDF、SVG。最新输出在 `runs/ftn7-wide-maturity-analysis-20261216`。结论只针对固定 `replacement_rate=.005` 下改变年龄门槛；预算匹配、更短门槛、年龄校正效用和功能成熟判据尚未执行。

## 按诊断选择刷新操作（SPEC-018）

[蓝图](../wiki/blue-print/cause-conditioned-refresh.md)解释候选假设，[SPEC-018](../specs/018-cause-conditioned-refresh.md)固定本轮阈值与六臂。以下只读六个已有可信快照，在隔离副本上逐层执行一次干预，每臂最多 100 次固定数据拟合；不新增在线交互、不保存权重、不恢复此前中断的训练。每次输出必须使用新目录：

```sh
uv run --locked python -I -m cmorl.refresh_probe --output runs/example-refresh --updates 100
uv run --locked python -I scripts/analyze_ftn_refresh.py --source runs/example-refresh --output runs/example-refresh-analysis
```

原生 Avalanche Naive 执行拟合；策略评价在训练之外。分析核验输入快照和输出哈希、六臂完整性及随机路由动作数量，先按层／阶段在种子内平均，再等权平均三个训练种子。原 CBP 的候选每层通常只有 2–3 个，因此先报告标签分布、随机分配是否相同，再判断路由有没有信息。固定旧偏好输出漂移只覆盖当前 replay 的状态，不代表旧任务保持；后者另看全部旧任务 regret。[变更和结果](../changelog/2026-12-16-cause-conditioned-refresh.md)明确本轮不包含未见新目标与闭环多次回收。

### 功能成熟门槛与状态开关（SPEC-019）

2026-12-17 已从提交 `b7bfa5b`、`2db1ae6`、`b2cd755`、`15f9058` 逐文件整合默认关闭的开关、测试、配置与脚本；原短程 pilot 产物不在本工作区，数字只作原分支记录引用。开关包括 `--cbp-outgoing-maturity`、`--cbp-outgoing-fraction`、`--cbp-adam-maturity`、`--cbp-adam-fraction` 与 `--cbp-retain-moments`，配置模板为 `configs/ftn7-cbp-maturity-gate.toml`。默认关闭时保持原 CBP／ReDo 数值路径；门槛按层内正值中位数计算，旧实现会同时缩窄候选池与后续预算；[SPEC-020](../specs/020-cbp-decoupled-refresh.md) 已把预算来源和资格过滤拆开。

事件默认逐行写入 `train/events.jsonl`，命令行默认不把完整事件列表保留在内存；需要 `run()` 返回事件或旧式内存汇总时才加 `--retain-events`。`summary.json` 保存每层替换数、年龄合格数、门槛排除数、候选池数、预算不足计数与恢复直方图。核验与汇总入口为 `scripts/analyze_cbp_gate.py`，只读快照审计为 `scripts/analyze_cbp_maturity_signals.py`；两者输出目录均须不存在，运行方法见 `scripts/run_spec019.py --help`。

## CBP 分离接口与有界配对（SPEC-020）

先读 [CBP 研究交接](../wiki/blue-print/cbp-decoupled-refresh-handoff.md) 与 [SPEC-020](../specs/020-cbp-decoupled-refresh.md)。SPEC-020 的分离接口已实现：在线配置新增 `decoupled`、`selection_policy`、`refresh_operation` 与 `selection_seed`，CLI 对应 `--cbp-decoupled`、`--cbp-selection-policy`、`--cbp-refresh-operation` 与 `--cbp-selection-seed`；默认值保持旧路径。本地探针额外支持 `none` 操作。先做面板与事件审计，再运行阶段 A（选择信息）和阶段 B（刷新操作）的有界诊断；每次使用新的输出与分析目录：

```sh
uv run --locked python scripts/audit_cbp_decoupled_panel.py --output runs/example-panel-audit.json
uv run --locked python -m cmorl.decoupled_probe --output runs/example-selection --phase selection --updates 100
uv run --locked python -m cmorl.decoupled_probe --output runs/example-operation --phase operation --updates 100
uv run --locked python scripts/analyze_cbp_decoupled.py --run runs/example-selection --output runs/example-selection-analysis
uv run --locked python scripts/analyze_cbp_decoupled.py --run runs/example-operation --output runs/example-operation-analysis
```

本轮实际产物为 `runs/spec020-panel-audit-20261217.json`、`runs/spec020-selection-20261217`、`runs/spec020-operation-20261217` 及对应 `-analysis-20261217` 目录；结果见[变更记录](../changelog/2026-12-17-spec020-decoupled-probe.md)。实验不新增环境交互、不保存权重；固定面板拟合的留出误差上升只用于同快照配对比较，不把该探针当作长期训练或策略恢复证据。

变化点、逐任务 regret 与绘图分析只读上述两个目录，输出目录须不存在：

```sh
uv run --locked python scripts/analyze_spec020_dynamics.py --output runs/example-dynamics
```

结果与图件说明见[变化点与逐任务比对](../changelog/2026-12-19-spec020-dynamics-analysis.md)。

## 多任务年龄探针（SPEC-022）

当前按 [SPEC-022](../specs/022-multitask-ftn-age-patch.md) 对 [SPEC-021](../specs/021-real-target-age-retention.md) 的修订执行：固定六槽位、四旧目标循环历史、完整循环边界上的同相位未见 water 测试，minerals 保留给后续独立复测。`src/cmorl/age_retention_probe.py` 与 `configs/ftn7-age-retention.toml` 已实现；开发种子 101、102 的校准表冻结 `U=1000` 与 `B=20000`（`B=2000/10000/20000` 均有完整校准记录），seed 1、2、3 为探索性重复，不能当确认结果。固定全路径行为库不含在线环境交互；未启动 CBP、恢复／预防或 FTN 自然日程。

每个输出目录必须不存在；相同 seed 的数值记录可复现，并发运行会改变墙钟。校准与主探索命令示例：

```sh
uv run --locked cmorl-age-retention --config configs/ftn7-age-retention.toml --seed 1 --output runs/example-age-retention-s1
uv run --locked python scripts/analyze_age_retention.py runs/example-age-retention-s1 --output runs/example-age-retention-analysis
uv run --locked python scripts/audit_age_retention_modes.py runs/example-main runs/example-reference
```

`cmorl-age-retention` 默认保存 `manifest.json`、`summary.json`、适配与历史逐偏好 gzip 记录、逐点指标、配对摘要、补全与奖励表审计和优化器快照；命令行可覆盖 `--observation-mode main|full_reference`、`--adaptation-updates`、`--updates-per-stage`、`--snapshot-cycles` 与 `--new-objective`。主探索使用 `main`；`full_reference` 仅用于校准与信息参照。在当前全路径覆盖下，`main` 的旧目标补全值与真实标签逐项相等，`audit_age_retention_modes.py` 检查两者的评估产物和轨迹一致，并单独报告标签计数差异。

本轮实际校准产物在 `runs/ftn7-age-retention-cal-u1000-b{2000,10000,20000}-s{101,102}`，主探索产物在 `runs/ftn7-age-retention-main-u1000-b20000-s{1,2,3}`，主分析在 `runs/ftn7-age-retention-main-analysis-20261220`，模式一致性审计在 `runs/ftn7-age-retention-cal-main-u1000-b20000-s101` 与 `runs/ftn7-age-retention-cal-u1000-b20000-s101` 之间执行；主探索结果见[变更记录](../changelog/2026-12-20-multitask-ftn-implementation.md)。后续按结果另立 CBP 恢复／预防与 minerals 复测批次，不重跑旧 SPEC-010 的已占用输出，也不覆盖现有 run。

### 更长循环历史配置（SPEC-023）

[SPEC-023](../specs/023-age-axis-extension-diagnosis.md) 的年龄轴延长仍复用同一入口，不另写训练循环。`configs/ftn7-age-retention-extended.toml` 固定 `snapshot_cycles = [1, 3, 6, 12, 18, 24]`、`evaluate_history_cycles_only = true`；其他字段与 SPEC-022 冻结协议保持一致。**后续任何更长历史的年龄配置都必须显式写出 `snapshot_cycles`（或命令行 `--snapshot-cycles`），并保持 `updates_per_stage`、`adaptation_updates`、`width`、数据、偏好和分支不变；最大快照循环决定历史总长度，不能只改输出名假设自动延长。** 若旧任务门槛要求继续扩到 36／48 循环，应在配置或冻结表中写明新的循环列表与成本，并新建输出目录，不能覆盖旧 run。

历史扫描只读旧任务指标，不运行适应曲线、不读取 water／minerals 标签；P1 阶段用：

```sh
uv run --locked cmorl-age-retention --config configs/ftn7-age-retention-extended.toml --seed 101 --output runs/example-age-retention-ext-scan-s101 --history-only
uv run --locked python scripts/analyze_age_axis_scan.py runs/example-age-retention-ext-scan-s101 --output runs/example-age-retention-ext-scan-analysis
```

`--history-only` 只写历史指标、阶段表、优化器快照和 `summary.json`，不生成 `adaptation-*` 文件。完整适应批次去掉该 flag（`evaluate_history_cycles_only = true` 仍只记录循环末历史指标）；只改快照列表时同一 seed 的历史前缀必须一致，测试见 `tests/test_age_retention_probe.py`。平台阈值与预算扫描结果须在读取扩展年龄的新目标曲线前冻结，不能由单次扫描结果直接进入探索或确认。

## CMORL 非平稳奖励压力研究（SPEC-024）

2026-12-21 优先级调整见 [CORE3 四环境长期可塑性计划](../wiki/blue-print/core3-long-horizon-plasticity.md)：第 11 节在复核 Nature 的 Methods、Extended Data Fig. 5／Table 5 后，优先研究 MO-Ant 五目标、20M 环境步和固定／变化摩擦配对；Hopper 是第二个文献支持的环境，Grid 不再是 Ant 的前置关卡。以下合成 FTN 方案只是可选诊断。其他环境尚无已验收训练入口，必须先验证奖励、连续控制、可学性与吞吐，不能直接启动 20M 作业。

当前仅有研究规格，尚无实现入口或训练配置。先按 [SPEC-024](../specs/024-cmorl-nonstationary-plasticity-stress.md)实现版本化奖励任务与旧任务独立评价，再通过短程开发校准冻结任务流、预算和评价阈值；不得把 `ftn_extension.py --arm expand` 直接当成多种子新任务实验，也不得覆盖旧奖励表。首批只比较更新量匹配的静止重复与新增奖励目标流；奖励版本突变／逐步漂移另作机制诊断，自然 FTN 日程用于后续关联验证。训练计划不能以“必须出现退化”为目标；只有同一新任务上出现可重复的年龄相关学习变慢，才称为可塑性丧失证据；旧任务版本不变而学新任务后效用下降，才称为灾难性遗忘。CBP 恢复与预防实验需等待压力证据或另行明确研究问题，不在本规格草案下自动启动。

## 在线 CORE3 风格诊断

```sh
uv run --locked cmorl-core3-probe --method none --output runs/core3-tree-none.json
uv run --locked cmorl-core3-probe --method redo --output runs/core3-tree-redo.json
uv run --locked cmorl-core3-probe --method cbp --output runs/core3-tree-cbp.json
```

默认每阶段 600 环境步，共 1800 步；CPU、小树、单 seed，只用于程序诊断。`--steps-per-stage` 必须为树深度的整数倍。ReDo 支持 `--redo-period`、`--redo-threshold`；CBP 支持 `--cbp-rate`、`--cbp-maturity`、`--cbp-decay`，均为待研究配置。奖励编码器首阶段后默认冻结，`--train-reward-encoder` 仅用于可训练消融。完整配置类型在 `core3_probe.py`，结果保存全部参数、日程、实际更新/替换数和实现限制；相同 seed 的数值记录可复现，墙钟时长不保证一致。

当前神经元操作支持显式 Linear/ReLU 拓扑，CPU/MPS 已实测，CUDA 路径待实机验证；不能直接套到 GRU、LayerNorm 或其他拓扑。Adam moments 按切片清零，但参数级 step 保留；target 修改切片同步，正常周期更新不变。详见 [SPEC-004](../specs/004-core3-neuron-recycling.md)。

## Avalanche 使用约定

安装分发名为 `avalanche-lib`，导入名为 `avalanche`。当前复用通用 Dataset/experience stream、Naive、EvaluationPlugin 和 loss metrics。奖励回归使用带 mask 的连续标签，禁止为方便分类 API 而把奖励转成类别或套用 accuracy forgetting。

Avalanche 数据集 task label 恒为 0，训练阶段 ID 不提供给模型。后续 RL transition replay、向量 Q 与 MORL 指标由项目适配；是否复用具体插件以 [接入规格](../specs/003-uv-avalanche.md) 和测试为准。第三方依赖来源见 [vendor](../vendor/README.md)。

## 知识生命周期

- 新研究点先进入 `wiki/blue-print/`，标注来源、推断、假设和反证条件。
- 成熟开发意图写入 `specs/`，给出输入输出、范围和可执行验收。
- 小范围明确修订可直接更新并记 changelog；替代已有方案的 patch 必须独立可读，列出覆盖章节，并在主文档对应位置回链 patch、标记被替代内容。
- 日落方案冻结并记录原因、替代方案与迁移条件，不静默删除历史意图。
- 实现偏离规格时显式列差异；不通过偷偷改规格掩盖偏离。
- 实际变更与验证记入 `changelog/`；实现中学到的约定和坑沉淀 runbook，接口变化沉淀 architecture。

## 科研约定

奖励缺失用 mask；未来目标不进入训练；固定评价偏好、尺度与 reference point。塑性诊断不以回报或 dormant ratio 单项定论。真实奖励参照与近似模型对照明确区分。详见 [实验协议](../specs/002-experiment-protocol.md)。
