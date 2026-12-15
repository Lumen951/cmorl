# 研发与实验约定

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
