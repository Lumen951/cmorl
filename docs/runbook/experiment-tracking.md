# 保存与查看实验

当前使用 **Git 源码版本 + TOML 配置 + CSV 指标 + 神经元事件 + TensorBoard 标量**。每个实验只保存数据和版本元信息，不复制源码。checkpoint、权重直方图与逐偏好评价默认关闭，需要时显式开启。实现范围见 [SPEC-006](../specs/006-experiment-tracking.md)。

## 开始一次运行

配置放在 [configs](../../configs/)；当前提供 [小树诊断](../../configs/diagnostic.toml) 、[FTN-7 短时接入验证](../../configs/ftn7-pilot.toml) 和 [FTN 开发校准](../../configs/ftn7-calibration.toml)。校准预算及前置条件见 [实验安排](ftn-experiment-plan.md)。优先改配置文件，而不是把所有参数写成长命令。命令行显式参数覆盖配置中的对应值。

```sh
uv run --locked cmorl-core3-probe --config configs/diagnostic.toml --method redo
```

不指定 `--run-dir` 时自动创建带时间、方法、seed 和随机后缀的新目录；指定目录时该目录必须尚不存在。`--output` 仍可额外输出旧格式摘要，但完整轨迹始终进入 run 目录。可用 `--no-tensorboard` 关闭事件文件，CSV 与训练事件仍保存。额外数据使用 `--save-checkpoints`、`--weight-histograms`、`--detailed-evaluation`，也可在 TOML 的 recording 节设置对应字段；这些开关默认均为 false。已移除 `snapshot_sources` 字段和 `--snapshot-sources` 开关，旧输入配置需删去该字段；历史 run 的解析配置仍按原样保留。

一次运行的结构如下：

```text
runs/<run-id>/
  config.resolved.toml        # 完整解析参数、阶段与环境来源
  manifest.json              # 状态、哈希、实际进度、版本与文件索引
  train/
    scalars.csv              # 每次更新 loss、每 episode 可见奖励、定期网络统计
    events.jsonl             # 阶段变化、回收单元与 Q 扰动
  evaluation/
    scalars.csv              # 固定偏好集合的汇总效用与 regret 长表
  tensorboard/               # 本地事件文件
  summary.json               # 完整结果摘要和实现限制
```

CSV 使用长表：每行含 method、seed、stage、environment_step、update、metric 和 value。后续可以用 pandas、Polars、DuckDB 或标准库读取；本项目绘图入口目前只需标准库和 matplotlib。参数数量增加时无需增加大量指标列。

训练 loss 的 CSV 保留每次更新；TensorBoard 默认每 10 次更新记录，FTN 配置为每 25 次。episode 可见奖励、评价和定期休眠率也会记录，权重直方图需要显式开启。休眠率的诊断阈值固定为 .025；这与某次 ReDo 使用的替换阈值是两个字段。没有默认保存所有中间张量或每一步环境录像。

[SPEC-009 覆盖控制](../specs/009-ftn-coverage-control.md) 使用独立入口 `uv run --locked python -m cmorl.coverage_probe --config configs/ftn7-coverage-control.toml --run-dir runs/新目录`。它的目录保存两份带 mask 的轨迹、四组观测/训练 CSV、标签使用计数、实际 Avalanche 诊断、summary 与 manifest；不套用普通五阶段 run 的目录结构或混入 cmorl-plot 的主方法比较。TensorBoard 中的 baseline/update/behavior/both 标量横轴为该阶段展示的转移数，数据复用不计为新交互。运行前须提交干净版本，目录已存在则拒绝。

## 打开 TensorBoard

```sh
uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

浏览器访问 http://127.0.0.1:6006/ ，勾选要对比的 runs。Scalars 中可查看 `train/q_loss`、`train/observed_reward_mse`、`evaluation/all_seen/mean_regret` 和固定旧目标组；开启权重直方图后可在 Histograms 中查看共享层权重；Text 中查看解析配置。TensorBoard 平滑只是显示处理，核对原始曲线时把 smoothing 调成 0。

所有曲线的横轴默认是环境交互数。CSV 同时保留梯度更新数，UTD 大于一时不能把同一个交互坐标下的多次更新视为独立重复样本。已遇目标全集随阶段变化，因此全集均值按阶段解释；固定旧目标组适合纵向比较。

记录器不向外部服务上传数据。Avalanche 的监督诊断可通过其 `TensorboardLogger` 使用相同查看工具；本项目在线 RL 直接写 SummaryWriter，避免套用分类训练循环。

## 重建图表

```sh
uv run --locked cmorl-plot \
  --runs runs/ftn7-tracked-20261203-none runs/ftn7-tracked-20261203-redo runs/ftn7-tracked-20261203-cbp \
  --output-dir runs/analysis-ftn7-example \
  --metric all_seen/mean_regret
```

输出 PNG、SVG、PDF，以及 `measurements.csv`、`plot_points.csv` 和 `provenance.json`。用 `--theme dark` 生成深色图；`--split train --metric q_loss` 绘制训练指标；固定旧目标可选 `--metric phase-1/mean_regret`。相同输出目录不会覆盖。

绘图器拒绝混合环境、任务序列、预算或其他非方法配置；同一方法的不同配置也需分开比较。重复 method/seed 不作为独立实验。多 seed 图的阴影是样本标准差，不是置信区间；单 seed 图不画误差带。UTD 大于一时，训练图按每个 seed 在同一环境步的最后一次记录绘制，完整逐更新数据仍在原 CSV 中。

旧 JSON 也可作为 `--runs` 输入，例如 `runs/core3-neuron-pilot-20261203T183422/cbp.json`。只能导出当时保存的评价采样点，不能补造 loss、权重或 checkpoint。旧的可训练奖励编码器运行与后来的默认冻结版本必须分开比较；这些差异由配置检查识别。

## FTN 分层诊断与 Avalanche

[诊断配置](../../configs/ftn7-diagnostics.toml) 使用五阶段各 2,100 步、每 350 步评价，总计每方法 10,500 环境步；这是独立测量批次，不能与 70k 校准混合末值。TOML 的 diagnostics 节默认关闭，显式开启后新增 evaluation/diagnostics.jsonl，记录逐偏好终点、动作分差、固定探针和包的实际指标名称。密集目标对格点为 21/41 点；各已遇目标前缀保留同一组随机偏好，以便跨阶段比较固定条件。梯形积分与格点均值分别记录。

```sh
uv run --locked cmorl-core3-probe \
  --config configs/ftn7-diagnostics.toml \
  --ftn-data runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py \
  --method none --seed 1
```

Avalanche 的 evaluation experience 对应固定偏好组，使用真实 Naive.eval 与自定义 Regret/Utility 指标；每阶段末再用独立教师进行三分支固定数据拟合。分支由 Naive 实际训练，每个 20 次全量 batch 更新，不改主网络或 optimizer。输入/教师跨阶段保持，但 GRU 序列变长，因此不能只靠这组拟合宣布塑性丧失。诊断数学口径和隔离要求见 [SPEC-008](../specs/008-ftn-diagnostics.md)。

TensorBoard 的 evaluation/diagnostics 下可查看固定 pair/prefix 的 regret、soft_anchor 辅助策略、fixed_probe Q 误差和 reward 终点覆盖；train/diagnostics 下可查看梯度范数与参数更新量。拟合分支的逐更新 loss 和 Avalanche 指标保存在 JSONL/summary，拟合更新数不能加到在线环境步或在线梯度更新数中。完整奖励只写入评价，不进入 train 或 checkpoint；默认仍不保存 sources 或权重。

## FTN-7 数据与短运行

显式获取固定来源数据到新的下载目录，随后运行：

```sh
uv run --locked cmorl-ftn-data runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py
uv run --locked cmorl-core3-probe \
  --config configs/ftn7-pilot.toml \
  --ftn-data runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py \
  --method redo
```

下载前需先创建一个新的空父目录；示例目录/文件若已存在，加载现有文件即可，不重复下载覆盖。下载数据只按 SHA-256 和 AST 字面量解析，不 import 或执行。资产来自固定官方版本，保存在 `runs/`，不作为本项目原创代码再分发。来源及许可事实见 [核验记录](../vendor/core3.md)。

当前 FTN 使用正式深度、叶奖励和五阶段序列；Q 用坐标状态、目标 ID/偏好 GRU、四层共享 MLP、动作输出头，并保留跨阶段奖励表。pilot 每阶段 210 步、共享宽度 64，其他训练时序也有偏离；结果标为 `ftn7_core3_port_pilot`，不能称为完整论文复现。

## 训练设备

默认 `--device cpu`；Apple GPU 使用 `--device mps`，NVIDIA GPU 使用 `--device cuda`。`--device auto` 会按 CUDA、MPS、CPU 选择，显式选择不可用设备时报错。CPU/MPS 已实测，CUDA 路径本机未验证。按用户要求，实际训练选择同配置测得更快的设备；auto 只按可用性选择，不会自动测速。本次 FTN 的小模型/batch 设置选用 CPU，改变规模后重新测量。

```sh
uv run --locked cmorl-core3-probe \
  --config configs/ftn7-calibration.toml --device mps \
  --ftn-data runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py \
  --method none --seed 1
```

TOML 的 training 节也可设置 `device`。manifest 记录实际设备和 Q/target 的参数设备；GPU 运行应检查参数设备确实是 GPU，而不只检查命令行。环境交互与回收统计在 CPU；模型前后向、参数/优化器切片在所选设备。本轮不启用 MPS fallback。计时包含设备同步；小模型、batch=32 的实测 MPS 比 CPU 慢，不能直接宣称加速，详见 [设备记录](../changelog/2026-12-04-gpu-device.md)。

## checkpoint 与失败记录

显式开启 `--save-checkpoints` 后，阶段末保存模型、target、优化器、当前 replay、奖励表或神经奖励模型、CBP 统计及随机数状态。可信的本地产物可用 `torch.load(path, map_location="cpu", weights_only=True)` 和 `restore_agent(state)` 重建；显式 `restore_agent(state, device="cpu")` 可在 CPU 重建 GPU 状态，测试覆盖恢复后的相同更新。当前没有 `--resume`，不声称能够自动从任意中间环境步继续训练。

运行失败或可捕获中断时写入 manifest，保留已落盘指标；不要删除失败运行再只统计成功者。阶段间没有额外快照，机器断电或强制杀进程也不能保证最后状态写出。manifest 记录代码文件哈希、Git commit 和 dirty 状态，不复制源码。正式实验前先提交改动，并用 `git status --short` 确认干净；运行后核对 manifest 的 commit 非空且 dirty=false。哈希可以识别代码是否相同，不能还原未提交代码。历史无 Git 的结果保持原标记，不能事后补填新 commit。

## 什么时候增加其他平台

| 工具 | 适合用途 | 当前处理 |
| --- | --- | --- |
| TensorBoard | 实时曲线、直方图和本地训练排查 | 已接入，当前默认 |
| MLflow | 运行检索、参数筛选、artifact 索引与更系统的实验管理，可用本地 SQLite | 后续运行数量增多时再接入，当前未安装 |
| W&B | 托管或离线实验管理、协作与参数搜索 | 当前未接入，未上传实验 |
| Avalanche | 持续学习的策略、插件和评价组织；可接上述 logger | 已用于固定数据诊断，与记录工具配合 |

接口依据：[PyTorch TensorBoard](https://pytorch.org/docs/2.5/tensorboard.html)、[Avalanche v0.6 loggers](https://github.com/ContinualAI/avalanche/blob/v0.6.0/docs/gitbook/from-zero-to-hero-tutorial/06_loggers.md)、[MLflow 本地数据库](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/)。
