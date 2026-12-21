# 2026-12-17：CBP 功能门槛六组短程 pilot 与流式记录

## 本轮完成内容

本轮把 [SPEC-019](../specs/019-cbp-adam-maturity-gate.md) 的六组实现接成可复跑批次，并用种子 1、2、3 完成每阶段 2,002 步的短程 pilot。每个 run 训练 5 个阶段、10,010 个环境步、9,695 次更新；这是完整协议每阶段 100,002 步的 1/50，只用于检查开关、存储、事件剂量和分析流程，不用于判断方法优劣。

[`scripts/run_spec019.py`](../../scripts/run_spec019.py) 为 6 个分组各跑 3 个种子，共 18 个新目录。启动前工作区干净，全部 run 的 manifest 记录同一提交 `2db1ae6`、`dirty=false` 和相同的源码文件哈希；批次在 2026-12-17 04:29:54–04:37:48 UTC 完成。单 run 墙钟 140.1–176.5 秒，平均 154.7 秒；运行时使用 6 个 worker，并把 OMP、MKL、OpenBLAS 和 NumExpr 的线程数设为 1。[`scripts/analyze_cbp_gate.py`](../../scripts/analyze_cbp_gate.py) 核验全部 manifest、配置摘要、步数、更新数、分组开关和产物哈希，再输出阶段汇总、剂量汇总、复选间隔与配对差异。本地产物位于 `runs/ftn7-cbp-gate-pilot-20261217-*` 和 `runs/ftn7-cbp-gate-pilot-20261217-analysis`。

## 保存与内存

训练入口把逐更新标量写入 `train/scalars.csv`，把事件逐行写入 `train/events.jsonl`。命令行默认 `retain_events=false`，运行中的事件只落盘，不再累积到内存列表；只有需要 `run()` 返回完整事件列表时才开启 `--retain-events`。`summary.json` 保存每层替换数、年龄合格候选数、门槛排除数、候选池、预算不足计数和五类恢复直方图，不保存完整事件列表。

pilot 的每个 run 目录约 68–70 MiB：五个阶段 checkpoint 约 62.6 MiB，事件文件约 1.8–2.7 MiB，训练标量约 3.7–4.0 MiB，评价标量约 69 KiB。18 个 run 的 manifest 都是 `completed`，分析脚本按 SHA-256 校验了产物。

在提交 `2db1ae6` 上另跑了两次 5,005 环境步的短基准。默认流式记录的 `runs/mem-stream-1001` 峰值 RSS 为 303,267,840 字节；开启 `--retain-events` 的 `runs/mem-retain-1001` 峰值为 296,042,496 字节。该短基准只有 4,675 条事件，两者没有可分辨的内存差异；流式记录避免的是长程运行随事件数量增长的内存。本次 pilot 的单个 run 已有约 7,700–9,700 条事件，完整协议每个 run 有 499,695 次更新，预计接近 50 万条事件。

## Avalanche 的实际使用

本轮沿用 [SPEC-003](../specs/003-uv-avalanche.md) 和 [SPEC-008](../specs/008-ftn-diagnostics.md) 的分工：Avalanche 负责固定数据评价和隔离拟合，在线环境交互与向量 Bellman 更新仍由项目代码执行。

重新运行 `cmorl-avalanche-probe --seed 0 --epochs 5` 后，输出保存到 `runs/avalanche-probe-20261217-rerun.json`。这次运行耗时 3.85 秒，峰值 RSS 为 491,814,912 字节；A→B→A-return 三个阶段都产生了有限的 `Loss_Exp` 指标，记录的版本为 `avalanche-lib 0.6.0`、`torch 2.5.1`、`numpy 1.26.4`。

诊断运行 `runs/avalanche-diag-gate-s1` 使用 `configs/ftn7-diagnostics.toml`，开启出边门槛与 Adam 二阶矩门槛，完成 10,185 次在线更新。`summary.json` 记录 `evaluation_engine` 为 `avalanche`；固定偏好评价走 `Naive.eval` 与自定义 Regret/Utility 指标，阶段末隔离拟合分支由 `avalanche.Naive` 训练。该诊断同时保存了每层的门槛排除数、年龄合格数和候选池，预算不足计数为 0。

## 替换剂量与复选间隔

`dose-summary.csv` 按层汇总 3 个种子的替换总数。原始 CBP 和只保留 Adam 矩的 CBP 都在每层替换 22,518 个单元。开启门槛后，实际替换数明显下降，并且不同层不同：`outgoing_gate` 每层约 14,463–21,667 次，`adam_gate` 约 3,401–5,262 次，`both_gate` 约 2,977–4,795 次，`both_gate_retain` 约 7,344–11,153 次。替换预算每步按过滤后的候选数累积，候选池缩小会让预算同步变小；因此这些组与 `cbp20` 的自然剂量不同，不能把策略差异直接归因于判断更准。

`event-summary.csv` 从 `train/events.jsonl` 统计同一层单元两次被选的间隔。第 1 层上，`cbp20` 的复选间隔中位数为 21 次更新，约 99.9% 的重复间隔不超过 `maturity + 2`（22）；`both_gate` 的中位数升到 102–123，该比例降到 1.3%–3.0%；`both_gate_retain` 的中位数为 70–80，该比例为 0.02%–0.17%。同一层唯一被选单元数从 `cbp20` 的 196–252 升到 `both_gate` 的 436–445。事件单位是单个种子内的单元，不是独立重复样本；这些数字说明门槛改变了复选结构，不能单独证明策略收益。

## 策略指标

`arm-summary.csv` 保存 3 个种子的均值、最小值和最大值。下表给出第 5 阶段末的 `current`、`old_phase1`、`all_seen` mean regret 与 `all_seen` 的阶段内采样 AUC 均值；括号内为 3 个种子的范围，数值越低越好。

| 分组 | 当前目标 regret | 阶段 1 旧偏好 regret | 全部已遇目标 regret | 全部已遇目标 AUC |
| --- | --- | --- | --- | --- |
| `cbp20` | 2.60 [0.92, 3.58] | 0.61 [0.45, 0.76] | 1.02 [0.89, 1.18] | 1.17 |
| `cbp20_retain` | 3.42 [1.69, 5.67] | 1.05 [0.48, 1.91] | 1.09 [1.02, 1.18] | 1.18 |
| `outgoing_gate` | 4.80 [2.94, 6.12] | 1.31 [0.92, 1.74] | 1.39 [1.16, 1.61] | 1.34 |
| `adam_gate` | 2.35 [2.21, 2.46] | 3.40 [2.26, 5.39] | 2.52 [2.17, 2.96] | 2.83 |
| `both_gate` | 2.62 [2.29, 3.12] | 3.99 [1.69, 7.18] | 2.28 [2.06, 2.54] | 2.56 |
| `both_gate_retain` | 4.32 [3.16, 5.11] | 1.77 [0.98, 3.07] | 1.91 [1.30, 2.48] | 1.90 |

pilot 中门槛组没有显示一致优势。第 1–4 阶段 `adam_gate` 和 `both_gate` 的当前目标 regret 均值都高于 `cbp20`；第 5 阶段 `adam_gate` 的当前目标 regret 较低，但它的旧偏好保持和全部已遇目标 regret 更高。`both_gate_retain` 在多项指标上低于 `both_gate`，不过两者的候选池、筛选结果和实际替换数不同，不能把差异单独归因于保留 Adam 矩。

## 限制与下一步

这轮只有 3 个训练种子，且每阶段只有完整协议的 1/50；阶段末指标的范围较大，不能写成方法优劣或机制结论。`both_gate_retain` 与 `both_gate` 的选择集合也不完全相同，保留 Adam 矩的因果检验需要固定同一选择对照。

正式比较前还缺一组独立校准：按 SPEC-019 的要求，用较低的 `replacement_rate` 跑 `cbp20`，使总替换量接近各门槛组，再按匹配剂量报告主比较。pilot 的自然剂量只能给出粗略的率范围（约 0.001–0.004，取决于分组），具体率须由独立校准批次锁定，不能根据主结果反复调整。每阶段 100,002 步、18 个 run 的正式批次尚未启动。

## 对比图与下一步

[`scripts/plot_cbp_gate_pilot.py`](../../scripts/plot_cbp_gate_pilot.py) 读取 `stage-summary.csv`、`event-summary.csv` 与 `provenance.json`，生成三幅对比图：各阶段三类 regret 的均值和种子范围、替换剂量与第 1 层复选间隔、阶段 5 的旧偏好保持与新目标 regret 权衡。输出目录必须尚未存在；PNG、PDF 与 SVG 同时写入。

```sh
uv run --locked python -I scripts/plot_cbp_gate_pilot.py \
  --summary-dir runs/ftn7-cbp-gate-pilot-20261217-analysis \
  --output runs/ftn7-cbp-gate-pilot-20261217-figures
```

三幅图把 pilot 的主要限制放在一起。`cbp20` 每个 run 共替换 90,072 次（4 层合计），第 1 层复选间隔中位数为 21 次更新，99.9% 的重复间隔不超过 22；门槛组的组均值把中位数拉长到 23–111 次，同时把总替换数降到 `cbp20` 的 17.4%–83.5%。其中 `both_gate` 为 15,659 次（17.4%），`adam_gate` 为 17,632 次（19.6%），`both_gate_retain` 为 39,329 次（43.7%）。门槛确实改变了候选池和复选结构，但替换预算随候选池同比例缩小，使剂量与筛选质量无法分开。

阶段 5 的 `old_phase1` 上，四个门槛组在 3 个种子中都高于同一批 `cbp20`，均值从 0.61 升到 1.31–3.99；它们的 `all_seen` 也全部更高。当前目标 regret 在阶段 5 有升有降，前 4 阶段则由 `adam_gate` 和 `both_gate` 更高，因此短程结果没有呈现一致的新学习收益。`cbp20_retain` 与 `cbp20` 的差距较小，单独保留 Adam 矩没有显示稳定改善；`both_gate_retain` 与 `both_gate` 的候选池、剂量和选择集合都不同，现阶段也不能把两者差异归因于保留矩。

这些结果不支持直接把当前门槛设计带入每阶段 100,002 步的正式批次。下一步先做两个短程控制：第一，固定预算门槛组，让替换预算继续按年龄合格池累积、不随门槛过滤后的候选池缩小，在相同替换量下比较门槛选择与 `cbp20`，候选不足时单独记录 shortfall；第二，按 SPEC-019 用独立校准批次降低 `cbp20` 的 `replacement_rate`，使它匹配各门槛组的自然剂量，回答“门槛组是否只是换得更少”。两项都应先跑短程 pilot，锁定预算和率后再决定是否投入长程。保留 Adam 矩则先用同一选择集合对照，避免把选择差异当成状态切换效应。

## 验证

- `uv run --locked python -m unittest discover -s tests -v`：128 项通过，覆盖流式事件记录、分组开关、恢复直方图和产物记录。
- `uv run --locked python -I scripts/analyze_cbp_gate.py --runs-root runs --batch-name ftn7-cbp-gate-pilot-20261217 --output runs/ftn7-cbp-gate-pilot-20261217-analysis`：18 个 run 全部通过 manifest、配置、步数、更新数和产物哈希审计。
- `uv run --locked python -I scripts/plot_cbp_gate_pilot.py --summary-dir runs/pilot-summary --output runs/ftn7-cbp-gate-pilot-20261217-figures`：从附件恢复的汇总 CSV 生成三幅图的 PNG、PDF 与 SVG；脚本核验了 6 个分组、3 个种子、5 个阶段和 4 层事件行完整性。
- `git diff --check`：通过。
- `uv run --locked python scripts/check_docs.py`：因 worktree 中 `AGENTS.md` 与 `CLAUDE.md` 不逐字节一致而退出（`CLAUDE.md` 带有平台运行时块）；本轮未修改入口文件，另复核新增和修改文档的相对链接均指向存在的文件。
- `uv run --locked cmorl-avalanche-probe --seed 0 --epochs 5 --output runs/avalanche-probe-20261217-rerun.json`：3.85 秒完成，3 个阶段均输出有限 `Loss_Exp`。
