# 2026-12-17：CBP 成熟度信号的快照审计与候选门槛

## 本轮完成内容

这一轮把“如何判断新单元已经成熟”拆成两个可测量的量：出边 L1 范数和入边权重行的 Adam 二阶矩范数。新增只读审计脚本 [`scripts/analyze_cbp_maturity_signals.py`](../../scripts/analyze_cbp_maturity_signals.py)，读取 [SPEC-015](../specs/015-ftn-cbp-maturity.md) 的五个成熟期、三个训练种子、阶段 4 与 5 末共 30 个快照；脚本核验 manifest、解析配置摘要和 checkpoint 哈希，不训练模型、不评价策略，也不改写已有产物。

同时，在 [`src/cmorl/plasticity.py`](../../src/cmorl/plasticity.py) 增加默认关闭的可选开关：`outgoing_maturity`、`outgoing_fraction`、`adam_maturity`、`adam_fraction` 与 `retain_moments`。前两者按层内正出边范数的中位数过滤候选，接着按正 Adam 二阶矩行范数的中位数过滤；`retain_moments` 决定回收时是否保留被选单元的 Adam 矩切片。默认值保持原 CBP/ReDo 数值路径不变。CLI 同步增加对应参数，下一轮在线实验可直接用配置开关；本轮没有启动在线训练。

## 快照观察

以 `maturity=20` 的 6 个快照（种子 1–3、阶段 4 与 5）合并看，每层年龄大于 20 的候选平均约 463.5 个（每快照 463 或 464 个）。两个门槛都主要集中在刚被回收不久的单元：

| 层 | 年龄合格候选 | 出边门槛排除（0.25×本层正范数中位数） | Adam 门槛排除（0.1×本层正二阶矩中位数） | 两门槛同时排除 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 463.5 | 98.2 | 107.2 | 109.8 |
| 1 | 463.5 | 146.5 | 157.0 | 179.8 |
| 2 | 463.5 | 58.2 | 49.2 | 59.7 |
| 3 | 463.5 | 25.2 | 15.7 | 25.8 |

按 30 个快照合起来算，同时满足两个门槛的候选占年龄合格候选的 79.8%，即约 20.2% 的候选会被挡在替换之外。被挡的单元以低年龄、低出边、低 Adam 二阶矩为主，而不是随机分布。

`maturity=20` 快照中，刚回收单元的年龄分档统计（对每个快照先取该层中位数，再对 6 个快照取均值；比值分母是该层正值的快照中位数）：

| 年龄（更新） | 第 1 层出边比值 | 第 1 层 Adam 二阶矩比值 | 第 1 层效用 | 第 2 层出边比值 | 第 2 层 Adam 二阶矩比值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 1–5 | 0.013 | 3.4e-9 | 0.002 | 0.039 | 2.0e-6 |
| 6–20 | 0.054 | 3.0e-6 | 0.055 | 0.134 | 1.4e-4 |
| 21–50 | 0.096 | 9.2e-5 | 1.20 | 0.266 | 9.4e-3 |
| 51–100 | 0.133 | 1.3e-3 | 5.77 | 0.286 | 9.9e-3 |
| > 10000 | 1.109 | 1.97 | 12.33 | 2.418 | 7.68 |

年龄 21–50 的第 1 层在 `maturity=20` 下只有 5 个单元，单独看样本很少；整张表只说明被选中单元在回收后的一段时间里，出边和 Adam 统计都远低于从未被选过的单元。`maturity=100` 的快照里，年龄 51–100 的单元中位出边比值在第 1 层为 0.428、第 2 层为 0.850；这支持“更长的等待伴随更多出边恢复”，但不同成熟期的替换制度和存活单元不同，不能把跨组的快照差异当成纵向恢复轨迹。SPEC-015 已显示整体拉长年龄门槛会让策略表现变差，所以下一步要验证的是按单元状态门控，而不是再次全局延长门槛。

## 下一步实验

[SPEC-019](../specs/019-cbp-adam-maturity-gate.md) 预注册了固定 FTN-7、宽 512、五阶段的六组配对对照：原始 CBP、只保留 Adam 矩的 CBP、出边门槛、Adam 二阶矩门槛、双门槛，以及双门槛下保留 Adam 矩切片的切换组。六组都沿用原效用排序和相同的参数重置、出边清零与 target 同步操作，只改变“谁有资格被替换”以及“回收时是否清 Adam 矩”。在自然替换量之外，还要报告各层实际替换数、候选池大小和未满足的预算，避免把“换得更少”误当成判断更准确。本轮只准备了机制开关、快照审计和规格，没有运行新在线训练。

## 验证

- `uv run --locked python -m unittest discover -s tests -p 'test_core3_probe.py' -v`：12 项通过，覆盖出边门槛、Adam 门槛、保留 Adam 矩与配置校验。
- `uv run --locked python -I scripts/analyze_cbp_maturity_signals.py --runs-root /Users/lumen/Developer/research/CMORL/runs --output runs/cbp-maturity-signal-audit-20261217`：30 个快照完成，产物在本地 `runs/cbp-maturity-signal-audit-20261217`。
- `uv run --locked python -m unittest discover -s tests -v`：121 项通过；1 项错误来自 `test_age_probe` 缺少本地 `runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py`，与本次改动无关。
- `git diff --check`：通过。
- `uv run --locked python scripts/check_docs.py`：因 worktree 中 `AGENTS.md` 与 `CLAUDE.md` 不逐字节一致而退出；未修改入口文件。单独复核全部本地 Markdown 链接，无缺失目标。
