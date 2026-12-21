# 2026-12-21：SPEC-023 更长循环配置实现与 P1 历史扫描

本轮实现 SPEC-023 P0 的长循环配置、历史扫描入口与只读分析脚本，并启动种子 101 的 24 循环历史扫描；没有运行适应诊断、探索种子或 CBP 实验。

## 实现

- `src/cmorl/age_retention_probe.py` 增加 `history_only` 与 `evaluate_history_cycles_only` 选项及 CLI 开关 `--history-only`、`--history-cycle-evaluation-only`。`history_only` 只推进历史、保存每循环旧任务指标、阶段表、优化器快照与摘要，不生成 `adaptation-*` 文件；默认关闭时保持 SPEC-022 路径。
- 新增 `configs/ftn7-age-retention-extended.toml`：`snapshot_cycles = [1, 3, 6, 12, 18, 24]`，其他协议字段沿用 SPEC-022，`evaluate_history_cycles_only = true`；后续更长历史配置必须在配置中显式写出循环列表。
- 新增 `scripts/analyze_age_axis_scan.py`：只读核验 manifest 和产物哈希，输出每循环旧任务纯目标、旧任务对、平台候选判据和优化器矩摘要。
- `tests/test_age_retention_probe.py` 新增历史扫描、循环末评价和快照列表前缀不变性测试；完整测试 146 项通过。
- 文档更新：`docs/runbook/README.md` 与 `docs/architecture/README.md` 说明更长循环配置和命令；`docs/specs/023-age-axis-extension-diagnosis.md` 增加实现记录。

## P1 历史扫描

两个开发种子都完成了 24 循环、96,000 次历史更新的只读扫描：种子 101 用时约 515 秒（`runs/ftn7-age-retention-ext-scan-u1000-s101`，分析 `runs/ftn7-age-retention-ext-scan-analysis-20261221`），种子 102 用时约 495 秒（`runs/ftn7-age-retention-ext-scan-u1000-s102`，分析 `runs/ftn7-age-retention-ext-scan-analysis-s102-20261221`）。两者的循环 1、3、6 旧任务指标分别与 SPEC-022 校准产物 `runs/ftn7-age-retention-cal-u1000-b20000-s{101,102}` 逐项一致，说明快照列表和历史扫描模式未改变共享前缀。

种子 101 的旧任务纯目标平均 regret 从循环 1 的 `2.92`、循环 6 的 `2.30` 降到循环 11 后的约 `0.66–1.02`，已训练旧任务对平均 regret 从 `2.78`、`1.51` 降到约 `0.40–0.84`；候选平台阈值在循环 18 和 23 同时满足，循环 24 因旧任务策略再次翻转回升到 `1.02`／`0.70`。种子 102 的旧任务纯目标平均 regret 从循环 1 的 `4.20`、循环 6 的 `2.69` 降到循环 15 后的约 `0.41–1.10`，旧任务对从 `3.09`、`1.07` 降到约 `0.24–0.55`；候选平台在循环 17、23、24 满足。两个开发种子共同满足候选阈值的循环是 23；它们都显示旧能力在约 11–16 循环后进入一个带策略翻转的低 regret 区间，而不是在 6 循环前已巩固。

按 SPEC-023 第 3.1 节门槛，目前没有同时满足“循环 24 未达标且最近两循环继续下降”的自动扩展条件，因此没有自动启动 36／48 循环；P2 的冻结表需要在两个开发种子上确定平台窗口、最终年龄集合与预算校准，再决定是否另跑更长历史。扫描脚本只做旧任务描述性判定，不据此决定适应预算或年龄效应结论。

优化器矩摘要显示二阶矩均值在循环 12 后明显变大并持续波动，说明长历史不仅重复更新旧任务，也改变了优化器状态；后续适应诊断需同时报告切换前旧任务熟练度，不能把年龄差量单独归因于年数。

## 限制

历史扫描只读取旧任务指标，不包含新目标适应曲线；候选平台阈值尚未由开发种子冻结，不能把本记录当作年龄效应或 CBP 结论。
