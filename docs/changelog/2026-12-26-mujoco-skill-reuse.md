# 2026-12-26 MuJoCo 基线、分阶段计划与冻结快照评价

[基线表](../wiki/mujoco-baselines.md)分别记录 1M 多训练种子结果、11 项 v5 单权重复评、Farama 的训练预算、SB3 默认值、Zoo TD3 v4 和本地 D3 配置。外部材料只作引用，本次未引入权重、代码或依赖。

[研究蓝图](../wiki/blue-print/mujoco-skill-reuse-plan.md)保留核心假设与论文线索。[SPEC-027](../specs/027-mujoco-skill-reuse.md)把实验分成资料与输入核验、冻结评价、任务校准、持续学习、原因排查五个阶段。旧 SPEC-026 的门槛与结果不变。新任务要求另验实际运动，原因见[触地复查](2026-12-26-hopper-v5-transfer.md)。

## 已实现与验证

[只读评价脚本](../../scripts/eval_hopper_skill_reuse.py)按历史相位配对，取共同已遇目标，去重网格顶点，并用不同初态做选择和计分。保留负差值，逐项报告均速档的保留和替换。完整输出格式和交接命令见[执行手册](../runbook/hopper-skill-reuse.md)。

- 已核对已有 Hopper 配置、评价脚本和 45 份本地 `audit.json` 或 `config.resolved.toml`，未发现显式占用 9400～9431、9500～9531 的记录。这项检查不能穷尽未记录的随机初态。
- 真实输入预检通过，seed 101、102 各六份父快照，共 12 份，网格大小为 11、30、30。五个源 run 的清单均标记 dirty，按开发数据使用。预检未产生评价回合。
- [新增 8 项测试](../../tests/test_hopper_skill_reuse.py)覆盖网格、配对、留出选择、负差值、运动换算、旧档替换、错误年龄与合成文件输出。全仓 203 项测试通过。文档检查覆盖 150 份文件，`git diff --check` 与新增文件尾空白检查通过。

## 未执行与限制

本次开发未启动 Phase 1 完整评价或新训练。后续已完成[冻结评价与分种子分析](2026-12-27-hopper-skill-reuse-p1.md)和 [Phase 2A 标准基线验收](2026-12-27-hopper-v5-phase2a-results.md)。均速档只能筛查行为差异，因此 Phase 2B～4 仍需校准原生运动，并开发新奖励、接触事件评价与 Avalanche 在线调度。现有训练器、父历史和旧分支未修改。
