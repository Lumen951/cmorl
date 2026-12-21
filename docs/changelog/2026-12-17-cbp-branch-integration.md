# 2026-12-17：CBP 分支整合与下一轮规格草案

## 本轮完成

本轮先把另一条工作线的默认关闭能力和文档逐文件整合到当前工作区，再写下下一轮独立规格草案 [SPEC-020](../specs/020-cbp-decoupled-refresh.md)。整合来源固定为 `b7bfa5b`、`2db1ae6`、`b2cd755` 与 `15f9058`，没有整批合并分支、附件、运行目录或 agent 快照，也没有覆盖当前 SPEC-018 的代码、测试和交接文档。

整合内容如下：

- 来源提交 `b7bfa5b`、`2db1ae6`：在 `src/cmorl/plasticity.py` 加入默认关闭的出边门槛、Adam 二阶矩门槛、`retain_moments` 开关、候选池与恢复计数；`src/cmorl/experiment_cli.py` 加入对应命令行开关；`src/cmorl/core3_probe.py` 加入逐行流式事件记录与按需保留事件列表；补齐 `tests/test_core3_probe.py`、`tests/test_tracking.py` 与 `configs/ftn7-cbp-maturity-gate.toml`。
- 来源提交 `2db1ae6`、`15f9058`：带入 `scripts/run_spec019.py`、`scripts/analyze_cbp_gate.py`、`scripts/analyze_cbp_maturity_signals.py`、`scripts/plot_cbp_gate_pilot.py` 及 `docs/specs/019-cbp-adam-maturity-gate.md`、两份对应变更记录，保持文档链接完整。

SPEC-020 草案固定下一轮的四个决定：预算按声明池累积并把计划与实际剂量、缺口分开；资格门槛只过滤候选；选择位置记录独立 RNG 与并列处理；刷新操作固定参数提议、切片范围和 target 规则。草案安排阶段 A 在选择固定时比较选择信息，阶段 B 在位置固定时比较参数与状态操作；状态路由、数值判定界限和闭环训练明确留待后续规格与独立校准，不在草案中授权启动。

## 边界与未完成事项

SPEC-019 的原始短程 pilot 与快照审计产物不在当前工作区，导入的变更记录只保留原分支记录的数字和限制，不把它们当作本轮重新核验的原始 run。此前停滞的 `agecorr` 成熟期 100 三组没有继续启动或改写；本轮不启动任何在线训练，不生成新实验产物。全部分支改动仍留在工作区，未执行 commit、merge 或 push。

## 验证

- `uv run --locked python -m unittest discover -s tests -v`：128 项通过，包含新增门槛、保留矩、恢复直方图、流式事件和命令行测试。
- `uv run --locked python scripts/check_docs.py`：通过，共 86 份原创文档，入口一致性、行数与本地链接检查通过。
- `git diff --check`：通过。
