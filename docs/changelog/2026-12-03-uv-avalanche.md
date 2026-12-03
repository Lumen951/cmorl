# 2026-12-03：入口结构修正、uv 与 Avalanche

## 用户明确要求

CLAUDE.md 与 AGENTS.md 内容相同；入口遵循天猫文章；Python 统一 uv；使用 Avalanche 研究。

## 实际变更

- 将两份入口重排为仓库地图、快速命令、关键约定速查表、当前状态表，逐字节同步。
- 文档检查增加入口一致性和四块结构检查，继续检查 ≤120 行及相对链接。
- 新增 pyproject、Python 3.11 pin 和 uv.lock，uv 安装项目包与 Avalanche；运行命令去除 PYTHONPATH/系统 Python。
- 新增 Avalanche 固定转移奖励回归：泛型 Dataset/experience stream、Naive、EvaluationPlugin、loss metrics，使用 masked MSE。
- 训练仅用当前可见标签；模型不输入阶段 ID；每轮只评价已遇阶段的固定视图；没有在线 RL 或策略学习。
- 新增 SPEC-003，并同步 README、runbook、architecture 与 vendor。原始 foundation 变更记录保留当时真实状态和旧命令，仅作为历史。

## 已执行验证

- `uv sync` 成功，生成锁文件并安装项目。
- `uv lock --check` 通过；`uv pip check` 通过，已安装依赖兼容。
- `uv run --locked python -m unittest discover -s tests -v`：19 个测试通过，含 Avalanche 实际短训练与评价、mask 梯度、数据流与已有 15 项基础测试。
- `uv run --locked cmorl-smoke --seed 0 --output runs/smoke-uv.json` 成功。
- `uv run --locked cmorl-avalanche-probe --seed 0 --epochs 5 --output runs/avalanche-probe.json` 成功，三个阶段依次产生 1/2/3 个已遇 experience 的有限 loss。
- 实际包版本：Avalanche 0.6.0、Torch 2.5.1、NumPy 1.26.4，CPU 运行。
- `uv run --locked python scripts/check_docs.py` 通过：检查 15 份文档，两份入口逐字节一致，均为 62 行且四块结构齐全。
- `uv sync --locked` 复核通过。

运行有上游 JAXopt 弃用提示，以及 Avalanche 未配置 logger 的提示；本项目通过返回 metrics 保存 JSON，因此评价结果已持久化。这些提示没有造成测试失败。

## 后续

在此基础上实现在线 RL replay 与向量 Q/Envelope；将 Avalanche 的适用策略作为持续学习基线，单独适配回归 mask 和信息预算；继续建设奖励漂移与塑性分叉探针。
