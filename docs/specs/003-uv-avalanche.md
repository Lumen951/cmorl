# SPEC-003：uv 工程环境与 Avalanche 接入

日期：2026-12-03。来源：用户明确要求入口文件内容一致、遵循天猫入口结构、使用 uv 和 Avalanche。

## 开发入口

AGENTS.md 与 CLAUDE.md 内容逐字节一致，均 ≤120 行，包含仓库地图（目录树）、快速命令、关键约定速查表和当前状态表。Identity / Boundary / Validation 的详细内容在 runbook，入口只保留摘要和链接。文档检查验证一致性、行数和四个板块；不安装额外入口同步钩子。

## 工程环境

使用 uv 管理 Python 3.11、项目 `.venv`、包元数据和依赖。`pyproject.toml` 声明研究依赖，`uv.lock` 保存解析结果，`.python-version` 固定 Python minor。默认命令 `uv sync --locked` 和 `uv run --locked ...`；无需 PYTHONPATH。

引入 `avalanche-lib==0.6.0`，导入名称为 `avalanche`；搭配 Torch 2.5.1、torchvision 0.20.1 和 NumPy 1.26 系列作为本轮验证环境。不是对未来版本兼容性的承诺。升级通过 uv 更新并重新运行集成测试，禁止只改文档或手工修改锁文件。

## Avalanche 的首个使用场景

实现 `cmorl.avalanche_probe`，调用 Avalanche 的 `AvalancheDataset`、`DataAttribute`、`benchmark_from_datasets`、`Naive`、`EvaluationPlugin` 与 `loss_metrics`，执行连续阶段的奖励函数回归。

- 数据：诊断树 7 个非终止节点 × 2 动作，共 14 个唯一状态动作。每阶段同一转移集，只改变标签可见性。
- 输入：节点 one-hot 与动作 one-hot。
- 输出：3 个固定目标的奖励预测；模型输入不含阶段 ID。
- 标签：可见奖励值与观测 mask 拼接。缺失值用零占位，但 masked MSE 仅选择可见位置，因此占位不参与损失或梯度。
- 目标序列：A → B → A-return，与 SPEC-001 一致。Avalanche task label 恒为 0，避免按阶段提供特权任务身份给模型。
- 策略：Naive、Adam、CPU，小型 MLP；默认每 experience 5 epochs。阶段之间保留模型和优化器，无历史 replay。
- 评价：每次训练后只评价已遇阶段的固定标签视图，使用 masked MSE；不套用分类 accuracy 或基于 accuracy 的 forgetting 插件。
- 评价输入复用训练的有限转移集合，衡量拟合和保持，不声称泛化。评价流的未来标签不会进入提前评价或梯度。
- 输出标记 `avalanche_masked_reward_regression_no_rl`，包含 seed、依赖版本、目标顺序、日程、样本量、epochs、device 与每阶段 metrics。

这是固定数据持续回归诊断，不是在线 RL、目标拟合能力完整探针或 CORE3 复现。后续将 reward-regression loss 矩阵与在线控制效用矩阵分开。

## FTN 诊断增量

[SPEC-008](008-ftn-diagnostics.md) 扩展本规格的首个使用场景：Avalanche 另负责固定偏好任务流上的真实策略评价，以及独立合成教师下的三种隔离拟合训练分支。原奖励回归入口保留；在线环境交互与向量 Bellman 更新仍由项目实现。完整奖励只进入特权评价，不进入拟合教师或主训练。

## 后续研究分工

Avalanche 承担 experience stream、适用的持续学习策略/插件、日志和诊断组织。本项目承担环境交互、向量奖励、偏好采样、缺失目标、Bellman/Envelope 更新、奖励补全及 MORL 指标。PyPI 的 `rl` extra 只有 gym 依赖，不能据此断言包含完整可用的 CMORL 训练器。

使用 Replay/EWC 等策略之前，单独核验其对回归数据、mask 和奖励缺失的信息假设。不得将分类回放插件不加修改地用于在线 RL transition replay。

## 验收

1. `uv sync --locked` 成功，包及 CLI 可导入，无 PYTHONPATH。
2. 两份入口一致、≤120 行，四块结构齐全；所有相对文档链接有效。
3. 原有诊断测试通过。
4. 回归流保留 mask 和恒定 task label；不可见目标的预测梯度为零。
5. 实际执行 Avalanche Naive 的短训练与 eval，得到有限 loss；每阶段只出现已遇 experience 的 loss。
6. 默认小实验的完整命令可重跑，输出路径拒绝覆盖；不下载外部数据集或启动长期训练。

关联：[架构](../architecture/README.md)、[运行约定](../runbook/README.md)、[依赖来源](../vendor/README.md)。
