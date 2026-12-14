# Continual Multi-Objective Reinforcement Learning

研究多目标奖励持续演化时的灾难性遗忘与可塑性丧失，区分旧目标保持、新目标学习能力和奖励模型误差。

项目使用 **uv + Python 3.11 + Avalanche**。第一阶段已确定：以 CORE3 为基础，在共享隐藏层中持续更新神经元，评价新目标学习速度、旧目标保持和多目标折中能力；先比较 ReDo/CBP，后续新方法按实验发现推进。

当前已有小树与正式 FTN-7 环境的短时在线验证，包含偏好条件向量 Q、动态头、阶段 replay、奖励补全和 ReDo/CBP。训练可用 TOML 配置，默认保存指标 CSV、回收事件和 TensorBoard 标量；源码使用 Git 记录，实验目录只保存数据与版本元信息；阶段 checkpoint、权重直方图与逐偏好详情按需开启。Grid/Ant/Hopper 与完整 CORE3 训练协议仍待接入，短时结果没有科研性能结论。

## 安装与运行

Python 由 `.python-version` 指定，依赖由 `pyproject.toml` 和 `uv.lock` 管理；在项目根目录运行：

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python scripts/check_docs.py
uv run --locked cmorl-smoke --seed 0 --output runs/smoke-uv.json
uv run --locked cmorl-avalanche-probe --seed 0 --epochs 5 --output runs/avalanche-probe.json
```

所有命令通过 uv 使用项目 `.venv`，无需 PYTHONPATH 或直接 pip 安装。增删依赖使用 `uv add` / `uv remove`，依赖升级后重新验证。当前固定 Avalanche 0.6.0、Torch 2.5.1、torchvision 0.20.1 和 NumPy 1.26 系列，具体版本以锁文件为准。

三个入口用途不同：

- `cmorl-smoke` 使用固定随机动作表，验证阶段与精确评价，没有训练。
- `cmorl-avalanche-probe` 在固定树转移上执行 A→B→A-return 的带 mask 奖励回归，用 Avalanche Naive 训练 MLP，并在每次训练后评价已遇标签视图。训练与评价复用有限转移集合，衡量拟合/保持，不声称泛化或在线控制能力。

- `cmorl-core3-probe` 在小树或 FTN-7 在线训练，比较 CORE3 风格基线与 Q 共享层的 ReDo/CBP；逐更新和阶段内记录训练/评价。

```sh
uv run --locked cmorl-core3-probe --config configs/diagnostic.toml --method none
uv run --locked cmorl-core3-probe --config configs/diagnostic.toml --method redo
uv run --locked cmorl-core3-probe --config configs/diagnostic.toml --method cbp
uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

默认自动创建 `runs/<run-id>/`，已有 run 目录拒绝使用。默认只保存解析参数、代码哈希、指标 CSV、事件 JSONL、TensorBoard 标量与简短摘要；`--save-checkpoints` 等开关显式开启额外数据保存，源码不复制到 run，旧 `--output` 仍可额外导出完整旧格式。浏览器访问 http://127.0.0.1:6006/ 查看训练轨迹。

FTN-7 数据获取、[TOML 配置](configs/ftn7-pilot.toml)、`cmorl-plot` 的 CSV/PNG/SVG/PDF 导出与旧 JSON 兼容说明见 [实验记录指南](docs/runbook/experiment-tracking.md)。训练默认 CPU，Apple GPU 可显式使用 `--device mps`；CPU/MPS 已实测，CUDA 路径待实机验证，详见 [设备规格](docs/specs/007-device-execution.md)。小模型使用 GPU 不保证更快，真实耗时见 [设备记录](docs/changelog/2026-12-04-gpu-device.md)。正式环境接入不等于完整论文训练复现；差异和验收见 [SPEC-004](docs/specs/004-core3-neuron-recycling.md) 与 [SPEC-006](docs/specs/006-experiment-tracking.md)。

## Avalanche 与 MORL 的分工

Avalanche 提供 experience stream、适用的持续学习策略/插件和评价组织；本项目适配环境交互、向量奖励、偏好、缺失标签、Envelope/Bellman 更新、奖励补全和 MORL 指标。除原奖励回归外，[FTN 诊断](docs/specs/008-ftn-diagnostics.md) 已实际调用 Naive.eval 与 Regret/Utility 插件评价固定偏好，并通过 Naive 训练独立教师下的三种隔离拟合分支；诊断不回写主训练。不会把分类 accuracy/forgetting 直接用作奖励回归或控制指标。详见 [接入规格](docs/specs/003-uv-avalanche.md)。

## 下一步开发次序

| 阶段 | 实现内容 | 通过条件 |
| --- | --- | --- |
| M0，已实现 | 奖励 mask、诊断树、精确参照、入口地图 | 测试、入口一致性与文档检查通过 |
| M0.5，已接入 | uv 锁定环境、Avalanche 固定数据回归 | 流/策略实际运行；缺失标签不参与梯度；仅评价已遇阶段 |
| M1，已完成诊断版 | 在线 replay、GRU 向量 Q、动态头、target、奖励补全、ReDo/CBP | 小树三方法实际运行；数据边界与神经元状态操作测试通过 |
| M2，FTN 已完成三方法校准及分层诊断 | 正式 FTN-7、表格奖励模型、TOML/轨迹/checkpoint/绘图 | 三方法各完成 seed 1、70k 校准及独立 10.5k 诊断；先做数据/优化控制，再补种子与完整协议、接 Grid |
| M3，拟合分叉已接入 | 目标切换时的可塑性测试；固定结构、任务与数据的年龄控制，随后检验 CBP/ReDo 及 LN/L2 | 先可重复地确认新目标学习能力下降，再比较替换的预防与恢复；探针结果与闭环表现分别报告 |
| M4 | Hopper，随后 Ant | 接入偏好条件 actor/critic；四环境分别验收 |
| M5 | 确认问题后研究兼顾历史偏好的替换规则，必要时再考虑实际增宽 | 固定替换数量与历史信息预算，检验新目标速度、旧目标保持和折中能力；不预设 CBP 有保持保证 |

正式推进以 [SPEC-004](docs/specs/004-core3-neuron-recycling.md) 为准；它调整早先的开发顺序。[FTN 数据盘点与实验安排](docs/runbook/ftn-experiment-plan.md) 给出已有数据、开发校准配置及正式实验前的缺口。已完成三方法各 70k 步的 FTN 单种子比较，最终全集 regret 出现改善，但当前目标学习与旧目标保持的结果因条件而异，见 [三方法结果](docs/changelog/2026-12-04-ftn-three-methods.md)；首次基线另见 [校准记录](docs/changelog/2026-12-04-ftn-calibration.md)，正式多种子实验尚未启动。任务与测量区别见 [FTN 说明](docs/wiki/ftn-task-and-measurement.md)。此外，独立短诊断已补齐动作路径、固定偏好积分、Q 误差和奖励覆盖，并实际调用 Avalanche 评价及拟合；原 70k 的补全缺口也已离线重建，见 [分层诊断结果](docs/changelog/2026-12-04-diagnostics-integration.md)。

近期研究顺序进一步明确为：先确认目标切换时是否出现可塑性丧失，再验证 CBP/ReDo 能否维持或恢复学习能力，最后研究历史偏好保护，详见 [下一阶段研究计划](docs/wiki/blue-print/目标切换与可塑性研究计划.md)。固定结构年龄探针已完成单种子开发运行；regret 曲线不稳定，而 Q 误差下降，因此尚不足以确认训练年龄效应。协议和限制见 [SPEC-010](docs/specs/010-fixed-structure-age-probe.md) 与 [结果记录](docs/changelog/2026-12-05-age-probe.md)。

## 阅读入口

[AGENTS](AGENTS.md) 与 [CLAUDE](CLAUDE.md) 内容完全一致，采用天猫文章要求的仓库地图、快速命令、关键约定速查表和当前状态表；检查脚本验证一致性与 ≤120 行。

- [相关论文与中文阅读卡](docs/wiki/papers/README.md)（含 8 篇原文的离线路径与来源）
- [研究路线与文献边界](docs/wiki/blue-print/CMORL研究路线.md)
- [SPEC-001：诊断基础](docs/specs/001-diagnostic-foundation.md)
- [SPEC-002：实验协议](docs/specs/002-experiment-protocol.md)
- [SPEC-003：uv 与 Avalanche](docs/specs/003-uv-avalanche.md)
- [SPEC-004：CORE3 共享层神经元再生](docs/specs/004-core3-neuron-recycling.md)
- [SPEC-005：GitHub 提交与后续研发计划](docs/specs/005-open-source-workflow.md)（发布部分待实施）
- [SPEC-006：实验记录与本地查看](docs/specs/006-experiment-tracking.md)
- [架构](docs/architecture/README.md)、[研发约定](docs/runbook/README.md)、[外部依赖来源](docs/vendor/README.md)、[变更记录](docs/changelog/README.md)

保留 docs 六模块与 Identity / Boundary / Validation 思路。当前使用本地 Git 和本地检查；尚无自动化 collar skills、hooks 或 CI。
