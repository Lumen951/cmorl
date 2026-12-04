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

在线入口默认创建新 run 目录，支持 `--config configs/diagnostic.toml` 和 `--run-dir`；默认保存解析配置、代码哈希、逐更新 CSV、训练事件、TensorBoard 标量与简短摘要。源码由 Git 记录，不向实验目录复制；checkpoint、权重直方图与逐偏好详情默认关闭，按需显式开启。查看命令：`uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006`。完整目录、FTN 数据接入和绘图命令见 [实验记录指南](experiment-tracking.md)。

旧 `--output` 仍额外写 JSON，但完整轨迹也会进入新 run 目录；不指定输出路径也会记录。直接 Python 调用 `run(config)` 保持内存返回，调用方需显式传记录器才落盘。checkpoint 可重建后续更新，当前无自动恢复 CLI。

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
