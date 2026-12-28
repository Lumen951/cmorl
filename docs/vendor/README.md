# 外部实现与来源

当前通过 uv 安装 Avalanche 及其研究依赖；FTN 官方数据显式下载到忽略的运行目录，仅作为数据解析，未复制到项目源码。选择性同步源码时保留来源、版本/commit、许可证、引入目的、修改范围与复现命令。

## SPEC-027 Phase 2A 标准控制基线

[独立 uv 项目](../../baselines/hopper-v5/pyproject.toml)只用于标准 Hopper-v5 的单任务开发校准。已通过 uv add 在独立环境安装并生成 [uv.lock](../../baselines/hopper-v5/uv.lock)；标准 MuJoCo 环境还补齐 `imageio`。按 Farama 的[依赖声明](https://github.com/Farama-Foundation/minari-dataset-generation-scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/mujoco/requirements.txt)引入 [Stable-Baselines3 2.4.1](https://pypi.org/project/stable-baselines3/2.4.1/)（MIT，SAC、TD3）、[Gymnasium 1.0.0](https://pypi.org/project/gymnasium/1.0.0/)（MIT，标准环境）与 [MuJoCo 3.1.5](https://pypi.org/project/mujoco/3.1.5/)（Apache-2.0，动力学）。沿用本项目的 Torch 2.5.1 与 NumPy 1.26.4。使用包内的标准 Hopper 模型，不下载外部权重。

参数来自 [Farama SAC](https://github.com/Farama-Foundation/minari-dataset-generation-scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/mujoco/train.py) 和 [RL Zoo TD3](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/hyperparams/td3.yml)，只查阅配置，不复制或执行外部脚本。TD3 由 v4 移植到 v5。复现依赖用 `uv sync --locked --project baselines/hopper-v5`，不改变根项目环境。标准单任务不接入持续学习调度，Phase 3 仍需验证 Avalanche。

## Avalanche 依赖记录

- 分发：`avalanche-lib==0.6.0`；导入：`avalanche`；许可证：MIT（PyPI classifier 与源码声明）。
- 来源：[PyPI](https://pypi.org/project/avalanche-lib/0.6.0/)、[官方 v0.6.0](https://github.com/ContinualAI/avalanche/tree/v0.6.0)。
- 用途：通用持续数据流、Naive 策略、loss 评价；回归标签与 mask 适配由本项目编写，没有修改上游代码。
- 环境：Python 3.11、Torch 2.5.1、torchvision 0.20.1、NumPy 1.26 系列；精确传递依赖在 `uv.lock`。上游未严格约束 Torch，因此本项目显式固定验证组合。
- 核验：Context7 返回当前分支文档，未索引 0.6.0；另行读取官方 v0.6.0 的 dataset_scenario、data、supervised_problem、base_sgd 及 setup.py 核对实际接口。
- `rl` extra 的 PyPI 元数据只增加 gym；没有据此启用在线 RL 训练器。首个适配范围见 [SPEC-003](../specs/003-uv-avalanche.md)。
- 安装/复现：`uv sync --locked`，然后按 [runbook](../runbook/README.md) 执行短回归 probe。

### 后续连续控制的 Avalanche 复用边界

2026-12-21 用户明确要求多目标持续训练由 Avalanche 参与组织。当前实际接入仍为上述回归／拟合／评价，不能把 MuJoCo 预览或独立在线 RL 日志写成完整 Avalanche 控制训练。

后续按[多摩擦持续学习蓝图](../wiki/blue-print/robot-friction-continual-morl.md)第 7 节开发自定义 strategy，让 experience 切换、train/eval 生命周期、插件与记录实际驱动连续控制；环境交互、transition replay、偏好向量 Bellman 更新、actor 延迟更新和 reward mask 由项目适配。不能直接套用监督 Naive 或分类 ReplayPlugin。

依据为[官方 0.6.0 training 文档](https://avalanche-api.continualai.org/en/v0.6.0/training.html)中的模板／插件扩展机制和本地已用接口。本轮 Context7 工具发现不可用，页面全文抓取受限，未验证新 API；实现前核对安装版本源码并做生命周期测试。模型保存须覆盖多个优化器、target、随机状态与任务／摩擦进度，不能假定保存 model 就可恢复整个 RL 实验。本轮没有新增依赖或引入上游机器人代码。

| 参考 | 已知入口 | 状态 |
| --- | --- | --- |
| Envelope MORL | https://github.com/RunzheYang/MORL | 链接见本地论文参考文献；本轮未访问、未下载、未核验兼容性或许可证 |
| CORE3 | [官方仓库](https://github.com/lilh76/CORe3)、[作者完整版含附录](https://lilh.site/data/file/core3.pdf) | 已核验四环境并接入正式 FTN 数据；仅本地忽略目录缓存，未执行上游；见 [核验记录](core3.md) |
| CBP / ReDo / InFeR 等研究论文 | [PDF 来源与版本](paper-sources.md)、[中文阅读卡](../wiki/papers/README.md) | 10 篇公开原文已本地缓存，全文不随 Git 分发；未引入上游代码，不代表源码复现 |

CORE3 已核对阶段 replay、目标序列与奖励模型默认冻结规则；正式接入仍需处理外部资产许可、旧依赖移植、论文/源码差异和 BWT 零分母规则。FTN 默认表格奖励模型；其他神经奖励模型在首阶段后默认冻结编码器，详见 [核验记录](core3.md)。

## 机器人持续学习参考入口

[机器人 benchmark 与本地预算](../wiki/blue-print/robotics-forward-transfer-benchmark.md)登记 Sutton 的 RISEx／Amii 官方演讲、Continual World（NeurIPS 2021）和 Disentangling Transfer／ClonEx-SAC（NeurIPS 2022），并链接此前 RMA、Walk These Ways、四足持续学习与摩擦建模记录。本轮仅查阅公开资料；全文抓取受限，不声称完成精读或代码复现。

[Continual World 上游](https://github.com/awarelab/continual_world)仅登记为后续外部 benchmark，不是已安装依赖。移植前另核对 commit、许可证、Meta-World／MuJoCo 版本、任务身份和 replay 信息条件；不得用现代同名任务默认为原协议精确复现。

## CBP MuJoCo 只读源码参考

2026-12-28 沿 Nature Code availability 查阅 [loss-of-plasticity](https://github.com/shibhansh/loss-of-plasticity/tree/3138c5556859e0e2918d40f113b40699b6575cfa)，固定版本 `3138c5556859e0e2918d40f113b40699b6575cfa`。只用于核查 PPO 配置、GnT 的 actor／value 范围、替换时钟和 Adam 状态路径，详见[论文与实现记录](../wiki/papers/rl-instability-and-cbp-mujoco.md)。未复制、执行或安装上游源码；本轮未核验许可证，若后续移植必须先补齐许可证和依赖记录。

## 记录与绘图依赖

通过 `uv add` 声明直接依赖并维护锁文件：TensorBoard 2.22.0（Apache 2.0）、tomli-w 1.2.0（MIT）和 matplotlib 3.11.2（Matplotlib 自有许可证，见上游 license）。TensorBoard 用于本地事件查看，tomli-w 写解析配置，matplotlib 导出 PNG/SVG/PDF；没有复制或修改上游代码。

来源：[TensorBoard](https://pypi.org/project/tensorboard/2.22.0/)、[tomli-w](https://pypi.org/project/tomli-w/1.2.0/)、[matplotlib](https://pypi.org/project/matplotlib/3.11.2/)。API 已核对 PyTorch/Avalanche 文档；MLflow 仅查阅本地数据库方案，未安装。所有运行记录保存在本地，未启用远程追踪。

引入代码前在本目录新增 provenance 记录。研究论文原文保存在本地忽略目录 `docs/vendor/papers/`，版本和 SHA-256 见 [来源清单](paper-sources.md)，阅读入口见 [论文索引](../wiki/papers/README.md)。研究方向见 [蓝图](../wiki/blue-print/CMORL研究路线.md)，模块计划见 [架构](../architecture/README.md)。
