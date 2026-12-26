# MuJoCo 基线与基础训练参数

2026-12-26 核对。给准备 [SPEC-027](../specs/027-mujoco-skill-reuse.md) 的实验人员使用。先根据问题选择参照。估计重新训练一次的波动时看多种子表，检查一份成熟策略能做到什么时看单权重表。在本地判断遗忘或可塑性时，只比较相同环境、目标和预算下的配对结果。

## 重新训练 1M 步大概能到哪里

[MEX 论文表 2、表 4 及附录](https://arxiv.org/pdf/2305.18258) 给出 Gymnasium MuJoCo v5 上 SAC 的 5 个训练种子均值与标准差。另列 [RoboDRL 社区实现](https://github.com/ItsTSV/RoboDRL) 的结果，后者使用 3 个种子，选最佳模型做 50 局评价。两组都用 1M 环境步，但实现和选模方式有差异，保留各自原表口径。空格用「—」表示本次未摘录。

| v5 任务 | 论文 SAC | 社区 SAC | 社区 TD3 | 社区 PPO |
| --- | ---: | ---: | ---: | ---: |
| Hopper | 2965.3 ± 962.0 | 1669 ± 366 | 2021 ± 691.1 | 2625 ± 65.1 |
| HalfCheetah | 11543.5 ± 1350.8 | 7250 ± 89 | 9802 ± 708.4 | 3105 ± 494.7 |
| Walker2d | 4700.1 ± 523.3 | 3660 ± 581.1 | 5030 ± 1711.6 | 3930 ± 1585.3 |
| Ant | 4813.2 ± 661.7 | — | — | — |
| Swimmer | — | 31 ± 9.9 | 37 ± 7.6 | 344 ± 3.3 |

以 Hopper 为例，即使把预算固定在 1M，论文中不同训练种子的标准差也达到 962.0。因此只跑一个开发种子时，应检查训练曲线、动作与失败局，不能用 2965.3 作硬性及格线。上表也不能反推出下文 Farama 脚本的预期均值。

## 单份权重的 256 局均分与训练预算

[翁家翌原文附录](https://trinkle23897.github.io/beating-neural-nets/#en-appendix-mujoco)在 EnvPool v5 上使用初态种子 60040000～60040255，确定性动作，保留失败局。[原始 CSV](https://trinkle23897.github.io/beating-neural-nets/results/mujoco11.csv) 提供逐行 Hugging Face 权重链接及版本。下表最后三列另据 [Farama 预算表](https://github.com/Farama-Foundation/minari-dataset-generation-scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/mujoco/config.py) 摘录，单位是环境步，k 为千，M 为百万。「—」代表该配置未列此档。预算表只说明相应档位的训练设置，单份权重的实际训练过程还要另查元数据。

| v5 任务 | 复评权重 | 神经网络均分 | Simple | Medium | Expert |
| --- | --- | ---: | ---: | ---: | ---: |
| Hopper | SAC expert | 4107.71 | 1M | 4M | 25M |
| HalfCheetah | TQC expert | 17633.86 | 1M | 6M | 25M |
| Walker2d | SAC expert | 6955.86 | 1.5M | 6M | 25M |
| Ant | SAC **medium** | 5828.89 | 1M | 10M | — |
| Humanoid | TQC expert | 10370.10 | 2M | 5M | 20M |
| HumanoidStandup | SAC expert | 391701.56 | 2M | 10M | 50M |
| InvertedDoublePendulum | SAC expert | 9355.98 | — | 50k | 1M |
| InvertedPendulum | SAC expert | 1000 | — | 10k | 1M |
| Pusher | SAC expert | −24.847 | — | 1M | 10M |
| Reacher | SAC expert | −3.297 | — | 200k | 10M |
| Swimmer | SAC expert | 316.08 | — | 300k | 100M |

[Hopper 的 Hugging Face 元数据](https://huggingface.co/datasets/farama-minari/mujoco/raw/main/hopper/expert-v0/data/metadata.json)与 [Minari 数据集说明](https://minari.farama.org/datasets/mujoco/hopper/expert-v0/)记载专家训练 25M 步。公开轨迹只保存了 1086 局、999164 步。训练预算、轨迹规模和复评局数分别回答三个问题，不能互换。也不要跨任务平均总回报。

## 训练参数从哪里来

下表以 Hopper 为例。Farama 列的「显式」来自 [train.py](https://github.com/Farama-Foundation/minari-dataset-generation-scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/mujoco/train.py) 或配置，「默认」按其[依赖声明](https://github.com/Farama-Foundation/minari-dataset-generation-scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/mujoco/requirements.txt)核对 [SB3 2.4.1 SAC](https://github.com/DLR-RM/stable-baselines3/blob/v2.4.1/stable_baselines3/sac/sac.py) 和[策略源码](https://github.com/DLR-RM/stable-baselines3/blob/v2.4.1/stable_baselines3/sac/policies.py)。[RL Zoo TD3](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/hyperparams/td3.yml) 的 Hopper-v4 继承 HalfCheetah-v4，移到 v5 时另记适配版本。表中「未列」的字段需在实现时保存解析值。

| 参数 | Farama SAC v5 | Zoo TD3 v4 | 本地 MO-Hopper D3 父历史 |
| --- | --- | --- | --- |
| 网络 | 显式 MlpPolicy，默认 256×256 ReLU，双 Q | MLP 400、300 | 256×256 ReLU，Xavier，偏好输入，双向量 Q |
| 环境与暖机 | 显式 5 并行、10k 总步 | 10k | 单环境，按全局步数暖机 10k |
| 学习率 | 默认 3e-4 | 1e-3 | actor、critic 均 3e-4，奖励模型 1e-4 |
| batch、replay 容量 | 默认 256、1M | 256、未列 | 256、1M 条，奖励模型 batch 256 |
| γ、τ | 显式 γ 0.99，默认 τ 0.005 | 未列 | 0.99、0.005 |
| 更新 | 默认 train_freq 1、gradient_steps 1 | 1、1 | 数据够时每步更新 critic，每 10 次更新 actor，随 actor 软更新 |
| 探索与平滑 | 显式关闭 gSDE，默认自动熵系数 | 正态探索标准差 0.1 | 探索 0.1 乘动作上限，目标噪声 0.2，截到 ±0.5 |
| 预算与评价 | 显式默认 1 个训练种子，每 1000 次向量调用确定性评价 50 局，保存最佳 | 1M，评价另定 | 6×500k，每 20k 在线评价 5 局，另做固定初态复评 |

Farama 的 5 个并行环境每次调用产生 5 条 transition，因此暖机后约每 5 条真实数据更新一次。D3 每次交互另存 3 份偏好增强样本，换阶段清 replay，重新攒够 batch 才更新。比较训练年龄时分别记录环境步、critic 更新、actor 更新、奖励更新和回放条数，不能把增强样本计为新交互。

Farama 脚本声明 Gymnasium 1.0.0、MuJoCo 3.1.5、SB3 2.4.1、Minari 0.5.2。数据集要求 MuJoCo 3.2.3，文章复评使用 3.11.0。本地[依赖声明](../../pyproject.toml)为 Gymnasium 1.4.0、MuJoCo 4.2.0。记录这些差异才能解释跨平台偏移。此处只引用公开资料，未引入权重、代码或依赖。接入前按[外部资产约定](../vendor/README.md)登记版本、来源、许可与用途，关闭外部日志上传。

## 本地训练与分叉的不同设置

- [父历史配置](../../configs/hopper-d3-age3m-history-s102.toml)与[训练器](../../src/cmorl/hopper_trainer.py)共同决定实际参数。CPU 单线程，梯度范数上限 100，奖励状态损失权重 1，首阶段后冻结奖励编码器。父历史使用已遇目标的 Dirichlet 偏好，无神经元刷新。双 critic 按偏好选择较低标量值对应的整组向量，actor 仅沿在线 Q1 更新。
- [SPEC-026 的 50k 分支示例](../../configs/hopper-phase1-h2-energy-jump-50k.toml)启用 `paired_seed=20261224`。40% 权重用于当期两目标各半，40% 用于已遇目标两两网格，20% 用于已遇目标 Dirichlet。网格首目标权重为 0、0.25、0.5、0.75、1。每 5k 保存快照。相同的配对随机流仍会产生不同的状态轨迹。
- [原生环境](../../src/cmorl/mo_hopper.py)每局 500 步，每步 10 ms，动作上限为 2、2、4。标准 Hopper-v5 每局 1000 步，每步 8 ms，动作上限均为 1。奖励与终止条件也不同。两者的成绩分表报告，跨环境迁移与触地复查见[运动报告](blue-print/hopper-v5-comparison-and-venues.md)。
