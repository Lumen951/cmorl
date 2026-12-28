# RL 控制失稳、可塑性与 CBP 的 MuJoCo 实现

2026-12-28。本文供后续实验设计与代码复核使用。实际 Hopper 结果见[图表与快照重放](../../changelog/2026-12-28-hopper-phase2b-visual-diagnosis.md)，方法提案见[失稳之后如何继续](../blue-print/hopper-stability-and-continual-learning.md)。查阅论文和源码不等于复现；本轮没有执行上游代码，也没有新增在线训练。

## 1. 哪些论文对应当前的哪种解释

| 原始来源 | 本次核查范围 | 支持的判断与迁移边界 |
| --- | --- | --- |
| Fujimoto、van Hoof、Meger，ICML 2018，[Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html) | 官方摘要；TD3 的方法对照结合本地实现复核 | 函数近似误差会影响价值和策略；双 critic 取小值与延迟更新用于缓解。不能从使用 TD3 就推出不会共同高估，也不能从绝对 Q 偏差推出局部动作梯度一定错误 |
| Nikishin 等，ICML 2022，[The Primacy Bias in Deep Reinforcement Learning](https://proceedings.mlr.press/v162/nikishin22a.html) | 官方摘要；本次未逐项复核各算法的 reset 配置 | 早期经验可能使网络难以利用后来证据；周期重置部分参数在 Atari 100k 和 DMC 改善表现。它提供“参数历史与经验内容应分开”的假设，不能给本项目现成的安全重置周期 |
| Sokar 等，ICML 2023，[The Dormant Neuron Phenomenon](https://proceedings.mlr.press/v202/sokar23a.html) | 本轮官方摘要；既有[阅读卡](redo.md)已定向核查原文 | ReDo 重采低激活单元入边、清零出边；休眠分数依赖数据分布。当前偏好下低激活的单元可能服务旧偏好，必须同步测旧技能 |
| Lyle 等，ICML 2023，[Understanding Plasticity](https://proceedings.mlr.press/v202/lyle23b.html) | 官方摘要和既有[拟合探针阅读卡](understanding-plasticity.md) | 用学习新预测的能力判断塑性，并研究损失几何；塑性下降可以没有饱和单元。一次回报下降、休眠率或权重范数均不足以定论 |
| Dohare 等，Nature 2024，[Loss of plasticity in deep continual learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/) | 正式全文、Methods、Extended Data、作者固定版本源码，详见下文 | 长程 PPO 中失去好策略和无法再学会需要区分。有效条件包含优化器与正则；不是共享多目标离策略训练的直接验证 |
| [BRO，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/cd3b5d2ed967e906af24b33d6a356cac-Abstract-Conference.html) | 官方摘要 | 强正则支持扩大 critic，再结合乐观探索，在 40 项连续控制任务报告收益。这里不把整套收益归给某个归一化层，也不当作长期多目标保持证据 |
| [SimBa，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/741aab8b41a2987867acc9939ad50383-Abstract-Conference.html) | 官方摘要 | 观测归一化、残差通路、层归一化组成架构，在多种 RL 算法和连续控制域提高采样效率。可作为结构基线；摘要不能证明它解决本项目的年龄效应 |
| [Scaling Off-Policy RL with Batch and Weight Normalization，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5949a8750a110ce1f0631b1776c500a2-Abstract-Conference.html) | 官方摘要，以正式标题为准 | 在 CrossQ 上提高 UTD 时，用权重归一化稳定训练，覆盖 DMC／MyoSuite 25 项任务。当前 TD3 的 UTD 与网络不同，不能直接套用 CrossQ 更新或声称无需任何 reset |
| [Activation Function Design Sustains Plasticity in Continual Learning，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c8df8de46c1a1b39b30b9f74be69c02-Abstract-Conference.html) | 正式录用页与[作者版 §4、附录 F](https://arxiv.org/html/2509.22562v2) | Smooth-Leaky 等激活在一个 PPO 中循环 MuJoCo 任务；正文描述 4 环境×3轮×每项 1M、5 seeds，但环境版本与表格标注存在差异，随机版本在 Humanoid 也有失稳。属于可检验结构改动，不能概括为已解决持续多目标学习 |

后面几篇不是“Dohare 团队在同一协议上逐项升级”的系列。它们说明正则、有效步长、结构和激活均可能改变长期训练，不能只将候选方法限定为神经元回收。本表没有新增 PDF 缓存；既有 PDF 的来源仍见[清单](../../vendor/paper-sources.md)，新条目的核查深度按表中记录。

## 2. Nature 的机器人到底在学什么

正式版为 Nature 632，768–774，2024，DOI [10.1038/s41586-024-07711-7](https://www.nature.com/articles/s41586-024-07711-7)。定位方法：在[开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/)搜索“Details and further analysis in reinforcement learning”，并结合 Fig. 3、Fig. 4、Extended Data Fig. 5 和 Table 5。

| 位置 | 任务与规模 | 原文支持的效果 |
| --- | --- | --- |
| Fig. 3 | SlipperyAnt-v3，20M 环境步，100 runs；每满 2M 后的第一个回合边界换足地摩擦，log10 均匀取 [0.02, 2]；回合上限 1000 | 标准 PPO 换摩擦后逐渐退化；调 Adam 缓解但随后仍下降。强 L2 和 CBP＋轻 L2 均大致保持了适应能力，不能写成只有 CBP 成功 |
| Fig. 4 | 固定摩擦 Ant-v3，展示 50M，30 runs | 标准 PPO 约 3M 见顶后失去好策略，论文称到 20M 后每局均失败；强 L2 缓解但进入次优区域，CBP＋轻 L2 在展示范围内继续改善 |
| Extended Data Fig. 5a | 平稳 Hopper-v3、Walker2d-v3；图注 30 runs | Hopper 上 L2 仍退化，Methods 也提 Walker 的退化，CBP＋轻 L2 未出现同样的长期退化。没有给 Hopper 换摩擦 |
| Extended Data Fig. 5b | 固定 Ant-v3 上补充比较 ReDo，30 runs | 扫阈值 {0.01, 0.03, 0.1} 和周期 {10, 100, 1000, 10000, 100000} 次更新；最佳为 0.1／100。ReDo 好于标准 PPO，但后期仍退化，且不及 L2 组；不能推广为在 Hopper 或 SAC 上已胜过 ReDo |

Ant 始终使用同一个标量目标：前进、存活加分，以及动作和接触力惩罚。SlipperyAnt 改变的是动力学，不是不断增加奖励维度，也不是慢行／快行请求。作者没有在这组实验中证明旧摩擦技能能同时被主动调用或旧目标的 Pareto 取舍得到保持。Fig. 3 每 100k 先按 run 汇总已结束局回报，再跨 run 给均值与 95% bootstrap CI；不能与本项目 32 个初态当成同一种重复单位。

本文没有从上游原始日志核算精确末回报，因此不填提升百分比。固定 Ant 上“失去好策略”与“后来学不回来”的区分，同样适用于当前 Hopper：前者已能用快照看到，后者仍需受控学习测试。

## 3. PPO 与 CBP 的实际配置和时钟

作者仓库来自论文 Code availability：[loss-of-plasticity](https://github.com/shibhansh/loss-of-plasticity)。本轮只读核查固定版本 `3138c5556859e0e2918d40f113b40699b6575cfa`；未引入本地依赖或复制源码。以后若移植，仍需独立核验许可证、依赖与环境版本。

| 项目 | 正式版／所查源码中的设置 |
| --- | --- |
| 策略与价值 | 独立的 256×256 ReLU 网络；高斯策略均值和独立可学 log_std，标量 V(s)；两网共用一个 Adam |
| 数据和优化 | 收集 2048 环境步，然后 10 epochs×16 minibatches，每批 128，共 160 次优化；更新后清空这轮数据，没有当前项目的长期 off-policy replay |
| PPO | γ=.99，GAE λ=.95，clip=.2，优势标准化；不做观测／奖励归一化 |
| Adam | lr=1e-4，epsilon=1e-8；标准 PPO beta=(.9,.999)，其余组 beta=(.99,.99) |
| L2 | L2 单独组 weight decay=1e-3；CBP、ReDo 配轻 L2=1e-4。论文说明不加正则的 CBP 对参数敏感，组合仍对替换率敏感 |
| CBP 范围 | 每次 minibatch 优化后，分别操作策略均值网络和价值网络的两层隐单元；不重抽 log_std，也不替换输出单元 |
| CBP 数值 | replacement rate=1e-4，maturity=10000 **次优化**，EMA decay=.99，按 1−.99^age 校正；资格为 age>10000 |

定位：[Hopper 配置](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/rl/cfg/hopper/cbp.yml)、[PPO 更新](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/algos/rl/ppo.py#L108-L164)、[训练入口](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/rl/run_ppo.py#L107-L168)。成熟期换算后，首次具备资格约在第 63 个 rollout，即已收集 129,024 个环境步；不能把 10000 原样解释为 Hopper TD3 的环境步。EMA 的 0.99 约对应 100 次观测的平滑尺度，也不是 replay 长度或成熟期。

所查 YAML 中 `sant/cbp.yml` 的上限为 20M，`ant/`、`hopper/`、`walker/` 的上限均为 100M。[绘图脚本](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/rl/plots/fig4a.py#L87-L102)将 Hopper 画至 100M、Walker 和 Ant 画至 50M，但默认 runs=20，与论文图注／README 的 30 有差异。配置上限、图示范围和论文重复次数必须分开记录，不能声称原样启动当前仓库即可逐像素复图。

## 4. 一次替换在代码中做了什么

[GnT 选择实现](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/algos/gnt.py#L79-L179)用批内 mean(|激活|)×mean(|出边权重|)计算贡献效用，再平滑和年龄校正，选成熟单元中效用最低者。论文式 (1) 对出边用绝对值之和；固定层内只差一个常数，不改变排序。

替换数按“成熟数×替换率”计算。论文伪码累积小数，所查源码默认 `accumulate=False`：预算不足 1 时按概率替换。例如 256 个单元都成熟时，每次更新约有 2.56% 概率替换一个单元，不能说每个环境步固定换几个。

[参数修改](https://github.com/shibhansh/loss-of-plasticity/blob/3138c5556859e0e2918d40f113b40699b6575cfa/lop/algos/gnt.py#L181-L237)重采入边（默认 LeCun uniform），清零本单元偏置和出边，并重置年龄与效用。新出边为零可以隔离新随机特征的即时贡献，但删掉旧单元仍会改变原函数。代码包含后层偏置补偿，不过该路径此前已清零被选单元的 mean_feature_act，因此所查执行顺序下补偿为零。

**Adam 状态要按实际调用路径判断。** 所查 `run_ppo.py` 使用普通 `torch.optim.Adam`，而 `gnt.py` 只有在 optimizer 为 `AdamGnT` 时才进入清零 moments 和 step 的分支。因此这条官方 PPO 默认路径没有执行 Adam 状态重置。不能因为仓库存在 AdamGnT 类，就把它描述成默认行为；本项目的 Adam 切片清零也应继续标为项目实现约定。

## 5. 怎样把这些信息用于持续多目标学习

先比较能够正常学习且可重复的共享基线，再检查同一后续任务在不同历史后的学习曲线。接着分别测试算法稳定化、旧经验覆盖与表示更新能力。这样才能判断方法帮助的是控制、保持、探索还是可训练性。

原论文给本项目最直接的提醒是：需要同时检查 actor 和 critic，区分环境步与优化步，并给 CBP／ReDo 的正则、优化器和替换剂量匹配对照。它没有替我们处理偏好混合 replay、向量 Q、target 同步、旧奖励缺失或目标间梯度干扰。当前阶段更不能用“大幅替换后又会跑了”直接宣称塑性恢复；旧目标和折中也要保持，且恢复与从头预防应分成两批。

返回[论文索引](README.md)。
