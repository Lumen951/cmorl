# CBP：选择性替换与长期学习能力

论文：Shibhansh Dohare 等，*Loss of plasticity in deep continual learning*，Nature 632，768–774，2024。DOI：10.1038/s41586-024-07711-7。

原文：[出版页面](https://www.nature.com/articles/s41586-024-07711-7)、[正式版 PDF](https://www.nature.com/articles/s41586-024-07711-7.pdf)、[开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/)。本地：`docs/vendor/papers/dohare2024-cbp/paper.pdf`。来源和预印本差异见 [来源清单](../../vendor/paper-sources.md)。

阅读状态：定向核查主要实验、方法与边界；未复现论文实验。优先阅读主图 1–4、Methods 中的 continual backpropagation 和 RL 分析，以及 Extended Data 的方法比较。

针对 Hopper 925k，先读[性能悬崖与旧技能保护](hopper-cliffs-and-stability-gap.md)。这次要分清两件事：一次刷新会不会破坏已经掌握的动作，以及它能否让网络更快学会新要求。两者的验证顺序见[保持诊断计划](../blue-print/hopper-925k-retention-plan.md)。

## 问题与证据

作者研究长期训练以后，网络学习当前或新任务的能力是否下降。Continual ImageNet 使用长序列二分类任务；类别增量 CIFAR-100 比较持续训练与在相同当前类别上重新训练的网络；Ant 实验还考察变化和固定摩擦条件下的长期训练。

这些实验在报告条件下展示了学习或控制表现的下降，以及 CBP 等干预的改善。各实验的控制程度不同：CIFAR-100 的重新训练比较有助于区分类别增加与训练历史，而在线 RL 的策略又会改变自身数据分布，不能将所有退化归为单一年龄机制。

Continual ImageNet 在每次任务切换时把输出头的输入权重清零。基线在该条件下依然退化。每个任务跑 250 epochs，每 epoch 12 批。关于 FTN 的头部对照及两项设置的区别，见 [预测增量拟合](../blue-print/ftn-residual-fitting.md#头部初始化影响了什么)。

## CBP 的做法

Continual Backpropagation 在常规反向传播之外，持续替换少量成熟、低效用的单元。效用结合激活与出边权重等信息；新单元入边重新初始化、出边置零，并重新累计年龄和效用。成熟期避免新单元刚加入就被再次选中。

本项目目前实现的是 CBP-style 简化版本，尚不能声称完整复现原文所有效用变体。回收时 Adam moments、参数级 step 与 target 的处理也需要作为独立实现约定核验，不能从论文算法描述中自行补全后称为原版。

## 2026-12-22：原文中的记忆、成熟期与 RL 数值

本轮回到本地正式 PDF 第 8、13、26 页核对。第 8 页 Methods「Specifics of continual backpropagation」明确说效用的 running-average decay 在所有实验为 **η=0.99**；成熟资格是 `age > m`。论文没有另外命名一个 CBP `memory_length` 参数，不能把 EMA 与 replay、Adam 统计混为一项。

第 13 页 Methods「Details and further analysis in reinforcement learning」原句列出 PPO＋CBP＋L2 的 **weight decay=1e-4、replacement rate=1e-4、maturity threshold=1e4**。同页说明 standard Adam 为 beta=(0.9,0.999)，tuned Adam 为 (0.99,0.99)，除 standard PPO 外的方法使用 tuned 参数。因此成熟期 10,000 是原文已给出的 RL 数值，不是需要从监督实验猜出的参数；第 26 页 Table 5 本身没有列它，不能据此说全文未提供。

上述 Methods 还说明 policy 和 value 是分开的 2×256 网络，但本轮所读段落没有明确逐网列出 CBP 的操作范围。不能据这些文字认定 critic-only 或 actor＋critic 已是论文的已核验实现范围，仍需固定作者代码核查。Table 5 的 Adam epsilon 经页面图像复核为 **1e-8**。

原文数值应作为 Hopper 的来源参照，而不是直接等同于 CORE3／TD3 的最优配置。PPO 与 TD3 的更新时钟不同，目标网络和局部 Adam 切片也需项目约定。SPEC-025 中 C2 的成熟期 10,000 必须保留为开发参照；C0 的 1,000 是项目工程起点，年龄校正也是项目声明的选择，不据参数相近声称完整 Nature 复现。

## 2026-12-28：官方 MuJoCo 代码补查

已在固定版本 `3138c5556859e0e2918d40f113b40699b6575cfa` 核对 PPO 与 GnT 调用路径，补全此前未确认的范围：每次 minibatch 优化后，CBP 同时处理策略均值网络与价值网络的隐层；不替换 log_std 和输出单元。成熟期 10000 计优化步，2048 环境步对应 160 次更新，首次具备资格约在第 63 个 rollout。

代码默认用普通 Adam，而 GnT 的 moments／step 清零分支仅对 AdamGnT 开启；因此不能把“重置 Adam 状态”写成这条官方 PPO 路径的默认行为。实际效果、Hopper／Ant 的预算、轻 L2 与 tuned Adam 的共同条件，以及源码与图注的差异见[逐项核查](rl-instability-and-cbp-mujoco.md)。本项目切片重置继续作为独立实现约定，不称完全复现。

## 与旧目标保持的关系

维持新任务学习能力不等于保证旧目标不遗忘。CIFAR-100 设置仍使用已引入的所有类别数据，而 ImageNet 主要评价当前任务；它们不直接覆盖 CORE3 中旧标签消失和当前状态访问受限的条件。

同样，出边置零会消除新随机特征的即时贡献，但删除旧单元原有贡献仍可能改变输出。论文结果不能推成任何替换率都安全，也不能证明有限实验以后可以无限期维持学习能力。

## 对本项目的用途

早期 [研究计划](../blue-print/目标切换与可塑性研究计划.md) 先查目标切换时的学习困难；当前 [Hopper 规格](../../specs/025-hopper-continual-learning-pilot.md) 改为直接检验后续学习与旧能力保持，不要求先观察到年龄退化。历史开始持续替换测维护／预防，共同快照后启用测后续干预；只有起点已确认退化时才称恢复，启用时点不能根据最终测试曲线挑选。

当前 pilot 的替换较频繁，因此应研究替换率与成熟期，并给各方法相同调参预算。随后用替换数量和时机接近的控制，检查历史偏好保护是否改善新目标、旧目标与折中的共同表现；Nature 的 RL 结果还需注意权重正则和 optimizer 设置的共同条件。

返回 [论文索引](README.md)。
