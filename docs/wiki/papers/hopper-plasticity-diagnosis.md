# Hopper 可塑性诊断的六篇论文

2026-12-24。配合[实测结果](../../changelog/2026-12-24-hopper-snapshot-diagnosis.md)与 [SPEC-026](../../specs/026-hopper-plasticity-diagnosis.md) 阅读。当前最难解释的是同一条机械腿换个偏好就摔倒，两个价值网络却都给出高分。要知道网络还能否学会新要求，需要把判断动作、修正预测和实际控制分开测量。

本页按实验决策组织文献。Lyle 和 Tang 两篇已有[本地原文记录](../../vendor/paper-sources.md)与独立阅读卡。其余四篇按所链摘要整理，未新增全文缓存，也未复现实验。文中的 Hopper 操作和预算由本项目提出。

## 先查价值估计和动作选择

**1. Fujimoto、van Hoof、Meger，ICML 2018**　[Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html)。核对 PMLR 摘要。

作者研究价值近似误差如何影响策略更新，并提出双 critic 和延迟策略更新等做法。两个 critic 看法接近时，仍可能犯同方向的错误。H2 在省力与低姿态各占一半时，两个网络给 low 的起点估值约为 914 和 904，按该策略实际得到的折扣回报约为 26。

对 Hopper，先把真实终止步的估值与即时奖励比较，再用同一初态和后续策略比较不同首动作。如果每个动作都被多估同一个常数，排序仍可完全正确。因此要单列动作排序，不能仅凭绝对误差推断策略收到了错误梯度。本项目按偏好选一个完整目标向量的做法见[训练器](../../../src/cmorl/hopper_trainer.py#L466-L522)，原论文没有验证这项多目标改动。

**2. Nauman 等，ICML 2024**　[Overestimation, Overfitting, and Plasticity in Actor-Critic: the Bitter Lesson of Reinforcement Learning](https://proceedings.mlr.press/v235/nauman24a.html)。核对 PMLR 摘要。

作者在两个仿真任务集的 14 项任务上比较了超过 60 种离策略智能体配置。不同任务对正则化方法的响应有差异，因此高估、过拟合和可塑性值得分别检查。

在本项目中，同策略的 Q 与折扣回报之差用来查高估。短拟合时，训练误差下降而留出误差上升提示泛化问题。只有在相同任务和预算下反复观察到学习变慢，才有理由进一步讨论可塑性损失。三项测量可能同时异常，论文无法替本次 Hopper 确定主因。

## 用固定数据检查网络能否改变

**3. Lyle 等，ICML 2023**　[Understanding Plasticity in Neural Networks](https://proceedings.mlr.press/v202/lyle23b.html)。结合[已有阅读卡](understanding-plasticity.md)和 PMLR 摘要。

作者让不同训练阶段的网络在给定预算内学习辅助函数，并研究优化几何。这样能直接观察预测是否容易改变，避免只看沉睡单元比例。我们给每个副本的原预测加同一个逐样本增量，确保起点误差相同。各副本最终要拟合的绝对值仍然不同，所以这项检查只测局部修正能力。

保留两个增量尺度和两档学习率有实际原因。H3 在原学习率下修正小增量时，留出误差中位数升至初始的 1.72 倍，修正大增量时却只剩 0.022 倍。只选一个尺度会得到片面的判断。200 次更新、教师种子和学习率都是开发设置，不能套用为通用阈值。

**4. [Predicting Plasticity in Deep Continual Learning: A Theoretical Perspective](https://arxiv.org/abs/2605.09044)，2026**　核对 arXiv v2 摘要。作者备注标为 NeurIPS 2026 接收稿，本文按预印本引用。

作者给出表示秩和神经切线核秩的反例，并结合梯度强度与可靠性刻画一步优化收益。摘要中的实验包括缓慢变化的回归任务和置换 MNIST。对动态 TD 目标、多目标偏好和长期机器人控制，仍缺本项目的验证。

如果需要比 200 次拟合更便宜的筛查，可以先记录一次更新前后的留出损失、实际参数位移及不同小批梯度的一致程度。先验证这些量能否预示完整短拟合的结果，再测试它们能否预示闭环学习。这个简化检查没有复现论文的理论指标。

## 同时量出旧能力代价和干预效应

**5. Tang 等，ICML 2025**　[Mitigating Plasticity Loss in Continual Reinforcement Learning by Reducing Churn](https://proceedings.mlr.press/v267/tang25g.html)。结合[已有阅读卡](churn.md)和 PMLR 摘要。

一次训练更新还会改变其他输入的输出，论文把这类波动称为 churn。我们可以固定一组旧状态和偏好，在同一次更新前后比较动作与 Q，再让策略在固定初态上实际运行。两种检查回答不同问题。动作小幅改变可能使机械腿失衡，Q 的大幅变化也可能没有改变动作顺序。

旧任务要按每个偏好分别看。H1、H2、H3 在 forward 权重 0.5 时都能跑满 500 步，权重 0.7 时却经历了 500、113.8、500 步的变化。只报中点会漏掉这次下降和恢复。只有已经获得的能力发生退化，才讨论遗忘。

**6. Nikishin 等，NeurIPS 2023**　[Deep Reinforcement Learning with Plasticity Injection](https://proceedings.neurips.cc/paper_files/paper/2023/hash/75101364dc3aa7772d27528ea504472b-Abstract.html)。核对正式论文页摘要。

作者在保留初始预测和可训练参数数量的条件下改变网络的可训练部分，并在 Atari 上检查可塑性瓶颈。这个思路有助于把干预当下的输出变化与后续学习收益分开。若以后接入此对照，还需报告额外冻结参数、计算和内存，不能从可训练参数量相同推出成本相同。

[CBP](cbp.md) 刷新单元时可能立即改变旧预测。因此同一父快照要测干预前、干预后尚未训练、再训练后三个时点，并与同剂量随机刷新和低学习率基线比较。Atari 结果没有给出 Hopper 上该刷新 actor 还是 critic 的答案。

## 与长期问题的关系

[CORE3](core3.md) 规定了目标切换时能用哪些奖励信息。[CBP 与 Nature 长程实验](cbp.md) 提供了成熟期、效用记忆和长期验证的依据。沿着这两条线，先检验网络能否可靠地调整旧预测，再测它学习跳跃时是否保住旧偏好。即使后续没有发现随训练时间单调下降的现象，仍可以比较哪些经验帮助了学习、这种帮助持续多久，以及旧目标付出了什么代价。
