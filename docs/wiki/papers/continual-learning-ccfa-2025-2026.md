# CCF-A 持续学习文献地图

2026-12-27 定向调研，服务 [NeurIPS 2027 准备](../blue-print/neurips-2027-plan.md)。用户已选择尽量投 CCF-A，以 NeurIPS 2027 为主要目标。本页将论文发现与本项目推断分开。当前主要核对官方论文集的标题、摘要和会议归属；未完成每篇全文、附录、代码和实验配置的逐项核验。

## 检索范围与证据等级

检索 NeurIPS、ICML、ICLR 的 2025～2026 论文，关键词包括 continual learning、plasticity、continual reinforcement learning、knowledge transfer、preference controllability。补入少量 2022、2024 的直接前例。以下归类只是本轮样本的主题整理，不是全会论文计数，不能据此给出方向占比或判断哪个方向更易录用。我们能核实公开录用论文，不能获知全部未公开的投稿。

- **正式论文集**：NeurIPS 与 ICLR 的 `Abstract-Conference` 页，以及 ICML 的 PMLR 页面，可核对主会和年份。
- **预印本**：单独列出，仅凭 arXiv 不认为已获 CCF-A 会议录用。
- **未核实**：没有查到正式归属时保持未知，不能以搜索未返回判断当年没有该方向。

## 近期工作主要在解决什么

| 主题 | 大家研究的问题 | 本项目需要补的证据 |
| --- | --- | --- |
| 可塑性机制 | 网络为何在后期难学，表示塌缩、输出漂移和梯度传播如何相关 | 新目标曲线与优化器对照先成立，再看内部指标 |
| 稳定与适应的取舍 | 改善新任务学习会不会破坏旧知识，变化快慢会不会改变方法排名 | 同时报告旧技能保持、新目标学习与任务变化方式 |
| 历史知识选择与复用 | 存下了知识以后，如何选择、组合和迁移 | 区分一个冻结 actor 内改偏好与加载任务参数或策略档案 |
| 预训练模型与增量适配 | 利用冻结骨干、小模块和检索减少遗忘 | 关注选择失误的诊断启发，不能直接当成单网络 RL 结论 |
| 理论与资源协议 | 如何证明稳定／可塑的界限，如何在计算、存储和准确率之间比较 | 明确额外交互、参数和更新量，不把大内存或档案方法当同容量 |

下面每条均链接到可核查的来源。长标题保留英文，便于后续精确检索。

## 1. NeurIPS 2026：本轮最新的正式主会证据

2026 的论文集搜索未直接返回结果，随后通过[官方海报目录](https://neurips.cc/virtual/2026/events/poster)、[官方活动记录](https://neurips.cc/Downloads/2026)及 [OpenReview 主会组](https://openreview.net/group?id=NeurIPS.cc/2026/Conference)核查，确认下列六篇为 NeurIPS 2026 主会 Poster。并非 workshop 或仅提交中的论文。表中链接为官方展示页，不据此补写尚未核对的论文集页码。

| 正式主会论文 | 摘要支持的内容 | 本项目要区分的部分 |
| --- | --- | --- |
| [Permanent and Transient Representations for Continual Reinforcement Learning](https://neurips.cc/virtual/2026/poster/149172) | 参数化长期价值表示与非参数短期价值表示配合，兼顾泛化和在线适应 | 长短时记忆与适应已有直接 CRL 研究；不同于只改同一 actor 的偏好 |
| [From Anti-Forgetting to Fast Adaptation: Continual Reinforcement Learning with World Models](https://neurips.cc/virtual/2026/poster/150468) | HERD 根据奖励预测分歧和动力学误差调整规划，并按质量重加权历史轨迹 | 不只测防遗忘，还测适应速度；规划和历史数据选择可作机制参照 |
| [Predicting Plasticity in Deep Continual Learning: A Theoretical Perspective](https://neurips.cc/virtual/2026/poster/151631) | 用反例说明表征秩和 NTK 秩未必能预测目标任务的可训练性；optimization readiness 结合梯度强度与可靠性，并下界一步优化增益 | 与我们用探针预测后续学习直接相关；已有理论和回归／分类实证，不是闭环 RL 结果，也不能把一步保证直接推广为长程回报保证 |
| [Revisiting Continual Learning in Language Models: A Three-Interface Diagnosis of Stability and Plasticity](https://neurips.cc/virtual/2026/poster/150119) | 比较已训练输出头、冻结骨干后新训探针、无分类器诊断；区分读出不匹配和表征漂移 | 「能力仍在但原接口读不出」已有很近的正式前例。语言分类诊断不等同于偏好控制；训练新探针有监督更新，不算冻结 actor 的零更新调用 |
| [Continually Evolving Skill Knowledge in Vision Language Action Model](https://neurips.cc/virtual/2026/poster/155372) | 在持续模仿学习中，按知识关系选择专家并分层组织可跨任务复用的技能 | 与机器人技能组织直接相关，但专家路由、任务语义及模仿数据与在线 MORL 的奖励权重不同 |
| [Multi-Objective Reinforcement Learning Using Routed Ensembles and Trajectory Attribution](https://neurips.cc/virtual/2026/poster/154005) | 研究目标冲突与学习效率，用少量基础策略路由轨迹，并分析轨迹对其他学习的作用 | 是直接 MORL 强前例，涉及 MO-Gymnasium 与 Meta-World；它用策略集合，摘要未确立持续引入目标时的同网络保持结论 |

其中三接口诊断、可塑性预测与路由 MORL 必须优先全文对照。不能把它们仅当作宽泛背景，然后继续宣称接口失效、秩探针或策略选择本身是新问题。

## 2. NeurIPS 2025：机制与知识利用都已有直接前例

| 已确认正式主会论文 | 论文支持的主要内容 | 与我们的关系及限制 |
| --- | --- | --- |
| [The Dual Nature of Plasticity Loss in Deep Continual Learning: Dissection and Mitigation](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6489f2c6ac6420124fcef2a489615a97-Abstract-Conference.html) | 结合神经塌缩和有限时间 Lyapunov 分析，区分学不动与能拟合但泛化变差，并提出 Generalized Mixup | 应区分训练拟合、测试表现和真实控制成功；摘要不能证明两类机制都发生在 MO-Hopper |
| [Continual Knowledge Adaptation for Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33c069ac8440595724bcc373c9a52852-Abstract-Conference.html) | CKA-RL 保存任务知识向量，动态适配历史知识，并合并相似向量控制开销 | 「积累并利用历史知识」已有直接研究；它维护知识池，与固定一个 actor 内的偏好调用不同 |
| [Hybrid Re-matching for Continual Learning with Parameter-Efficient Tuning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a978bdfeb195e4a574c0def98806346a-Abstract-Conference.html) | 用重新匹配纠正增量学习中选错任务参数的问题，并保留跨任务关系 | 与「知识在但选错」的解释相近；这是冻结预训练模型＋任务参数的分类研究，不能直接推广到连续控制 |
| [Learning Multi-Source and Robust Representations for Continual Learning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fff5dac3713ad2d1cf7c9e3c95cc361f-Abstract-Conference.html) | 融合多个预训练骨干，选择并优化表示，调节更新以兼顾稳定和可塑 | 说明已有工作通过额外表示源与选择处理取舍；需把模型容量和存储成本算清 |
| [Temporal-Difference Variational Continual Learning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d147f24cac1b6cd88753ca830e462bdc-Abstract-Conference.html) | 用多个历史后验的约束减轻变分近似误差累积，与 TD 学习建立联系 | 这是贝叶斯持续学习研究；标题含 TD 不等于已研究 actor-critic 的控制迁移 |

## 3. ICML 2025～2026：从症状走向机制和更强对照

| 正式论文 | 已核对的发现或方法 | 对应的研究检查 |
| --- | --- | --- |
| [Mitigating Plasticity Loss in Continual Reinforcement Learning by Reducing Churn](https://proceedings.mlr.press/v267/tang25g.html)，2025 | C-CHAIN 针对批次更新引起的输出漂移；联系 NTK 秩下降与学习步长，在多个持续 RL 基准验证 | 在固定状态和偏好上测更新前后漂移；比较不依赖神经元回收的机制基线。已有[阅读卡](churn.md) |
| [Preference Controllable Reinforcement Learning with Advanced Multi-Objective Optimization](https://proceedings.mlr.press/v267/yang25ax.html)，2025 | PCRL 训练偏好条件策略，改善目标取舍的可控性，并给出理论分析 | 这是比一般持续学习更直接的 MORL 前例；新工作不能只说偏好控制重要 |
| [Balancing Plasticity and Stability with Fast and Slow Successor Features](https://proceedings.mlr.press/v306/chua26a.html)，2026 | 在 Miniworld 和 MuJoCo 中研究渐变非平稳性；多时间尺度后继特征巩固有效，部分稳定方法优于重置 | 直接反对「环境一变就应加大刷新」的默认想法；需区分突然换目标、渐变奖励和动力学变化 |
| [Spectral Collapse Drives Loss of Plasticity in Deep Continual Learning](https://proceedings.mlr.press/v306/prakash26b.html)，2026 | 分析新任务初始化时 Hessian 谱塌缩，联系 NTK 和曲率，以特征秩与 L2 正则改善可塑性 | 特征秩可能有解释力，但测一个秩相关性不能证明我们找到了原因 |
| [Preserving Plasticity in Continual Learning via Dynamical Isometry](https://proceedings.mlr.press/v306/rosseau26a.html)，2026 | 从层 Jacobian 奇异值和经验 NTK 解释塑性，提出促等距正则及 AdamO | 需要核对比简单 Adam 重置更强的优化／几何基线；「恢复休眠」不只靠重初始化 |
| [Mitigating Plasticity Loss through Architectural Design in Continual Learning](https://proceedings.mlr.press/v306/koeppe26a.html)，2026 | InterpLayers 混合固定参考通路与可学习通路，理论约束输出漂移并避免 NTK 秩塌缩 | 结构保护已有直接先例；若研究新结构，要验证与覆盖修正、正则和重置的区别 |

## 4. ICLR 2026：简单部件、重置方法与研究假设都在更新

| 已确认正式主会论文 | 已核对的主要内容 | 本项目的对照意义 |
| --- | --- | --- |
| [Activation Function Design Sustains Plasticity in Continual Learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c8df8de46c1a1b39b30b9f74be69c02-Abstract-Conference.html) | 研究非线性的负半轴与饱和特性，提出 Smooth-Leaky 等激活，在监督任务和非平稳 MuJoCo 中评价 | 改激活即可影响塑性，应排除当前 ReLU 实现造成的特例 |
| [FIRE: Frobenius-Isometry Reinitialization for Balancing the Stability–Plasticity Tradeoff](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8a47999fdfecfd0ab2730487d87b0b47-Abstract-Conference.html) | 以接近旧权重和等距约束选择重初始化点，在视觉、语言及 HumanoidBench／Atari 上评价 | 若提出新的刷新方法，需说明为什么优于这类兼顾知识保持的重置 |
| [Principled Fast and Meta Knowledge Learners for Continual Reinforcement Learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2230ffcd5da10015ce0c6ce588fc2936-Abstract-Conference.html) | 快学习器负责迁移，元学习器整合知识，并选择性利用旧知识作 warm-up | 历史知识的整合、选择和快速适应已经有端到端 CRL 方法 |
| [Forget Forgetting: Continual Learning in a World of Abundant Memory](https://proceedings.iclr.cc/paper_files/paper/2026/hash/17fc58b1ba92abbb72c5f457e140d851-Abstract-Conference.html) | 在存储充裕而重训昂贵的设置中，发现问题可转为可塑性，并以强 replay、重置和权重平均作比较 | 说明实验结论依赖资源协议；研究的是图像与指令增量学习，不能当作 MuJoCo 实测证据 |
| [PAC-Bayes bounds for cumulative loss in Continual Learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e454550179a3f31b91f42b8939824d11-Abstract-Conference.html) | 给出持续学习累计泛化损失的界，并在视觉和线性回归验证 | 理论路线强调假设、累计风险和非空界；本轮只核对摘要，未审阅证明 |

## 5. 直接连接 MORL、迁移与技能选择的前例

| 来源与状态 | 已有研究覆盖什么 | 本项目不能混同的部分 |
| --- | --- | --- |
| [Disentangling Transfer in Continual Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/2938ad0434a6506b125d8adaff084a4a-Abstract-Conference.html)，NeurIPS 2022 正式主会 | 在 Continual World 拆分 SAC 的 actor、critic、探索和数据对迁移的贡献，提出 ClonEx-SAC | 不能把新任务学习差异直接归因到 critic 表示 |
| [Optimistic Linear Support and Successor Features as a Basis for Optimal Policy Transfer](https://proceedings.mlr.press/v162/alegre22a.html)，ICML 2022 正式论文 | 在线性奖励及相应覆盖假设下，用后继特征和 GPI 组合旧策略完成新要求 | 固定一个偏好跑完整局不等于逐状态 GPI；不自动继承其最优保证 |
| [CORe3](https://www.ijcai.org/proceedings/2024/490)，IJCAI 2024 正式论文，按当前 CCF 分类为 B | 新奖励目标持续引入，奖励模型复习已遇目标 | 保留旧奖励标签不自动保住运动技能或偏好控制。它是直接任务前例，但不列作 CCF-A 论文 |
| [Controllability in preference-conditioned multi-objective reinforcement learning](https://arxiv.org/abs/2605.10585)，2026 预印本；本轮未确认主会录用 | 指出 HV、稀疏度和期望效用不足以评价偏好是否控制行为，补充可控性评价 | 「候选好不代表直接输入好」已有非常接近的论述。D、B、B−D 需作与既有指标的系统对照 |
| [On Preference Coverage Collapse from Hindsight Relabeling in Multi-Objective Reinforcement Learning](https://arxiv.org/abs/2609.26918)，2026 预印本；本轮未确认主会录用 | 在连续控制 MORL 中研究按已达成结果重标记偏好引起的覆盖塌缩，并提出混合修正 | 本项目随机偏好增强不是同一种重标记，不能直接套用结论；但必须排除偏好覆盖变化 |

## 6. 我们还能研究什么

已有工作分别研究了学不动、忘记旧任务、选择错误、控制偏好和复用历史知识，因此「网络有知识但没用好」不是足够精确的新颖性声明。本轮检索尚未确认与我们整套纵向对照完全相同的工作；也不能据此宣称无人研究。

更具体的待检验区别是：固定一个偏好条件 actor，长期引入新的多目标要求，在相同任务与初态上追踪以下三件事，并用不同干预验证解释。

1. **能力保留。** 早期完成的真实运动，在晚期网络某个预登记条件下仍可完成。
2. **调用变化。** 直接要求变差，但只改偏好条件即可恢复同一运动；确认不是只多拿存活分。
3. **新目标适应。** 相同未见奖励与训练预算下，晚期仍学得更慢。单独做优化器、覆盖和表示对照。

三件事可以分离，也可能同时发生。一个有意义的发现可以是：简单偏好校准恢复了当前表现，却没有恢复新目标学习速度；或者重置恢复了学习速度，却破坏旧技能。两者都仍是本项目假设，尚无实验结论。

## 下一轮深读顺序

优先全文核对 NeurIPS 2026 三接口诊断、可塑性预测、路由 MORL，再读 CKA-RL、PCRL、2026 可控性预印本、Fast and Slow SF，以及 C-CHAIN、FIRE、2026 谱塌缩工作。每篇提取是否有 task ID、是否使用策略／参数档案、网络容量、数据预算、旧知识保持、新目标学习和行为控制指标。先做逐项差异表，再选择可公平接入的基线。当前 Phase 1 的 K 未增长，不作为支持核心假设的证据。
