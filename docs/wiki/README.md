# 研究知识库

以中文记录文献分析、候选机制、反证条件与未定案设计；构想成熟后才转成开发规格。

- [Hopper：从激活恢复到 AGN 生长](blue-print/hopper-activation-to-agn.md) 第一阶段 I1／I2 已完成：[激活功能地图与 C 调用替换结果](../changelog/2026-12-29-hopper-activation-recovery.md)，以及[第二层 8 单元优势的离线补充分析](../changelog/2026-12-30-hopper-activation-prefix-analysis.md)。主比较第二层 32 单元正向只救回 11／32，未过 C 门槛；探索性 8 单元正向通过。第二阶段[固定宽度 AA 与 AB 已完成](../changelog/2026-12-30-hopper-switch-results.md)，AB 学会快跑后未恢复慢跑请求。第三阶段[增长和九档偏好对照已完成](../changelog/2026-12-30-hopper-growth-results.md)，本轮 AGN 未改善长期保持，详见[逐次回退](../changelog/2026-12-30-hopper-growth.md)与[生长机制的离线反事实](../changelog/2026-12-30-hopper-mechanism.md)。先读 [Goodfire 神经元研究](papers/goodfire-neurons.md)，依次检查冻结策略的激活恢复、固定宽度 A→B 和同父模型的生长对照。

- [Hopper：哪些神经元可以复用，何时需要增长](blue-print/hopper-preference-capacity.md) 将原始 CMORL 的旧偏好保护假设落实为可验证的干预。先检验哪些单元会影响旧动作，再决定回收或增长。另见 [EWC 的适用边界与对照](papers/ewc.md)。

- [参数更新方向与旧技能损伤实验](blue-print/hopper-update-direction-and-agem.md) 优先定位真实更新，比较方向、步长和旧样本复习；[1M 真实更新诊断](../changelog/2026-12-29-hopper-update-audit-results.md)已完成：局部单步方向敏感性存在，但无单一请求份额独立致损证据，原版 A-GEM 平均约束几乎不触发。另列 AGN 与 CBP 并行的生长方向。先读[等距配对结果](../changelog/2026-12-29-hopper-direction-pairs.md)、[入口记录](../changelog/2026-12-29-hopper-update-audit-entry.md)和 [A-GEM 阅读卡](papers/agem.md)。

- [冻结扩容作为保持对照](blue-print/hopper-925k-retention-plan.md#冻结扩容作为保持对照) 已完成[旧动作检查与稳定性复算](../changelog/2026-12-29-hopper-frozen-expansion.md)。后续分开检验旧行为保持、知识迁移和可塑性。

- [Hopper 925k 偏好调用与旧技能损伤实验草案](blue-print/hopper-925k-retrieval-and-damage.md) R1b 已执行：C 可换输入恢复，B 未恢复，见[结果](../changelog/2026-12-28-hopper-925k-r1b.md)。参数干预、控制时段与新任务分叉仍待确认。
- [Hopper 925k：旧技能保持计划](blue-print/hopper-925k-retention-plan.md) 已完成 [R1a 方向和逐层诊断](../changelog/2026-12-28-hopper-925k-r1a.md)，后续实验待决定。阅读[性能悬崖、暂时性遗忘与 EWC／CBP 对照](papers/hopper-cliffs-and-stability-gap.md)，核对[已有扰动结果](../changelog/2026-12-28-hopper-925k-probe.md)。
- [Hopper 失稳之后如何继续研究持续学习](blue-print/hopper-stability-and-continual-learning.md) 根据 Phase 2B 完整曲线和动画，区分控制退步、保持失败与可塑性；三分支训练提案保留为备选。
- [RL 失稳与 CBP 的 MuJoCo 实现](papers/rl-instability-and-cbp-mujoco.md) 核查 Nature 的 PPO、替换范围、成熟期时钟及优化器路径，并列出归一化和激活基线。
- [NeurIPS 2027 研究准备](blue-print/neurips-2027-plan.md) 记录优先 CCF-A、以 NeurIPS 为目标的用户决策，并列出内部节点和证据要求。
- [CCF-A 持续学习文献地图](papers/continual-learning-ccfa-2025-2026.md) 核对 NeurIPS、ICML、ICLR 的近期正式论文，区分塑性机制、知识复用与偏好控制。
- [Hopper 多目标基线与可塑性验证](blue-print/hopper-cmorl-baseline-and-plasticity.md) 按用户明确的主线安排共享策略、目标切换、学习能力与 CBP／ReDo；SAC 图件只作失稳诊断，新增控制尚待正式 patch。
- [MuJoCo 基线与基础训练参数](mujoco-baselines.md) 汇总 11 项任务的单权重均分、各档预算、1M 多种子结果及 SAC、TD3、本地 D3 设置。
- [持续学习中的技能调用](blue-print/mujoco-skill-reuse-plan.md) 讨论同一网络能否保留更多技能却更难按要求调用。实验按 [SPEC-027](../specs/027-mujoco-skill-reuse.md) 分阶段推进，执行见[交接手册](../runbook/hopper-skill-reuse.md)。
- [Hopper 的运动能力、偏好复用与投稿选择](blue-print/hopper-v5-comparison-and-venues.md) 核对外部均分，实测跨环境迁移和触地行为，并列出后续实验与投稿窗口。

- [排除偏好选择后的 Hopper 可塑性复现准备](blue-print/hopper-plasticity-reproduction-plan.md) 先把 critic 排序、偏好覆盖和旧偏好保持问题分开，再建立年轻参照、任务顺序配对和多种子年龄比较；阶段 0A／0B、阶段 1 校准与阶段 2 H2／H3 50k 配对比较已执行，两条分支末点都过门槛，未观察到 H3 学习更慢；随后完成从 1.5M 到 3.0M 的同相位续训与 50k 分支，3.0M 分支过门槛但增量与末点更低，记为候选年龄相关学习变慢，见[阶段 0／1 记录](../changelog/2026-12-24-hopper-phase0-phase1.md)、[阶段 2 记录](../changelog/2026-12-24-hopper-phase2-age-comparison.md)与[3M 结果记录](../changelog/2026-12-24-hopper-age3m-results.md)；随后完成 seed 102 同相位 3M 复现，3.0M 的增量 AUC 与末点仍更低但首次达标时间未复现，见[seed 102 结果记录](../changelog/2026-12-26-hopper-s102-results.md)。
- [首动作排序与行为复用复核](../changelog/2026-12-24-hopper-action-ranking.md) 用 192 局纯评价发现 H3 的两个 critic 在新偏好下给出反向排序，而旧偏好策略在同一初态上所求得两项目标都更高；只借一步无效，整局沿用能跑满 500 步。机制解释见[偏好复用论文笔记](papers/preference-reuse-morl.md)。
- [SPEC-026 后续学习验证](../specs/026-hopper-plasticity-diagnosis.md) 从[两条 energy/low 曲线](../changelog/2026-12-24-hopper-diagnosis-plan.md)出发，先查动作排序，再比较 H2 和 H3 学跳跃的速度与旧目标代价；首轮[从零对照与 25k 分支结果](../changelog/2026-12-24-hopper-branch-results.md)已完成；[阶段 0／1](../changelog/2026-12-24-hopper-phase0-phase1.md)补齐配对随机流、独立评价种子和 50k 冻结门槛，[阶段 2](../changelog/2026-12-24-hopper-phase2-age-comparison.md)完成 H2／H3 配对比较。实验依据见[六篇论文](papers/hopper-plasticity-diagnosis.md)。
- [用 Hopper 快照判断可塑性](blue-print/hopper-snapshot-diagnosis.md) 讨论同策略 Q 核对、配对短拟合、学习率敏感性以及何时需要闭环验证，见[单种子结果](../changelog/2026-12-24-hopper-snapshot-diagnosis.md)。
- [SPEC-025：Hopper 开发与试验关卡](../specs/025-hopper-continual-learning-pilot.md) 覆盖环境和训练验收、CBP 干预范围、效用记忆和成熟期校准。seed 101 无刷新 1.5M 父历史已完成，完整方法对照仍待验证。
- [Sutton：机器人幼儿园演讲阅读卡](papers/sutton-robot-kindergarten.md)：官方演讲摘要的释义、长期经验学习的机器人问题与本项目边界，尚非完整论文综述。
- [OpenAI Voyager 与 GPT 的持续学习证据核对](papers/openai-voyager-continual-learning.md)：2026-12-22 型号与开放范围快照、机器人反馈示例，以及持久执行、记忆、搜索和参数可塑性的区别。
- [机器人后续学习的基准选择与本地预算](blue-print/robotics-forward-transfer-benchmark.md)：Sutton 机器人幼儿园的研究定位；CORE3 MO-Hopper 主实验、Continual World 外部检验、Ant 长期验证，以及 M5 组件测速和有条件耗时估计。
- [CMORL 后续学习收益：不以强退化为前提](blue-print/cmorL-subsequent-learning.md)：近期直接／相关研究的区分；Hopper 共同快照适应候选、Ant 摩擦验证，以及起点迁移、学习效率和旧能力的分开测量。
- [多摩擦适应、持续多目标学习与 Sim-to-Real](blue-print/robot-friction-continual-morl.md)：对照 RMA、行为调节、四足持续学习及摩擦建模研究；区分鲁棒预训练、历史推断和权重更新，规划 Avalanche 训练调度与分阶段实验。
- [用直观例子理解 CORE3 的四个环境](core3-tasks-explained.md)：面向非专业读者，解释 Ant、Hopper、Grid、FTN 的动作、目标和切换；附可直接转述的一分钟版本，并区分遗忘与可塑性下降。
- [CORE3 四环境中的长期可塑性](blue-print/core3-long-horizon-plasticity.md)：当前研究优先级见第 11 节；MO-Ant 五目标、20M 环境步、固定／变化摩擦配对和 CORE3＋CBP 比较，先验收再冻结。尚未启动。
- [CORE3 四环境对照](blue-print/core3-four-benchmark-comparison.md)：原论文 Figure 2／3 与 FTN 逐任务曲线的区别、环境验收和公平比较；原 Grid→Hopper→Ant 次序保留为历史计划，当前 Ant 不以 Grid 为前置。
- [脑怎样兼顾稳定性与可塑性](blue-print/brain-inspired-plasticity-and-goals.md)：神经发生、突触周转、稳态可塑性与神经调质的文献线索；目标抽象与灵活切换目标的构想、实现方向和待检验零假设。
- [相关论文与中文阅读卡](papers/README.md)：10 篇原文的阅读顺序、离线 PDF 路径、版本来源，以及可塑性与目标切换的研究边界。
- [Akers 2014：海马神经发生调控遗忘](papers/neuroscience/akers2014-hippocampal-neurogenesis.md)：成体神经发生促遗忘、婴儿期抑制神经发生减轻遗忘的动物实验，以及 NICE／NISPA／PNAS 2022 等相邻计算工作。
- [海马神经发生对 Hopper 可塑性实验的启发](blue-print/neurogenesis-inspiration-hopping.md)：把「替换恢复学习能力与旧目标保持可能此消彼长」转成 Hopper 的全目标评价、回收时机、剂量、目标新旧程度与冲突检查。
- [预测增量、输出头与 Adam 状态](blue-print/ftn-residual-fitting.md)：解释头部与 Adam 对照；新增早晚网络收益持续时间不同的四个假设、候选二阶矩调整及文献边界。
- [回收机制拆分与环境选择](blue-print/recycling-mechanisms-and-environments.md)：逐索引审计、CBP／ReDo／优化器论文核对，以及 Resource Gathering、Minecart 与 Avalanche 的接口边界。
- [多任务历史与 FTN 持续序列修订](../specs/022-multitask-ftn-age-patch.md)：2026-12-20 确认的当前开发计划；已完成实现、开发种子校准与三训练种子探索批次，四旧目标循环后控制年龄与未见目标，再做自然日程。
- [延长年龄轴的诊断规格（草案）](../specs/023-age-axis-extension-diagnosis.md)：固定任务流的长年龄轴；已有 seed 101 的 120 循环适应结果，但单种子且纯 regret 末值触底，不能代表自然非平稳流。
- [CMORL 非平稳奖励序列与可塑性压力实验（草案）](../specs/024-cmorl-nonstationary-plasticity-stress.md)：分开测试静止重复、奖励版本变化、目标扩张与自然 FTN 日程；测新目标学习、旧版本保持和 CBP 效果。
- [年龄效应为何没有出现：文献线索](blue-print/age-plasticity-duration-difficulty.md)：Dohare 2024、Lyle 2022／2023／2024／2025 与 warm-start 研究的定向检索，对应到当前固定库年龄实验的解释边界。
- [真实未见目标的年龄对照与旧能力保持](../specs/021-real-target-age-retention.md)：主规格的两目标设计已由 SPEC-022 修订，保留分叉、初始函数与统计约束。
- [CBP 后续研究交接](blue-print/cbp-decoupled-refresh-handoff.md)：保留分离预算、资格、选择与操作的开发背景；顶部更新当前接手优先级，记录分支来源、阴性结果与配对限制。
- [按诊断标签选择刷新操作](blue-print/cause-conditioned-refresh.md)：按当前测量选择参数／状态操作的可证伪候选；六臂、动作数量匹配的随机路由及低剂量诊断边界，执行见 SPEC-018。
- [目标切换时的可塑性测试与神经元替换](blue-print/目标切换与可塑性研究计划.md)：区分已有 CBP/ReDo 开发结果与待做比较；安排回收、局部状态重置和旧偏好保护的对照。
- [FTN 任务与三类能力的测量](ftn-task-and-measurement.md)：任务定义、保持、新学习与折中的区别，以及塑性结论需要的对照。
- [CMORL 研究路线与文献边界](blue-print/CMORL研究路线.md)：稳定性与可塑性的长期目标、现有证据、四个假设、相关研究和环境安排。
- [第一阶段：CORE3 神经元再生](../specs/004-core3-neuron-recycling.md)：已确定研究目标；先比较 ReDo/CBP，后续新方法依实验发现推进。
- [实验协议](../specs/002-experiment-protocol.md)：评价、拟合诊断、统计与资源要求；完整实验尚未执行。

知识库基于本地论文与笔记，并补充了下一阶段计划所需的定向原文核查；这不是系统性文献综述。引用中的预测性和二手材料仍需回溯原文，不据检索未命中宣布研究空白。
