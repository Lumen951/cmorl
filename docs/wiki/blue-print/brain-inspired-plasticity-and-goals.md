# 脑怎样兼顾稳定性与可塑性：机制线索与对 CMORL 的启发

更新：2026-12-15。本文是文献调研与待检验的研究构想，不是已实现的方法。检索得到的是线索，引用前请回到原文核对细节；脑机制的类比只能提出假设，不能直接当作算法有效的证据。

## 为什么现在查这个方向

我们已经看到，CBP 在部分阶段更好，但第 3 任务的优势后来丢失；ReDo 在当前配置下更差。两个方法都是对共享层做同一种操作：换掉一些单元，并清掉对应的 Adam 状态。到目前为止，实验一直在"重置单元"这一种机制里找答案。人脑没有一块地方会周期性把神经元随机重接，却能持续学习几十年。它靠的可能是几种不同过程共同配合，因此值得先看清楚有哪些机制，再决定我们的模型还要补什么。

## 一、脑里与可塑性损失、灾难性遗忘相关的机制

| 机制（主要脑区或过程） | 做什么 | 与我们的问题有什么关系 |
| --- | --- | --- |
| 互补学习系统：海马快速编码，新皮层慢速整合 | 新经历先快速存下来，再通过回放与旧知识交错，缓慢写入皮层 | 直接对应"新旧数据交错训练"，是灾难性遗忘的经典解释 |
| 成体海马神经发生（齿状回） | 不断有新生神经元长入回路，旧连接被替换 | 最接近 CBP 的"刷新"机制，但主要效果是提高模式分离并促进遗忘 |
| 树突棘与突触周转（皮层、海马 CA1） | 突触每天形成和消失，单个连接并不稳定 | 结构持续变化时记忆还能保留，靠的是分布与冗余，而不是只保留固定连接 |
| 稳态可塑性：突触缩放与内在可塑性 | 根据活动水平整体调高或调低神经元增益 | 类似根据状态动态调整尺度或学习率，防止单元饱和或沉默 |
| 神经调质门控：多巴胺、乙酰胆碱等 | 预测误差、注意和新颖性决定哪些突触被修改 | 像"显著事件才写入"的门控学习率，与我们全局固定 lr 不同 |
| 睡眠与离线回放 | 在休息时重放近期和旧的经验 | 与互补学习系统配套的巩固过程，不是简单的随机复习 |

### 1. 互补学习系统

McClelland、McNaughton 和 O'Reilly 在 1995 年提出，海马快速学习新经验，新皮层则通过反复回放、新旧交错，慢慢整合进已有知识。如果新皮层也快速覆盖旧表征，早期就会发生灾难性干扰。睡眠中的回放（Wilson 与 McNaughton，1994）为这套说明提供了生理证据。

对 CMORL 的直接启发有两点。第一，快系统与慢系统分开：CORE3 用奖励模型补全旧奖励，只补了"信号"，没有补旧轨迹，也不等于快慢双存储。第二，交错学习本身就能减轻遗忘。我们的 CBP/ReDo 实验里没有专门的回放；FTN 的训练每阶段只采当前任务数据，旧目标只在评价时出现。这可能是旧任务退化的前提之一，值得用纯回放对照来检验。

### 2. 成体海马神经发生：最像"刷新"的机制

Akers 等人 2014 年发表于 Science 的实验显示，成年小鼠学习后增加神经发生（奔跑、美金刚、氟西汀或删除 p53）会促进遗忘；用更昔洛韦或替莫唑胺抑制幼鼠神经发生则减少遗忘；出生后神经发生较少的早成性豚鼠与八齿鼠没有婴儿期遗忘，人为提高它们的神经发生又会诱发遗忘。完整结果与限制见 [Akers 2014 阅读卡](../papers/neuroscience/akers2014-hippocampal-neurogenesis.md)。Gao 等人 2018 年进一步发现，增加神经发生优先影响近期记忆，对远期记忆影响较小。另一条线索是模式分离：新生神经元帮助区分相似输入，提高记忆分辨率（见"pattern separation 与 neurogenesis 悖论"的综述）。因此，神经发生带来的既不是单纯变好，也不是单纯变坏，它同时提高分辨相似经验的能力，并削弱旧记忆的保持。2016 年 Nature Communications 的工作还显示，这种遗忘可以减少新旧记忆之间的前摄干扰，使新且冲突的信息更容易编码。

这和 CBP 的关系值得仔细说。CBP 选择低贡献单元，重置参数与状态，希望网络保留学习能力；神经发生则是往回路里加入新细胞，并让旧回路重排，代价是旧记忆更容易丢。二者都在做"替换一部分结构"，但生物系统有几项 CBP 没有的特点：新生神经元要经过数周的成熟期才真正参与计算；它们集中在一个专门区域（齿状回），而不是随机散布在所有隐藏层；替换是持续小流量的，不是一次性大批量。这些差异提示我们可以检查 CBP 的成熟期与替换节奏，而不是把"回收"当成已找到的生物学对应物。

这篇论文给 Hopper 实验带来三点具体检查。第一，如果 1.5M 历史后期出现可塑性下降，CBP 分支要同时报告新目标学习与旧目标保持；新目标变好而旧目标退化是可能的权衡，不能只报一边。第二，历史阶段内持续回收与只在共同快照后启用回收要分开，因为前者更像旧目标刚学会就不断重塑回路，后者才对应"出现可塑性损失后用替换恢复学习能力"。第三，旧目标保持要按目标最后出现的阶段远近分别统计，并记录实际替换剂量与成熟期；高替换率（如 C5）若伤害旧能力，属于需要报告的结果，而不是调参时要避开的异常。

### 3. 树突棘与突触周转：结构在变，记忆也能稳住

Attardo 等人 2015 年 Nature 的活体成像显示，成年海马 CA1 的树突棘寿命有限、不断更替；皮层中也有显著周转，且学习前某区域的周转热点可以预测学习效果（Nature Communications，2018）。计算模型进一步指出，如果记忆由冗余、分布的连接群体编码，那么即使大量单个突触被替换，整体记忆仍可保留（"Formation and Maintenance of Robust Long-Term Information Storage in the Presence of Synaptic Turnover"，2015；"Stable memory and computation in randomly rewiring neural networks"，2019）。

对我们的提醒是：随机换掉一部分单元不一定立刻伤到能力，损失大小取决于旧信息是否被冗余编码、是否得到保护，以及回收是否与学习信号配合。所以"换单元"的效果应当按层、按任务重要程度分别测，而不只看总替换数。我们在 FTN 上也确实看到各层休眠率与效果不一致，这与"不同位置的冗余度不同"相符。

### 4. 稳态可塑性：让神经元保持在可响应区间

Turrigiano 等人的工作表明，神经元通过突触缩放把整体兴奋性维持在目标范围，活动太低就整体增强，太高就整体减弱；内在可塑性则调节单个神经元的兴奋性。这类机制并不记录具体经验，而是维持"还能被过程写入"的状态。也有研究提醒，稳态机制如果实现不当，会干扰 Hebbian 可塑性，损害记忆保持（"Homeostatic intrinsic plasticity, neural heterogeneity and memory maintenance"）。

与我们最贴近的是 Adam 二阶矩那条线：历史二阶矩固定了各坐标的有效步长，某些坐标因此在后期走不动。稳态可塑性提供了一个相反的思路，根据神经元当前活动调整增益，而不是让历史统计长期锁死。后续可以在 Adam 状态干预之外，增加权重尺度或激活归一化这类对照，并检查它们能否在保持旧目标的同时恢复新目标学习。

### 5. 神经调质门控：谁有资格写

多巴胺的相位信号编码奖励预测误差，并调节可塑性窗口；乙酰胆碱与注意、编码有关。这条线提示"学习率是状态相关的"：只有在意外、显著或有预测误差的时候才写入，平时保持稳定。我们目前所有参数都共享同一个优化器和全局学习率，新旧知识在写入时没有优先级。神经调质给出的方向是：按预测误差、不确定性或新颖性选择哪些连接应该更新。这在概念上接近一个"显著事件门控"，与 CBP 基于激活大小选单元的规则不同。

## 二、两个值得借鉴的人的特征

### 2.1 目标抽象：不只是当前的 reward

人在做事时会保留一个比当前奖励更抽象的目标。前额叶沿前后轴有从具体动作到抽象规则的层级（Koechlin 等，2003；Badre 与 D'Esposito，2009；Botvinick 等，2009）；灵长类前扣带回和前额叶有专门编码子目标的神经元与误差信号（Ribas-Fernandes 等，2011；Chiang 与 Wallis，2018）；人脑 fMRI 研究显示当前子目标可以从岛叶和腹内侧前额叶的活动解码（2025 年的层级行为研究）。更一般地说，海马和前额叶支持类似"认知地图"的知识组织，让同一个抽象目标可以对应多套具体手段（Behrens 等，2018）。元强化学习的研究也提出，前额叶的工作方式像是根据任务分布动态调整的元学习系统（Wang 等，2018）。

在强化学习里，这对应 options 与层次化框架：Sutton、Precup 和 Singh（1999）提出把行为抽象成可复用的时间扩展动作；FeUdal Networks（Vezhnevets 等，2017）用管理器给工作者下发目标向量；option-critic（Bacon 等，2017）学习终止函数。目标条件策略则把目标作为独立输入（Schaul 等，2015）。

回到 CMORL。现在我们的代理把偏好向量 ω 直接作为目标输入，共享层在每个阶段根据当前 ω 重新拟合；旧目标没有独立于权重之外的表示。一个可能的设计是：引入低维的目标表征 z，由偏好和已见目标关系学出来，策略条件化在 z 上；不同的旧目标被压缩为 z 空间中的坐标，新偏好可以通过组合已有子目标得到。若 z 真的抓住了比 ω 更本质的结构，应当能看到两点：一是在从未一起训练过的偏好组合上泛化更好；二是切换阶段时共享层不需要大幅改写，从而减少干扰。反过来说，如果学到的 z 只是把 ω 再记一遍，那么它在组合泛化上不会有优势，这也是需要检验的零假设。另外，抽象有错配风险：一旦目标层级分得太粗，就会产生负迁移。

### 2.2 灵活切换目标：打断、去做别的，再回来

人可以在任务进行到一半时停下来处理突然想到的另一件事，完成之后再回到原来的目标。这种能力在我们当前的 CMORL 设定里完全不存在。FTN 五个阶段依次到来，每一阶段网络只接收当前目标对的奖励，阶段内目标固定，代理不能主动回到旧目标，也不能在中间插入一个子目标。

脑里与切换有关的结构有：前额叶与基底节对工作记忆的门控（Frank、Latham 与 Sejnowski，2001；O'Reilly 与 Frank，2006），让目标维持在"前台"，并在需要时更新；前扣带回做冲突监测和切换信号（Botvinick 等，2001；Shenhav 等，2013）；Braver 等人（2007）区分主动与被动两种控制方式，被动方式是在冲突出现后才调整；认知心理学里的任务切换代价（Monsell，2003）说明切换本身有成本。目标导向与习惯系统之间还存在竞争与分工（Daw 等，2005）。

对应的计算框架是 options 的"可被中断"性质。Sutton 等人在 1999 年的定义里，高层策略可以在任意时刻终止底层 option，切换是框架的一部分而不是例外。目标条件强化学习也允许在每一步换目标。但在我们已实现的 CORE3 风格训练里，没有这一层：旧目标的奖励是通过模型"补"出来的，不是代理选择回到旧目标去练习。

一个可能的实现方向是给代理一个显式的目标切换通道。网络维护当前目标上下文 z_t，一个上层控制器可以按规则或通过学习决定何时切换：可以切到旧偏好做短暂复习，也可以切到某个子目标（例如只优化一个 objective），完成后回到原目标。这与简单的回放有区别：回放是由训练代码把旧数据混进 batch，不改变代理的选择行为；切换是代理在一个时间窗口里真的去执行另一个目标，并承担切换成本。因此可以直接测量"被打断后回到原目标需要多久恢复"，这是一个当前指标没有覆盖的能力，也是可塑性的一角。

风险同样需要说清。频繁切换会引入切换成本，可能拖慢当前目标学习；"切换"如果只是变相增加了旧数据复习量，那它的收益就只是回放的收益。所以实验必须与等交互预算的随机回放对比，并控制参数量与信息量。另一个边界是：阶段切换时偏好输入变长，评价曲线本身有跳升，这不应与遗忘混为一谈。

## 三、这些线索怎样接到现有实验

短期主线不变：先按[四环境对照计划](core3-four-benchmark-comparison.md)把 CORE3 基线与 +ReDo、+CBP 在同一实现上比较清楚，并把整体 HV 与逐任务保持分开报告。目前已有运行的评价文件只保存了均值 regret 与效用，没有保存每个偏好的向量回报，所以 HV、SP、BWT 需要重新评价时一并保存逐偏好详情。这是工程任务，不改变训练。

中期可以安排两个低成本的验证方向：

1. 目标切换探针。在 FTN 的阶段训练中按固定间隔插入切换：短暂执行旧偏好若干局，再回到当前偏好。比较当前任务学习速度、旧任务保持和切换恢复成本，同时用等交互量的随机回放作对照。它只改训练循环与评价，不改网络结构。
2. 目标抽象的表征检验。先在已有 FTN 数据上测未见偏好组合的泛化作为下界，再决定是否引入低维目标嵌入 z。验收看它是否在组合偏好与跨阶段迁移上优于直接输入 ω，以及是否减少共享层的改写量。

更远的方向是稳态调节与神经调质式门控：按活动水平调整增益、按预测误差调节写入，用来补充结构更新的不足。这些目前只是假设，必须和已有方法（归一化、回放、学习率调节）做同预算比较后再判断价值。

## 四、下一个具体问题：新单元需要多长的成熟期，怎样判断成熟

短期主线保持不动：先按[四环境对照计划](core3-four-benchmark-comparison.md)在同一实现上比较 CORE3 与 +ReDo、+CBP，并补齐整体 HV 和逐任务保持的评价。长期再把脑机制放进不同任务里检验，第一件要有明确答案的事是成熟期。

我们现在的 CBP 只用一个年龄门槛：年龄超过 maturity=20 就重新进入候选。结果在阶段 5 的日志里，同一单元重复被选中的间隔中位数恰好是 21 次更新，紧贴门槛。也就是说，一个刚长出来的单元可能还没有形成稳定输出，就又被当成低效用单元换掉。脑中新生神经元要经过数周才整合进回路，这个现象提示我们检查两件事。

第一，成熟期应该多长。年龄下限目前是 20 次更新，远短于一次阶段训练的上万次更新。可以比较几档固定年龄门槛，例如 20、100、500、1000 和 5000 次更新，在相同总替换预算下看当前目标学习与旧任务保持如何变化。年龄门槛越长，可替换的候选越少，实际替换量会下降，因此必须记录每层真实替换数，并在必要时对预算做匹配。

第二，用什么来判断成熟，而不是只看活了多久。年龄只是代理变量。更贴近“能否贡献输出”的判断可以包括：出生后出边从零开始恢复到多少；它对层平均贡献的效用是否接近稳定；它是否在多个输入上被激活；它的入边是否收到了有效梯度。这些可以做成候选规则，例如“年龄超过下限且出边范数或贡献超过层内阈值才可回收”，或“效用 EMA 随年龄校正后再看排名”。实验中同时记录新单元从出生到首次产生非零出边、到贡献达到稳定水平需要多少更新，以及每次被选的间隔。

评价同时看三组结果：当前目标任务学得更快还是更慢，所有旧任务保持得怎样，以及替换是否真的让更多单元长期存活并参与计算。单纯延长成熟期会让替换变少，所以如果效果变好，需要与“同样少替换但用原规则”的对照区分，才能说明是成熟机制本身在起作用。

2026-12-16 的五档对照给出了第一组结果，方向和原设想相反：成熟期从 20 拉长到 5000 后，当前目标与旧目标的阶段末 regret 都变差，阶段 5 当前目标从 0.131 升到 3.421。观察到的机制是，每次回收先清零出边并把效用重置，单元成为最低效用候选；成熟期只决定它多久以后能再次被选，并没有让它在这段时间里学会贡献。长成熟期把替换从少数单元摊到所有单元，使约 96% 的单元长期处于刷新后的恢复期。另一个待检验线索是效用 EMA 没有年龄校正，年轻单元估值天然偏低。详细数字和下一步（更短门槛、预算匹配、年龄校正、功能成熟判据）见[成熟期对照记录](../../changelog/2026-12-16-ftn-cbp-maturity.md)与 [SPEC-015](../../specs/015-ftn-cbp-maturity.md)。

## 五、清楚的边界

以上内容区分三类：脑科学事实来自公开论文，本文只转述其结论，未逐项复现原始实验；算法类比是本文提出的设想，需要实验验证；对于"刷新机制"的说法，目前最接近的证据是成体神经发生与突触周转，但它们促遗忘、保记忆的作用和 CBP 的意图并不相同。不能因为机制听起来合理，就认定某种回收策略在 CMORL 中一定有效。

## 参考来源

- McClelland, McNaughton, O'Reilly (1995), Why there are complementary learning systems in the hippocampus and neocortex, *Psychological Review*（[PubMed](https://pubmed.ncbi.nlm.nih.gov/7624455/)）
- Wilson, McNaughton (1994), Reactivation of hippocampal ensemble memories during sleep, *Science*
- Akers et al. (2014), Hippocampal neurogenesis regulates forgetting during adulthood and infancy, *Science*（[PubMed](https://pubmed.ncbi.nlm.nih.gov/24812394/)）；详细阅读卡见 [Akers 2014](../papers/neuroscience/akers2014-hippocampal-neurogenesis.md)
- Gao et al. (2018), Elevation of hippocampal neurogenesis induces a temporally graded pattern of forgetting of contextual fear memories, *J Neurosci*（[PubMed](https://pubmed.ncbi.nlm.nih.gov/29453206/)）
- Epp et al. (2016), Neurogenesis-mediated forgetting minimizes proactive interference, *Nature Communications*（[DOI](https://doi.org/10.1038/ncomms10838)）
- Tran et al. (2022), Adult neurogenesis acts as a neural regularizer, *PNAS*（[DOI](https://doi.org/10.1073/pnas.2206704119)）
- Gurbuz et al. (2024), NICE: Neurogenesis Inspired Contextual Encoding for Replay-free Class Incremental Learning, *CVPR*（[DOI](https://doi.org/10.1109/cvpr52733.2024.02233)）；NISPA, *ICML* 2022（[arXiv](https://arxiv.org/abs/2206.09117)）
- Attardo et al. (2015), Impermanence of dendritic spines in live adult CA1 hippocampus, *Nature*（[Nature](https://www.nature.com/articles/nature14467)）
- Hotspots of dendritic spine turnover facilitate clustered spine addition and learning and memory (2018), *Nature Communications*（[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5789055/)）
- Stable memory and computation in randomly rewiring neural networks (2019)（[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6689785/)）
- Homeostatic plasticity and synaptic scaling（[Wikipedia](https://en.wikipedia.org/wiki/Synaptic_scaling)）；Homeostatic intrinsic plasticity and memory maintenance（[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4697492/)）
- Frank, Latham, Sejnowski (2001), A cortical–basal ganglia circuit for reward-guided behavior, *Nature Neuroscience*
- O'Reilly, Frank (2006), Making working memory work, *Neural Computation*
- Braver, Gray, Burgess (2007), Explaining the many varieties of working memory variation: Dual mechanisms of cognitive control
- Monsell (2003), Task switching, *Trends in Cognitive Sciences*
- Daw et al. (2005), Uncertainty-based competition between prefrontal and dorsolateral striatal systems for behavioral control, *Nature Neuroscience*
- Koechlin et al. (2003), The architecture of cognitive control in the human prefrontal cortex, *Science*
- Badre, D'Esposito (2009), Is the rostro-caudal axis of the frontal lobe hierarchical?, *Neuron*
- Botvinick et al. (2009), Hierarchically organized behavior and its neural foundations（[PDF](https://web.stanford.edu/class/psych209/Readings/BotvinickEtAl09Hierarchically.pdf)）
- Ribas-Fernandes et al. (2011), A neural signature of hierarchical reinforcement learning, *Neuron*
- Chiang, Wallis (2018), Neuronal encoding in prefrontal cortex during hierarchical reinforcement learning（[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7328788/)）
- Ribas-Fernandes et al. (2019), Subgoal- and goal-related reward prediction errors in medial prefrontal cortex（[PubMed](https://pubmed.ncbi.nlm.nih.gov/30240308/)）
- The representation and valuation of subgoals in the human brain during model-based hierarchical behavior（[PubMed](https://pubmed.ncbi.nlm.nih.gov/41690311/)）
- Behrens et al. (2018), What is a cognitive map? Organizing knowledge for flexible behavior, *Neuron*
- Wang et al. (2018), Prefrontal cortex as a meta-reinforcement learning system, *Nature Neuroscience*
- Sutton, Precup, Singh (1999), Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning, *Artificial Intelligence*
- Vezhnevets et al. (2017), FeUdal Networks for Hierarchical Reinforcement Learning
- Bacon, Harb, Precup (2017), The Option-Critic Architecture
- Schaul et al. (2015), Universal Value Function Approximators
- Shenhav et al. (2013), The expected value of control, *Neuron*
