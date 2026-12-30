# 可塑性与目标切换：论文阅读入口

更新于 2026-12-29。本目录记录中文阅读卡。下列十篇核心论文的原文 PDF 保存在本地 `docs/vendor/papers/`；新增演讲与产品发布材料另列，未取得全文或本地缓存时显式说明。阅读卡与来源记录由 Git 管理，论文全文缓存被忽略；原文没有改写或作为项目代码执行。

早期[研究计划](../blue-print/目标切换与可塑性研究计划.md)关注目标切换后学习能力是否下降。目前还要研究[过去经验怎样帮助后续学习](../blue-print/cmorL-subsequent-learning.md)，同时测量旧偏好保持。即使基线没有明显退化，也能比较不同方法的收益与代价。

近期可先读 [Hopper 可塑性诊断的六篇论文](hopper-plasticity-diagnosis.md)，再看 [SPEC-026](../../specs/026-hopper-plasticity-diagnosis.md) 的动作排序、短拟合与真实学习验证。六篇中两篇与下表重合，另四篇按摘要整理，不增加本地全文数量。若关注“切换偏好后调不出旧行为”，另读[偏好复用的三组解释](preference-reuse-morl.md)：GPI 与后继特征、偏好条件策略的表示塌缩、持续 RL 的部件迁移，各自对应一个可检验假设。各卡区分论文发现和项目假设，定向阅读不足以确认方法新颖性。

2026-12-27 新增 [CCF-A 持续学习文献地图](continual-learning-ccfa-2025-2026.md)，涵盖近期 NeurIPS、ICML、ICLR 的正式论文与单列的 MORL 预印本。它服务于[NeurIPS 2027 投稿准备](../blue-print/neurips-2027-plan.md)，以官方摘要和录用记录为依据，不增加本地 PDF 缓存数量。

2026-12-28 新增 [RL 失稳与 CBP 的 MuJoCo 源码核查](rl-instability-and-cbp-mujoco.md)，对照 TD3 估值、primacy bias、ReDo、塑性探针及较新的归一化／激活工作；其中逐项记录 Nature 的 PPO 配置、actor／value 替换范围和 Adam 状态路径。此次没有增加 PDF 缓存。

2026-12-28 新增 [Hopper 925k：性能悬崖、暂时性遗忘与旧技能保护](hopper-cliffs-and-stability-gap.md)。先读 Cliff Diving 和两篇 Stability Gap，再按问题比较 EWC、行为约束、CHAIN 与 CBP。附[下一窗口计划](../blue-print/hopper-925k-retention-plan.md)。

2026-12-29 新增 [A-GEM 能保护什么](agem.md)，对照原始投影、Adam 实际位移和机器人基准，关联[参数更新方向实验](../blue-print/hopper-update-direction-and-agem.md)；本地 [1M 诊断结果](../../changelog/2026-12-29-hopper-update-audit-results.md)显示平均约束只触发 16.7%，四处保存位置均未触发。未新增本地 PDF。

2026-12-29 新增 [Goodfire：从神经元激活到可检验的功能解释](goodfire-neurons.md)，区分可解释性、可恢复性与永久回收风险。对应[Hopper 激活恢复与 AGN 计划](../blue-print/hopper-activation-to-agn.md)，仅引用网页原文，未新增本地 PDF。

## 推荐阅读顺序

| 顺序 | 阅读卡 | 主要用途 | 原文入口 |
| --- | --- | --- | --- |
| 1 | [CORE3：持续目标与奖励复习](core3.md) | 目标切换、缺失奖励、Figure 2／3 原图解读与本项目对照 | [IJCAI 正式版](https://www.ijcai.org/proceedings/2024/0490.pdf) |
| 2 | [Capacity loss / InFeR](capacity-loss.md) | 理解如何测量训练历史后的新函数学习能力 | [arXiv v2 PDF](https://arxiv.org/pdf/2204.09560v2) |
| 3 | [CBP：维持长期学习能力](cbp.md) | 了解选择性神经元替换的实验依据 | [Nature 正式版](https://www.nature.com/articles/s41586-024-07711-7.pdf) |
| 4 | [ReDo：休眠与回收](redo.md) | 理解当前数据分布上的低激活与回收 | [ICML PDF](https://proceedings.mlr.press/v202/sokar23a/sokar23a.pdf) |
| 5 | [Understanding Plasticity](understanding-plasticity.md) | 补充可塑性探针与优化几何的解释 | [ICML PDF](https://proceedings.mlr.press/v202/lyle23b/lyle23b.pdf) |
| 6 | [Disentangling：多种原因与强基线](disentangling.md) | 设计归一化、权重控制等比较 | [arXiv v1 PDF](https://arxiv.org/pdf/2402.18762v1) |
| 7 | [C-CHAIN：减少 churn](churn.md) | 检查 batch 更新对其他输出的影响 | [PMLR 官方镜像 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tang25g/tang25g.pdf) |
| 8 | [Neuroplastic Expansion](expansion.md) | 对照增长、回收和复习的已有联合方法 | [arXiv v3 PDF](https://arxiv.org/pdf/2410.07994v3) |
| 9 | [EWC：固定容量下的权重保护](ewc.md) | 了解权重保护方法与容量限制 | [arXiv v2 PDF](https://arxiv.org/pdf/1612.00796v2) |
| 10 | [生长与弹性网络](growing-elastic-networks.md) | 了解在线持续学习中的增长、剪枝与休眠比例 | [arXiv v1 PDF](https://arxiv.org/pdf/2608.01475v1) |

## 神经科学机制参考

| 阅读卡 | 用途 | 证据范围 |
| --- | --- | --- |
| [Akers 等 2014：海马神经发生调控遗忘](neuroscience/akers2014-hippocampal-neurogenesis.md) | 理解替换神经元与旧记忆保持之间的权衡，以及时机、剂量和目标新旧程度 | 用户提供的剪藏与中文翻译；未缓存 PDF，未复现动物实验，附 NICE／NISPA／PNAS 2022 等会议与计算工作线索 |

这些材料不计入上面的十篇核心论文；它们用于提出 Hopper 实验假设，不直接证明任何回收算法有效。

## 补充演讲与发布材料

| 阅读卡 | 用途 | 证据范围 |
| --- | --- | --- |
| [Sutton：机器人幼儿园](sutton-robot-kindergarten.md) | 从自身经验在线学习的研究动机与系统要求 | 官方 keynote 摘要可检索片段；未取得同名完整论文／逐字稿 |
| [OpenAI Voyager 与 GPT 的持续学习证据](openai-voyager-continual-learning.md) | 记录 2026-12-22 型号、机器人反馈示例及与参数可塑性的区别 | 官方发布与 release notes 可检索片段；全文抓取和浏览器访问受限，无模型实测 |

这些材料不计入上面的十篇离线论文，也不据产品演示声称长期持续学习已解决。[Hopper 下一步开发讨论](../blue-print/cmorL-subsequent-learning.md)第 8 节将它们对应到共同历史、分叉与评价。

## 离线查看

下列路径相对于仓库根目录，可复制到 VS Code 的快速打开中查看。缓存不随 Git 克隆分发，所以文档中的常规 PDF 链接指向原始来源；本地副本的版本、字节数和 SHA-256 见 [来源清单](../../vendor/paper-sources.md)。

| 论文 | 本地 PDF 路径 |
| --- | --- |
| CORE3 | `docs/vendor/papers/li2024-core3/paper.pdf` |
| Capacity loss | `docs/vendor/papers/lyle2022-capacity/paper.pdf` |
| CBP | `docs/vendor/papers/dohare2024-cbp/paper.pdf` |
| ReDo | `docs/vendor/papers/sokar2023-redo/paper.pdf` |
| Understanding Plasticity | `docs/vendor/papers/lyle2023-plasticity/paper.pdf` |
| Disentangling | `docs/vendor/papers/lyle2024-disentangling/paper.pdf` |
| C-CHAIN | `docs/vendor/papers/tang2025-churn/paper.pdf` |
| Neuroplastic Expansion | `docs/vendor/papers/liu2025-expansion/paper.pdf` |
| EWC | `docs/vendor/papers/kirkpatrick2017-ewc/paper.pdf` |
| 生长与弹性网络 | `docs/vendor/papers/kong2026-growing/paper.pdf` |

## 阅读卡约定

每张卡记录研究问题、方法、论文支持的发现、不能直接推出的结论，以及与本项目的关系。仅核查摘要的部分显式标记，不把它写成已经复现或完成全文逐项核查。后续补实验配置和精确图表引用时，应核对本地保存的版本；不同预印本与正式版不能混用作者表、页码或数字结果。
