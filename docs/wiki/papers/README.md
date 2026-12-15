# 可塑性与目标切换：论文阅读入口

更新：2026-12-04。本目录记录中文阅读卡，原文 PDF 保存在本地 `docs/vendor/papers/`。阅读卡与来源记录由 Git 管理，论文全文缓存被忽略；原文没有改写或作为项目代码执行。

这些材料服务于 [下一阶段研究计划](../blue-print/目标切换与可塑性研究计划.md)：先确认目标切换时是否出现学习能力下降，再检验 CBP/ReDo，最后研究历史偏好保护。各卡将论文发现与本项目的假设分开；定向阅读和摘要核查不等于系统性文献综述，也不保证方法新颖性。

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

## 阅读卡约定

每张卡记录研究问题、方法、论文支持的发现、不能直接推出的结论，以及与本项目的关系。仅核查摘要的部分显式标记，不把它写成已经复现或完成全文逐项核查。后续补实验配置和精确图表引用时，应核对本地保存的版本；不同预印本与正式版不能混用作者表、页码或数字结果。
