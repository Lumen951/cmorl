# Neuroplastic Expansion：增长、删除与经验复习

论文：Jiashun Liu、Johan Obando-Ceron、Aaron Courville、Ling Pan，*Neuroplastic Expansion in Deep Reinforcement Learning*，ICLR 2025。

原文：[会议页面](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e094d1e30e88949ed466067aef6be546-Abstract-Conference.html)、[arXiv 页面](https://arxiv.org/abs/2410.07994)、[保存的 v3 PDF](https://arxiv.org/pdf/2410.07994v3)，版本日期 2025-06-02。

本地：`docs/vendor/papers/liu2025-expansion/paper.pdf`。指纹见 [来源清单](../../vendor/paper-sources.md)。阅读状态：核查摘要、方法构成和元信息；具体公式、存储需求和消融待全文阅读，未复现。

## 方法与摘要结论

Neuroplastic Expansion 从较小网络出发，依据梯度潜力增加神经元，删除休眠单元，并通过经验复习进行巩固。论文在 MuJoCo 与 DeepMind Control Suite 等任务中评价适应与控制表现。

因此，神经元增长、回收与复习的联合思路已经有直接先例。不过，摘要不能确定该方法能否保留 CORE3 条件下的所有旧偏好，也不能直接得出固定容量下的优势。

## 对本项目的用途

[研究计划](../blue-print/目标切换与可塑性研究计划.md) 当前先固定共享隐藏层宽度，以区分单元选择与净增容量的作用。如果后续增加实际宽度，需要另计参数、累计计算和峰值内存，不能只比较末期 regret。

历史偏好保护也需要与同信息预算的直接 rehearsal 比较。否则，新方法的收益可能来自保存了更多历史经验，而非替换规则本身。

方法定型前应核对它如何选择新单元、删除单元与组织复习，避免把已有组合换名当作贡献。当前特色只定位为目标切换时的可塑性测试及偏好条件保护，尚未作首次性判断。

返回 [论文索引](README.md)。
