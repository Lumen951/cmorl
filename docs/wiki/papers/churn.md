# C-CHAIN：减少更新造成的输出变化

论文：Hongyao Tang、Johan Obando-Ceron、Pablo Samuel Castro、Aaron Courville、Glen Berseth，*Mitigating Plasticity Loss in Continual Reinforcement Learning by Reducing Churn*，ICML 2025，PMLR 267。

原文：[论文页面](https://proceedings.mlr.press/v267/tang25g.html)、[PMLR 官方资产镜像 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tang25g/tang25g.pdf)。本地：`docs/vendor/papers/tang2025-churn/paper.pdf`。指纹见 [来源清单](../../vendor/paper-sources.md)。

阅读状态：已核查摘要和出版元信息；2026-12-15 补查本地正式 PDF 的 §4.3、式 8，确认方法在当前训练 batch 之外的参考数据上约束输出变化。实现细节、全部消融与预算仍待逐项阅读，未复现。

## 问题与摘要结论

论文讨论 churn，即网络在某个 batch 上训练时，其其他输出发生变化。作者将 churn 与 NTK 矩阵秩下降和可塑性联系起来，并提出 Continual Churn Approximated Reduction（C-CHAIN）。

摘要报告在 Gym Control、ProcGen、DeepMind Control Suite 和 MinAtar 等实验中的改善。不过，摘要不足以确定每个任务均获益，也没有为本卡提供完整配置或数值结论。

## 与当前现象的联系

本项目发现部分训练更新会改变关键节点的动作排序，甚至在总误差没有明显上升时造成 regret 退化。论文提供了一种值得检查的解释方向，但还没有证据说明我们观察到的变化就是其讨论的 NTK 机制。

因此，后续应在固定状态、动作与偏好集合上记录更新前后的输出变化，并检查动作翻转与新目标学习速度。低 churn 本身也不是最终目标；若它抑制必要的适应，同样可能不利。

对最新 Adam 试验，相同参数步幅也可能在两个年龄造成不同的输出变化，这使本文成为表示敏感度和旧偏好保护两个假设的相关参照。式 8 约束参考 batch 上的输出差异平方，但这种量不能直接等同旧任务 regret：数值变化小可能仍翻转接近边界的动作。计划中的比较还要说明参考数据从哪里来、额外存储多少，以及单纯用同一数据复习是否已足够。

## 对本项目的用途

在 [下一阶段计划](../blue-print/目标切换与可塑性研究计划.md) 中，它可作为非替换方法的比较方向，并帮助衡量回收造成的即时扰动。正式实现前需核对论文具体约束对象、额外样本需求、梯度处理与计算成本，不能根据摘要自行命名一个实现为 C-CHAIN。

返回 [论文索引](README.md)。
