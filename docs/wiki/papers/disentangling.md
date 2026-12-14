# Disentangling：多种原因与强简单基线

论文：Clare Lyle、Zeyu Zheng、Khimya Khetarpal、Hado van Hasselt、Razvan Pascanu、James Martens、Will Dabney，*Disentangling the Causes of Plasticity Loss in Neural Networks*。

保存版本：[arXiv:2402.18762v1](https://arxiv.org/abs/2402.18762v1)，2024-02-29；[固定版本 PDF](https://arxiv.org/pdf/2402.18762v1)。另有 [PMLR 274 页面](https://proceedings.mlr.press/v274/lyle25a.html)，本卡不混用版本与会议年份。

本地：`docs/vendor/papers/lyle2024-disentangling/paper.pdf`。指纹见 [来源清单](../../vendor/paper-sources.md)。已核对摘要和出版信息，以及原文的标签变化、目标尺度和增量回归对照。

## 研究问题与摘要结论

作者研究可塑性下降的不同解释及其关系。摘要强调可能有多种机制共同参与，因此单独修复一项未必能维持学习能力，并报告 LayerNorm 与 weight decay 的组合在合成分布变化和 Atari 实验中的效果。

摘要层面的证据不足以确定哪种机制在我们的偏好条件 Q 网络中占主导，也不能据此宣布某个 optimizer 最优。具体适用条件需要回到方法和消融核对。

## 预测增量的直接先例

附录 B.3 在 contextual bandit 的 DQN 快照上重建优化器，以每条样本的初始预测加上固定高频扰动为目标，回归 2,000 步。用当前预测减去初始预测，再拟合该扰动，可得到相同的误差。目标尺度和标签骤变分别见 §3.1、§4.1 与附录 E。FTN 的适配与对照见 [预测增量拟合](../blue-print/ftn-residual-fitting.md)。

## 对本项目的用途

这篇论文为 [研究计划](../blue-print/目标切换与可塑性研究计划.md) 的强基线比较提供依据。CORE3、+LayerNorm、+weight decay 与二者组合应获得合理且相同的调参预算，再与 CBP/ReDo 比较。

如果原 Adam 分支难学而新 Adam 分支恢复，先检查 optimizer 历史；如果多种分支都难学，再检查表示、容量和任务。即便替换有效，也不能据此推断所有困难都由休眠造成。

后续全文核查应记录：各机制如何被分别操纵、归一化的位置、weight decay 的实现与强度、optimizer 设置，以及任务变化是否包含标签和输入的共同变化。在这些细节确认以前，不从本卡直接生成正式实验配置。

返回 [论文索引](README.md)。
