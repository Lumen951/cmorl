# Understanding Plasticity：拟合探针与优化几何

论文：Clare Lyle、Zeyu Zheng、Evgenii Nikishin、Bernardo Avila Pires、Razvan Pascanu、Will Dabney，*Understanding Plasticity in Neural Networks*，ICML 2023，PMLR 202，23190–23211。

原文：[论文页面](https://proceedings.mlr.press/v202/lyle23b.html)、[正式版 PDF](https://proceedings.mlr.press/v202/lyle23b/lyle23b.pdf)。本地：`docs/vendor/papers/lyle2023-plasticity/paper.pdf`。指纹见 [来源清单](../../vendor/paper-sources.md)。

阅读状态：定向核查定义、探针、optimizer 与归一化实验；未复现。主要位置为 §2.2、§3.1、§5.1、§6.2 和 Appendix A–B。

## 问题与测量

作者用辅助回归任务在固定优化预算后的误差定义可塑性，并比较训练检查点与初始化。探针目标由独立随机网络经过非线性变换构造，目标均值还按被测网络的预测进行平移。

这说明探针可以减少某些简单尺度差异，但目标生成规则相同不等于每个 checkpoint 接受逐样本完全相同的目标。原文明确了探针次数和预算，未据此保证所有检查点的教师、replay 输入和 minibatch 顺序全部配对；optimizer moments 是否重置也需要单独核查。

## 方法与结论边界

论文把学习能力变化与损失几何、曲率及优化过程联系起来，也研究归一化和输出表示。它说明可塑性下降不必只有休眠或激活饱和一种解释。

归一化在报告实验中有帮助，但在线 Atari 性能改善是否完全经由可塑性改善产生，仍不能直接确证。休眠率、曲率和最终回报之间的相关变化不能代替独立因果控制。

## 对本项目的用途

在 [下一阶段计划](../blue-print/目标切换与可塑性研究计划.md) 中，将误差初值、下降速度、末值和归一化下降同时报告，避免只看末值或 loss 比值。探针保持任务、数据和 minibatch 配对，并显式区分原 Adam 与新 Adam。

如果简单 LayerNorm 基线已消除学习困难，应报告这一结果。若要将归一化与单元替换结合，还需检查层间耦合，不能假设现有 Linear/ReLU 的回收操作仍然安全。

返回 [论文索引](README.md)。
