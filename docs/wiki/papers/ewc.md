# EWC：固定容量下的权重保护

论文：James Kirkpatrick 等，*Overcoming catastrophic forgetting in neural networks*，PNAS 114(13):3521–3526，2017。DOI：10.1073/pnas.1611835114。

原文：[保存的 arXiv v2 PDF](https://arxiv.org/pdf/1612.00796v2)（2017-01-25）；[PNAS 出版页面](https://doi.org/10.1073/pnas.1611835114)（本轮访问返回 403，未取得版式 PDF）。本地：`docs/vendor/papers/kirkpatrick2017-ewc/paper.pdf`。版本与指纹见 [来源清单](../../vendor/paper-sources.md)。

阅读状态：定向核查方法、permuted MNIST 与 Fisher 重叠实验、作者自述的限制；未复现实验，Atari 附录未逐项核对。

## 问题与方法

论文研究顺序训练多个任务时，网络学会新任务后旧任务表现下降的问题。作者沿用贝叶斯视角：在任务 A 上训练后，把参数后验近似为以最优参数 θ*_A 为均值、以 Fisher 信息矩阵对角元为精度的对角高斯，这一步称为 Laplace 近似。学习新任务 B 时，目标函数在 B 的损失上增加一个二次惩罚：

L(θ) = L_B(θ) + Σ_i (λ / 2) F_i (θ_i − θ*_A,i)²。

Fisher 对角元在任务切换时按上一任务的数据估计；permuted MNIST 中 λ 取 400，Fisher 估计使用 100 个样本。惩罚允许重要权重在新任务上缓慢移动，也允许在 Fisher 接近零的方向上大幅调整。论文同时把这项工作描述为固定资源、计算开销很小的方案。

## 论文支持的发现

在 10 个像素置换的 MNIST 任务上，EWC、普通 SGD、L2 正则和 dropout 正则被放在一起比较。EWC 在完成后续任务后仍能保持较早任务的较高准确率，L2 与普通 SGD 则下降明显；带 dropout 的 SGD 也能保持不错的表现。作者随后测量了不同任务 Fisher 矩阵的重叠程度，发现浅层重叠较小、较深层重叠较大，并据此认为网络在浅层为任务分配了相对独立的权重，在深层共享表示。

任务对差异越大，遗忘越明显；论文用中间区域 8×8 与 26×26 的两种置换幅度展示了这一点。Atari 部分把 EWC 惩罚加到 DQN 上，在若干游戏顺序上观察旧游戏得分的保持。

## 不能直接推出的结论

EWC 不增加网络容量，只改变已有权重的更新速度；论文明确把增加容量或为每个任务单独训练网络列为另一类做法，并说明自己没有采用。因此它不能回答「容量耗尽后继续学习会怎样」这个问题。

作者自己也指出，对角 Fisher 的 Laplace 近似是明显弱点：实验显示网络对某些参数的重要性估计过度自信，扰动实验偏离了预期。这个近似只保护惩罚出现时被估计为重要的方向，任务顺序改变后同一批权重可能需要服务不同组合。

论文比较的是分类任务的有监督损失，任务边界与标签都已知。多目标强化学习中的奖励函数随阶段改变、目标偏好逐步进入，EWC 式惩罚如何定义「上一任务」需要项目自行约定，不能直接从这篇论文得到。

## 后续质疑与任务顺序

2026-12-24 定向检索了后续文献。下列三项已核对摘要及相关段落，其余只核对摘要或实验设定，均未复现；这些论文的本轮 PDF 没有缓存到 `docs/vendor/papers/`。

**累积方式与多任务推导。** Huszár 在 PNAS 2018 的评论中指出，EWC 可以看作 Laplace propagation 的近似，但把推导扩展到两个以上任务时，逐任务累加的二次惩罚与推导不一致，可能重复计算较早任务的数据（[DOI](https://doi.org/10.1073/pnas.1717042115)、[arXiv](https://arxiv.org/abs/1712.03847)）。作者随后回复称该惩罚在实验中有效（[DOI](https://doi.org/10.1073/pnas.1800157115)）。Ritter 等人在 2018 年也写到，EWC 每来一个新任务就追加一项惩罚，这种做法更接近 Laplace propagation，却可能重复计算早期任务，也没有近似出真正的后验（[arXiv](https://arxiv.org/abs/1805.07810)）。

**对角 Fisher 与单点估计。** Zenke 等人的 Synaptic Intelligence 指出，EWC 的重要性是任务结束时在终点参数上离线计算的 Fisher 对角元，而 SI 沿整条学习轨迹在线累计；两者在 permuted MNIST 上表现相近（[arXiv](https://arxiv.org/abs/1703.04200)）。Ritter 等人的在线结构化 Laplace 近似明确把对角 Hessian 当作 EWC 的主要近似误差来源，改用 Kronecker 分解曲率后在 50 个置换的 MNIST 上达到 90% 以上准确率（[arXiv](https://arxiv.org/abs/1805.07810)）。论文也转引了 Lee 等人的结果：在 disjoint MNIST 上，EWC 的测试准确率只有略高于 50%，相当于忘掉第一任务或学不会第二任务。Rotate your Networks 通过旋转参数空间近似对角化 Fisher，显著改善了标准 EWC（[arXiv](https://arxiv.org/abs/1802.02950)）。2026 年的 EWC-DR 进一步分析认为，依赖 Fisher 信息矩阵会让重要性估计出现梯度消失；MAS 等变体则有过度保护无关参数的问题，翻转 logits 计算 Fisher 能同时缓解两者（[arXiv](https://arxiv.org/abs/2603.18596)）。同年 IEWC 指出，经验 Fisher 按每个旧样本的损失梯度大小加权，模型已经拟合好的样本贡献很小，但后续训练仍可能遗忘它们；去掉这种加权后在 ImageNet-R 上比 EWC 高 2.00 个百分点（[arXiv](https://arxiv.org/abs/2611.16039)）。此外，Fisher 的采样批次与实现细节并不统一，不同写法会影响 EWC 的复现结果（[arXiv](https://arxiv.org/abs/2502.11756)）。

**共享输出头与任务身份。** van de Ven 与 Tolias 比较了三种持续学习场景，发现在测试时无法获知任务身份、需要自己区分旧类别的 class-incremental 场景下，包括 EWC 在内的正则化方法失败，需要回放旧经验（[arXiv](https://arxiv.org/abs/1904.07734)）。Lesort 等人在单头与多头设置下对照 EWC 与 EWC-KFAC，得到相同结论：多头时正则化有效，单头时几乎与普通微调一样差，保护权重并不能替代区分不同任务类别的能力（[arXiv](https://arxiv.org/abs/1912.03049)）。

**任务顺序。** 上述累积问题意味着惩罚项本身依赖任务到达顺序。Bell 与 Lawrence 在合成数据、split MNIST 和 CIFAR-10 上重新排列任务，发现仅交换两个任务就会显著改变平均遗忘与准确率；不过他们的实验使用单头微调和 SGD，并未测试 EWC（[arXiv](https://arxiv.org/abs/2205.13323)）。2026 年在运动预测任务上跑遍 24 种任务顺序的实验报告，任务顺序解释了当前任务误差与后向迁移方差的 65% 到 91%，其中 90% 到 99% 的顺序效应来自第一个任务的身份（[arXiv](https://arxiv.org/abs/2611.04309)）。另一项 2026 年工作比较 A→B 与 B→A 两种顺序，发现旧任务的遗忘与两种顺序下旧任务损失的差高度相关，而 EWC 惩罚对遗忘的排序能力在较慢遗忘时明显低于用旧任务梯度和 Hessian 构造的摘要（[arXiv](https://arxiv.org/abs/2611.20087)）。2026 年的 HTCL 也把随机任务顺序带来的高方差作为主要问题，用二阶合并层降低不同顺序之间的波动（[arXiv](https://arxiv.org/abs/2602.02568)）。

在机器人持续学习方面，Continual World 在 20 个操作任务的序列上比较了七种方法，EWC 采用只约束 actor、让 critic 自由适应后，在基线中表现最好（成功率 0.60，遗忘 0.02，前向迁移 −0.17），但仍低于 PackNet 的 0.80；论文同时说明 critic 是否约束、是否清空回放都会改变结论（[arXiv](https://arxiv.org/abs/2105.10919)）。

## 对本项目的用途

EWC 是「固定容量、保护旧权重」这一类方法的起点，与 CBP 和生长网络形成对照。上述质疑意味着它在这里只适合作为次级对照，不适合作为假定有效的强基线。如果后续加入 EWC 分支，需要先确定 Fisher 用哪些旧数据估计、惩罚作用在 actor 还是 critic、是否累积，并保留同样的调参预算。当前 Hopper 的 actor 与 critic 都是共享输出、没有任务身份输入，只有在采样偏好里区分目标，因此 class-incremental 场景的失败风险同样存在；旧目标奖励缺失还使 Fisher 的计算更难定义。

任务顺序也需要作为实验变量记录。SPEC-025 目前固定 H1 forward/energy、H2 energy/low、H3 low/forward，之后接 jump/energy，这只是一个顺序。若要检验顺序稳健性，应另建分支（例如交换 H1 与 H3）并使用相同预算，不能假定当前结果对其他顺序成立。

[2026-12-23 Hopper 可塑性图件记录](../../changelog/2026-12-23-hopper-plasticity-figures.md) 已将当前 Q 发散判断为训练不稳定，而不是可塑性损失。当前没有实现或复现 EWC。

返回 [论文索引](README.md)。
