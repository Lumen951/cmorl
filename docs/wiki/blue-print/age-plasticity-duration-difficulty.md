# 年龄效应为何没有出现：训练时长、任务难度与迁移的文献线索

日期：2026-12-20。状态：定向检索笔记，不是系统性文献综述，也不是本项目实验结果；没有据此修改代码或启动训练。服务问题是 [SPEC-022](../../specs/022-multitask-ftn-age-patch.md) 探索中没有观察到年老更难适应，下一步如何设计 [SPEC-023](../../specs/023-age-axis-extension-diagnosis.md) 的年龄轴延长诊断。

## 检索范围与证据层级

本地已有原文通过 `pdftotext -layout` 核对了相关段落：Dohare 等 2024（Nature）、Lyle 等 2023（ICML）、Lyle 等 2024／2025（Disentangling 预印本）以及原有阅读卡 [capacity-loss](../papers/capacity-loss.md)、[understanding-plasticity](../papers/understanding-plasticity.md)、[disentangling](../papers/disentangling.md)。DASH、Abbas、Nikishin 与 on-policy 研究只核对了检索摘要或页面摘要，未在本轮逐项核对全文数字；正式引用前应回到原文。论文判断不能直接替代本项目的受控实验。

## 主要发现与对本项目的含义

| 文献 | 报告了什么 | 与本项目问题的关系 |
| --- | --- | --- |
| [Dohare 等 2024, Nature](https://www.nature.com/articles/s41586-024-07711-7)（本地 `docs/vendor/papers/dohare2024-cbp/paper.pdf`） | 持续 ImageNet 在约第 2,000 个任务时已失去大部分可塑性；作者明确写道“实验必须跑得足够长以暴露长期可塑性下降”，并且“可塑性下降在任务很多时往往严重，在任务数量很少时可能完全不出现”。RL 中探索的也是长期非平稳训练（如 Ant 的摩擦变化实验）。 | 我们目前只用 6 个循环、24,000 次更新、单一固定库循环，任务数量和更新量都远离论文报告的长程区间；延长循环是必要诊断，但也不能只靠步数复制论文的“多任务”条件。 |
| [Lyle 等 2023, ICML](https://proceedings.mlr.press/v202/lyle23b.html)（本地 `docs/vendor/papers/lyle2023-plasticity/paper.pdf`） | 图 4 把可塑性下降描述为“在新目标上训练进展变慢，而不是更高的平台”；第 6.1 节指出过参数化网络在足够简单的任务上可塑性下降可能不是性能限制，并提醒许多相对较小的基准环境中它未必是瓶颈。 | 我们的新目标测试曲线确实存在“很快接近零、末值波动”的现象；只看末值或 20,000 步平台会掩盖斜率差异，宽 512 网络和小固定库也可能让不同年龄都足够快地完成新目标。诊断需要看学习速度、Q 误差收敛和年龄 0 参照，而不是只看末步。 |
| [Lyle 等 2022, ICLR（Capacity loss）](https://arxiv.org/abs/2204.09560)（阅读卡见 [capacity-loss](../papers/capacity-loss.md)） | 在有限优化预算内拟合新函数来测能力；可塑性取决于给定优化过程和预算，不能只看参数数目。 | 适应预算 `B` 本身就是测量定义的一部分。`B=20,000` 可能把年龄差量压缩到可达到范围内；新规格应冻结主预算，并在开发种子上做预算敏感性诊断，而不是事后挑预算。 |
| [Lyle 等 2024／2025, Disentangling](https://proceedings.mlr.press/v274/lyle25a.html)（本地 `docs/vendor/papers/lyle2024-disentangling/paper.pdf`） | 第 3.1 节列出两类会诱导可塑性下降的问题性质：回归目标均值幅度和分布漂移的平滑程度；更剧烈的分布变化导致更严重的下降，并指出多种机制相互独立。 | 固定 896 条转移、循环重复同一批数据产生的漂移可能过于平滑；目标尺度与分布变化是否足以产生可塑性压力，需要和“历史长度”分开检查。新规格先不改库和损失，只把这一限制写入解释边界。 |
| [Abbas 等 2023, CoLLAs](https://proceedings.mlr.press/v232/abbas23a.html) | 在 Atari 游戏序列上，值函数深度 RL 智能体随训练序列出现学习能力下降；问题与跨任务/环境变化的历史有关。 | 支撑“需要足够长的非平稳任务序列”这一方向；也提醒我们单个奖励目标 + 固定库循环不等于多任务序列的全部压力。 |
| [Nikishin 等 2022, ICML（Primacy bias）](https://proceedings.mlr.press/v162/nikishin22a.html) | 长训练与较高更新/数据比可能使网络依赖早期经验，重置部分层可缓解；说明长更新历史本身会产生优化偏差。 | 我们的历史是在同一小库上反复更新，可能先出现数据记忆与干扰，而不是典型“年龄导致可塑性下降”；旧任务平台判据和权重/优化器状态诊断有助于区分。 |
| [NeurIPS 2024 on-policy 可塑性研究](https://proceedings.neurips.cc/paper_files/paper/2024/file/ce7984e36d58659211a8dc7d5457cd6f-Paper-Conference.pdf) | 检索摘要报告：warm-start 在 permute／window 分布变化下通常劣于重置，但在扩展任务集合的 `expand` 条件下可出现正迁移；再生方法能缓解。 | 我们的测试是在已有四旧目标之外加入 water，属于“扩展目标集合”。如果较老网络在旧任务上更好，正迁移可能抵消年龄导致的下降；这为旧任务熟练度与适应指标正相关提供了解释线索，但摘要级结论需回原文确认。 |
| [DASH, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4c5ce1fc8895076f49935951a630be5c-Abstract-Conference.html) | 即使数据分布平稳，warm-start 也可能因记忆噪声而损失可塑性，方向感知收缩可缓解。 | 固定库反复采样时“记忆小库噪声”是一个可能机制；但如果本轮延长到很多循环仍未见下降，就说明当前 Q 目标与优化设置可能没有触发这一机制，或旧任务熟练度仍是主导。 |
| [Lyle 2025 博客综述](https://clarelyle.com/posts/2025-09-06-plasticity-survey.html) | 观点性综述强调可塑性下降需要两个条件：之后确实需要新可塑性，以及学习问题本身有一定“不友好”（非平稳、梯度尖峰或条件数问题）；小而易过拟合数据上的过度训练也会诱发临界期样效应。 | 为“单纯增加步数不一定产生年龄效应”提供概念支持；诊断规格应同时检查旧任务是否平台、任务是否存在足够变化，以及年龄 0 与其他预算下的表现。 |

## 对 SPEC-023 设计的具体启示

1. **先确认旧任务是否真正巩固，再谈年龄。** 现有第 6 循环旧任务纯目标平均 regret 仍约 2.3，且非单调；SPEC-023 先用只读旧任务指标的历史扫描确定平台循环，并在平台内比较年龄，避免把“旧任务还在变好”误读为“年龄没有影响”。
2. **把“预算太宽/任务太易”做成诊断项，而不是结论。** 加入年龄 0 随机起点参照、开发种子的 `B` 扫描、Q 误差平台检查和学习曲线斜率／后段窗口指标；主预算仍保持 `B=20,000`，禁止从扫描中事后挑结果。
3. **为正向迁移混杂留出明确报告。** 同时报告每个年龄切换前旧任务指标、平台内年龄差和种子内相关性；如果旧任务平台化后年龄差仍不存在，再讨论任务难度或需要更大分布变化，而不是先把旧任务差异归因于年龄。
4. **若延长到 48 循环仍不平台，停止加步数。** 此时问题不在年龄轴长度，而在固定库循环没有让旧能力稳定；后续应另立规格改变数据覆盖／在线历史或任务结构，不能把同一固定库无限重复当成持续学习证据。
5. **文献只提供候选解释。** 项目目前没有本地复现这些论文实验；任何“任务太简单”或“需要数千任务”的判断都要由 SPEC-023 的旧任务平台、预算扫描和确认批次检验。

## 来源清单

- Dohare, S. 等. *Loss of plasticity in deep continual learning*. Nature 632, 768–774 (2024). <https://www.nature.com/articles/s41586-024-07711-7>；本地 `docs/vendor/papers/dohare2024-cbp/paper.pdf`。
- Lyle, C. 等. *Understanding Plasticity in Neural Networks*. ICML 2023, PMLR 202:23190–23211. <https://proceedings.mlr.press/v202/lyle23b.html>；本地 `docs/vendor/papers/lyle2023-plasticity/paper.pdf`。
- Lyle, C. 等. *Understanding and Preventing Capacity Loss in Reinforcement Learning*. ICLR 2022. <https://arxiv.org/abs/2204.09560>；阅读卡 [capacity-loss](../papers/capacity-loss.md)。
- Lyle, C. 等. *Disentangling the Causes of Plasticity Loss in Neural Networks*. CoLLAs 2025, PMLR 274:750–783. <https://proceedings.mlr.press/v274/lyle25a.html>；本地 `docs/vendor/papers/lyle2024-disentangling/paper.pdf`。
- Abbas, Z. 等. *Loss of Plasticity in Continual Deep Reinforcement Learning*. CoLLAs 2023. <https://proceedings.mlr.press/v232/abbas23a.html>。
- Nikishin, E. 等. *The Primacy Bias in Deep Reinforcement Learning*. ICML 2022. <https://proceedings.mlr.press/v162/nikishin22a.html>。
- *A Study of Plasticity Loss in On-Policy Deep Reinforcement Learning*. NeurIPS 2024. <https://proceedings.neurips.cc/paper_files/paper/2024/file/ce7984e36d58659211a8dc7d5457cd6f-Paper-Conference.pdf>。
- Shin, B. 等. *DASH: Warm-Starting Neural Network Training in Stationary Settings without Loss of Plasticity*. NeurIPS 2024. <https://proceedings.neurips.cc/paper_files/paper/2024/hash/4c5ce1fc8895076f49935951a630be5c-Abstract-Conference.html>。
- Lyle, C. *The state of plasticity in 2025*. <https://clarelyle.com/posts/2025-09-06-plasticity-survey.html>。

返回 [研究知识库](../README.md) 与 [SPEC-023](../../specs/023-age-axis-extension-diagnosis.md)。
