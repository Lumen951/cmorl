# Goodfire 阅读卡与 Hopper 生长计划

2026-12-29 · 本次仅整理文献与待确认的开发方案。没有新增代码、仿真评价、梯度更新或外部资产，也没有修改 SPEC-027 的正式验收。

- 新增 [Goodfire 阅读卡](../wiki/papers/goodfire-neurons.md)。区分视觉模型末层的 99%～100%、语言模型的响应方向、逐次弱激活消融与损伤恢复。另列 Anthropic 和足式机器人研究作为方法参照。
- 新增[从激活恢复到 AGN 生长](../wiki/blue-print/hopper-activation-to-agn.md)。第一阶段拟在冻结权重下做功能表与双向激活替换，最多 1,888 局。第二阶段拟做同父 A→A 与 A→B；第三阶段再比较渐进增长和一次性扩容。数字是预算，不是结果。每阶段都须单独确认。
- 在[方向计划](../wiki/blue-print/hopper-update-direction-and-agem.md)、[保持计划](../wiki/blue-print/hopper-925k-retention-plan.md)和[容量草案](../wiki/blue-print/hopper-preference-capacity.md)补入当前顺序。深入的机制解释放在训练对照之后，不要求先跑 B→C 或 A-GEM。
- 文档验证范围：入口与链接、差异格式、候选与评价预算算术。没有运行训练测试或读写权重。
