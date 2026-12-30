# Hopper 旧偏好保护与 EWC 对照

2026-12-29 · 仅修改研究文档。没有运行 EWC、AGN 或新的控制评价，也没有改变规格和训练预算。

- 从 [CMORL 原始问题](../wiki/blue-print/CMORL研究路线.md)的 H2、H3、H5 引出[旧偏好与容量决策](../wiki/blue-print/hopper-preference-capacity.md)。区分实时筛查、闭环复核与配对学习，提出先在副本上检验神经元分组能否预测损伤，再决定是否用于回收或增长。补入 Neuroplastic Expansion 与 Nevo-CRL 的研究边界。
- 扩充 [EWC 阅读卡](../wiki/papers/ewc.md)，澄清没有额外任务 ID 不等于偏好不可区分。记录固定二次代价的对称性、确定性 actor 的 Fisher 定义、旧样本来源、调参和资源配平。现有扰动和真实更新不是 EWC 的实测结果。
- 验证项目：文档入口和本地链接检查、Git 差异格式检查。未修改训练器，不以文档检查代替实验验证。
