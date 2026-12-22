# Sutton 演讲、OpenAI Voyager 与 Hopper 开发讨论

日期：2026-12-22。类型：文献／发布材料阅读与研究计划细化。读者：后续研究与开发接手者。

## 完成内容

- 新增[Sutton 机器人幼儿园阅读卡](../wiki/papers/sutton-robot-kindergarten.md)，根据官方 keynote 可检索摘要解释在线试错、触觉、机载计算和长期学习。明确这是一份演讲材料，未取得同名完整论文或逐字稿。
- 新增[OpenAI Voyager 与 GPT 能力核对](../wiki/papers/openai-voyager-continual-learning.md)。按 2026-12-22 快照区分 GPT-6.3 Astra 的通用发布、GPT-Ada 的选定合作方访问与 Voyager 计划，记录官方机器人反馈／模拟尝试示例，不把它们等同于已经证明无遗忘或参数可塑性不下降。
- 区分长时间执行、上下文学习、外部记忆、动作搜索和在线参数更新；“本轮没有取得证据”不写成“模型肯定不具备”。没有接入外部模型或提交项目数据。
- 扩展[Hopper 后续学习计划第 8 节](../wiki/blue-print/cmorL-subsequent-learning.md)：解释同一网络的三阶段 1.5M 历史、共同快照分叉、三方法各 500k、另加从头参照，合计 3.5M 候选；说明补全、未来奖励屏蔽、双 critic 干预和评价。
- 根据现有预览页的奖励说明，强调 jump／low、forward／backward 的信号关联仍需回固定源码验收，不能将未提供的目标标签直接叫作独立的新奖励知识。后续行为与未知奖励函数分开研究。
- 明确开发顺序：环境验收、训练链路、Avalanche 生命周期、有界检查、单开发种子，再按证据扩展。没有启动训练或改变旧实验。
- 更新 wiki、阅读卡与 changelog 索引；新增材料不混入原八篇离线论文。

## 访问与执行限制

公开网页的直接抓取失败。浏览器备用通道因缺少要求的 Chrome 可执行文件而未启动，没有安装浏览器或改变全局配置。本轮资料来自官方来源的可检索片段，未声称全文精读、模型实测或 benchmark 复现。

本轮只维护文档；没有修改训练实现、新增依赖、启动长程作业、删除历史数据、提交 Git 或对外发布。

检查入口为 `uv run --locked python scripts/check_docs.py` 和 `git diff --check`；结果在交付时报告。
