# 机器人后续学习的 benchmark 选择与本机预算

日期：2026-12-21。类型：研究定位、短时组件测量与开发规模收敛。读者：下一轮开发者与实验复核者。

## 本次完成

- 新增[机器人前向迁移与预算蓝图](../wiki/blue-print/robotics-forward-transfer-benchmark.md)，将问题收敛为长期历史后的后续学习与旧能力保持；强可塑性丧失不是前置条件。
- 以 CORE3 MO-Hopper 为近期多目标主实验，Ant 摩擦为长期验证，Continual World 的短序列与 CW20 为后续外部机器人检验；原 CW20 单目标协议与项目多目标扩展分别报告。
- 登记 Sutton 的 RISEx 2026 和 Amii 2025 官方演讲入口，解释“机器人幼儿园”涉及自身经验、长期学习、身体互动与耐试错硬件；未将愿景写成现成算法结果或 benchmark。
- 补充 Continual World（NeurIPS 2021）及 Disentangling Transfer／ClonEx-SAC（NeurIPS 2022），并关联此前 RMA、四足持续学习、摩擦建模和近期 MORL 文献。部分全文访问失败，仅使用正式来源可检索片段，不列未经核实的性能排名。
- 核对机器为 Apple M5、10 CPU 核、24 GiB 统一内存、MPS 可用；当前磁盘剩余约 85 GiB，旧的 170 多 GiB 记录不再用于规划。
- 在 `runs/local-throughput-20261221/` 保存自编有界组件测速脚本与 JSON。无渲染的仿真约为 Ant 13.2k、Hopper 29.5k 控制步／秒；随机数据的双 critic、延迟 actor 和五模型代理在 CPU 上约 264（2×256）／87（4×512）迭代／秒，MPS 对应约 83／53。
- 由组件测量暂以 40～150 环境步／秒作容量规划，明确不是端到端吞吐。3.5M 单开发种子候选在额外 20%～50% 余量假设下约 8～36 小时；30M 完整候选约 3～13 天。UTD、偏好模型、评价与长期稳定吞吐均待实际训练器复测。
- 同步 wiki、vendor 和 changelog 索引，以及后续学习／多摩擦蓝图的当前开发指针。未改动原实验数据与训练实现。

## 验证与限制

短时组件测量正常结束，原始 JSON 的 `errors` 为空；这是计时脚本执行成功，不是 CORE3 训练正确性或可学性验收。没有保存学习权重、replay 或启动长期训练。测速脚本位于忽略的运行目录，不作为正式训练入口。

`uv run --locked python scripts/check_docs.py` 通过：109 份原创文档，AGENTS.md／CLAUDE.md 一致，入口 78 行；`git diff --check` 通过。本轮仅维护文档和临时测速产物；没有新增依赖、移植外部 benchmark、停止已有查看器、提交 Git 或对外发布。
