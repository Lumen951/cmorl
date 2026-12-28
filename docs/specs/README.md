# 开发规格

| 规格 | 状态 | 验收范围 |
| --- | --- | --- |
| [SPEC-001：诊断基础](001-diagnostic-foundation.md) | 已实现基础版本 | 掩码、序列、诊断树、精确参照、smoke |
| [SPEC-002：实验协议](002-experiment-protocol.md) | 待实施设计 | 塑性探针、遗忘矩阵、强基线与预算公平性 |
| [SPEC-003：uv 与 Avalanche](003-uv-avalanche.md) | 已接入，验证见变更记录 | 入口一致性、uv 锁定环境、持续奖励回归 |
| [SPEC-004：CORE3 神经元再生](004-core3-neuron-recycling.md) | 第一阶段已确认；在线小树诊断已实现 | CORE3 + ReDo/CBP、四环境分步接入；正式复现待完成 |
| [SPEC-005：GitHub 提交与研发计划](005-open-source-workflow.md) | 本地 Git 已初始化，发布待实施；D1 由 SPEC-006 增量实现 | 公开内容、产物外置、首次上传步骤与协作检查 |
| [SPEC-006：实验记录与本地查看](006-experiment-tracking.md) | 已实现记录器、图表与 FTN 短时接入 | TOML、CSV/JSONL、TensorBoard、阶段 checkpoint、旧 JSON 导出 |
| [SPEC-007：训练设备适配](007-device-execution.md) | CPU/MPS 已实测，CUDA 待实机验证 | 显式设备、动态头/回收切片、RNG/checkpoint、真实参数设备记录 |
| [SPEC-008：FTN 分层诊断与 Avalanche 评价](008-ftn-diagnostics.md) | 已接入，测量结果见变更记录 | 密集固定偏好、Q/梯度/补全审计、真实 Avalanche 评价与隔离拟合分支 |
| [SPEC-009：FTN 行为与更新偏好的覆盖控制](009-ftn-coverage-control.md) | 有界实验协议；运行结果见变更记录 | 同起点、两份轨迹、四组固定流，分别控制经验与更新偏好 |
| [SPEC-010：固定结构目标切换年龄探针](010-fixed-structure-age-probe.md) | 已实现有界开发诊断；单种子结果不构成结论 | 同一新目标、固定数据与预算下比较训练年龄 |
| [SPEC-011：FTN 阶段边界的可塑性测量](011-ftn-boundary-plasticity.md) | 开发诊断 | 固定偏好长度、零输出起点、长拟合、特征谱和复用 |
| [SPEC-012：定位拟合退化并延长 FTN 训练](012-ftn-attribution.md) | 开发对照 | 分组重置 Adam、配对输出头、预测增量和三种续训日程 |
| [SPEC-013：控制 Adam 二阶矩置换后的更新幅度](013-ftn-adam-norm-control.md) | 两批各 90 次拟合完成 | [权重与偏置拆分结果](../changelog/2026-12-14-ftn-adam-split.md)、合并对照和第 2 步重放 |
| [SPEC-014：回收事件与参数／状态机制拆分](014-ftn-recycling-mechanism.md) | 事件审计与单次事件四组诊断完成 | 逐索引复选间隔、全部旧任务保持、固定合法 TD 标签；小面板过拟合，不作长期收益归因 |
| [SPEC-015：FTN-7 上 CBP-style 成熟期对照](015-ftn-cbp-maturity.md) | 15 组完成；成熟期越长越差 | `maturity` 五档 × 三种子；实际替换量、恢复期占比、当前任务学习与旧任务保持 |
| [SPEC-016：更短成熟期与效用 EMA 年龄校正](016-ftn-cbp-short-maturity-age-correction.md) | 在线对照进行中 | `maturity=0/5/10` 与 `maturity=20/100` 加年龄校正；各三种子 |
| [SPEC-018：按诊断标签选择参数／状态刷新](018-cause-conditioned-refresh.md) | 144 条有界曲线完成，未显示路由优势 | 六臂、逐层隔离、数量匹配的随机路由；标签分布及下一轮条件见结果记录 |
| [SPEC-019：CBP 功能成熟门槛与 Adam 状态切换](019-cbp-adam-maturity-gate.md) | 代码与文档已整合；18 组短程 pilot 记录见原分支来源 | 出边／Adam 门槛、保留矩开关、流式记录与自然剂量 pilot；原 pilot 产物不在本工作区 |
| [SPEC-020：CBP 预算、资格、选择与操作的分离对照](020-cbp-decoupled-refresh.md) | 分离接口已实现；阶段 A／B 有界配对诊断完成，未确认方法收益 | 预算来源与缺口、资格过滤、选择信息和参数／状态操作的四步拆分及配对诊断 |
| [SPEC-021：真实未见目标的年龄对照与旧能力保持](021-real-target-age-retention.md) | 初稿设计保留；主实验已按 SPEC-022 实现并完成校准与三种子探索 | 保留分叉、初始函数控制、统计与验收约束；当前执行记录见 SPEC-022 |
| [SPEC-022：多任务历史与 FTN 持续序列修订](022-multitask-ftn-age-patch.md) | 已实现并完成开发校准与三种子探索；CBP、minerals 与 B 线未启动 | 四旧目标循环、同相位年龄取样、water 主测试、全部旧任务与组合评价；后续 FTN 自然日程 |
| [SPEC-023：延长多任务历史年龄轴与年龄信号诊断（草案）](023-age-axis-extension-diagnosis.md) | 种子 101／102 的 24 循环扫描及 seed 101 的 120 循环历史与年龄适应完成；确认批次未完成 | 固定任务流的年龄轴与适应预算诊断；不可代替新增奖励任务的非平稳压力实验 |
| [SPEC-024：CMORL 非平稳奖励序列与可塑性压力实验（草案）](024-cmorl-nonstationary-plasticity-stress.md) | 研究规格草案；未实现、未启动正式实验 | 静止重复、奖励版本变化、目标扩张、旧任务保持与 CBP 恢复／预防验证 |
| [SPEC-025：Hopper 多目标持续学习的开发与试验关卡](025-hopper-continual-learning-pilot.md) | 已有训练器，seed 101 无刷新 1.5M 历史已完成 | Avalanche 在线调度、CBP 范围与成熟期校准、完整方法对照仍待验收 |
| [SPEC-026：用 Hopper 快照预测后续学习](026-hopper-plasticity-diagnosis.md) | 开发草案；已完成[同策略估值与 Q1 短拟合](../changelog/2026-12-24-hopper-snapshot-diagnosis.md)、[动作排序与复用剖面](../changelog/2026-12-24-hopper-action-ranking.md)、[阶段 0 critic 重拟合、干净协议与阶段 1 校准](../changelog/2026-12-24-hopper-phase0-phase1.md)、[阶段 2 H2／H3 配对比较](../changelog/2026-12-24-hopper-phase2-age-comparison.md) | 离线重拟合已消除终止高估并恢复 H3 Q1 排序，但 H2／Q2 未全部通过；阶段 1 50k 通过冻结门槛；阶段 2 两条分支都过门槛，seed 101 的 50k 窗口未观察到 H3 学习更慢；已完成从 1.5M 到 3.0M 的同相位续训与 50k 分支（见[3M 结果记录](../changelog/2026-12-24-hopper-age3m-results.md)），3.0M 分支学习更慢但起点不同；已完成 seed 102 同相位 3M 复现（见[seed 102 结果记录](../changelog/2026-12-26-hopper-s102-results.md)），3.0M 的 AUC 与末点仍更低但首次达标时间未复现；学习率／Adam 与 CBP 尚未启动 |
| [SPEC-027：MuJoCo 技能调用与新目标学习](027-mujoco-skill-reuse.md) | Phase 0 与 [Phase 1 完整评价](../changelog/2026-12-27-hopper-skill-reuse-p1.md)已完成，主比较仅覆盖近静止档。[Phase 2A 两条社区基线](../changelog/2026-12-27-hopper-v5-phase2a-results.md)各完成 1M，仅 TD3 末点作为开发参照 | [基线参数](../wiki/mujoco-baselines.md)与[跨窗口交接](../runbook/hopper-skill-reuse.md)。[Phase 2B 完整校准](../changelog/2026-12-27-hopper-phase2b-results.md)完成但未通过，仅专家 A 稳定达标；2C～4 未启动 |

SPEC-017 留给已准备的 Avalanche patch。

2026-12-17 已确认下一轮 CBP 研究方向，接手见 [研究交接](../wiki/blue-print/cbp-decoupled-refresh-handoff.md)。SPEC-019 的默认关闭门槛、保留矩开关与流式记录已从固定提交整合到本工作区，原始短程 pilot 产物仍只记录在原分支环境；SPEC-020 的预算、资格、选择与操作分离已实现，并完成 [有界配对诊断](../changelog/2026-12-17-spec020-decoupled-probe.md)，结果未确认方法收益；不改写 SPEC-018／019 的已完成协议。

2026-12-20 SPEC-022 实现并完成开发种子校准与三种子探索，见[实施记录](../changelog/2026-12-20-multitask-ftn-implementation.md)。探索中没有观察到年老更难学习，`retain` 的 regret AUC 与 Q 误差 AUC 随循环略降，`reset_optimizer` 相对更差；结果只覆盖固定全路径数据与部分旧能力，CBP、minerals 复测、在线历史与自然日程仍未启动。针对该结果起草了 [SPEC-023](023-age-axis-extension-diagnosis.md)，计划延长循环历史、确认旧任务平台并诊断适应预算与任务难度；其扫描和长程开发产物现已存在，状态见规格执行记录；文献线索见[检索笔记](../wiki/blue-print/age-plasticity-duration-difficulty.md)。下一阶段的新奖励流按 [SPEC-024 草案](024-cmorl-nonstationary-plasticity-stress.md)准备，不默认继续增加固定循环。

研究构思在 [wiki](../wiki/README.md)，正式实现边界在本目录。后续 feature / patch / sunset 按 [研发约定](../runbook/README.md) 管理；不将未验证的研究方向标为已接受的算法结果。
