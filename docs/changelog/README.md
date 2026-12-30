# 变更时间线

记录实际完成内容、验证与限制；研究假设不是实验结果。

- [2026-12-30 · Hopper 生长机制的离线反事实](2026-12-30-hopper-mechanism.md) 固定状态干预显示，第 4 次更新先由输出中点位移和 tanh 饱和压扁 A/B 区分；第 10 次 raw 差仍在但实际动作差剩 0.03～0.05，后期 raw 差本身缩小并旋转。新增路径主要产生 A/B 同向偏移，没有单独保护旧偏好。

- [2026-12-30 · Hopper 生长末点与九档偏好](2026-12-30-hopper-growth-results.md) 两组各 500k 完成。固定 AB、一次性增宽和 AGN 均为 A 0/32、B 32/32。AGN 两端速度只差 0.049 m/s，学习 B 期间两次从全胜跌到全败。

- [2026-12-30 · Hopper 生长与前十次更新](2026-12-30-hopper-growth.md) 冻结旧块、逐次更新、参数回退和早期九档偏好。

- [2026-12-30 · Hopper AA 与 AB 结果和曲线](2026-12-30-hopper-switch-results.md) 100 万训练步与 2,816 局评价已完成。AA 始终保住 A，AB 从 200k 起连续 13 次通过 B，但 A 到末点仍为 0/32。附前十次更新的动作变化和早期急跌分析。

- [2026-12-30 · Hopper 固定宽度 AA 与 AB 启动](2026-12-30-hopper-switch-start.md) 从 A 专家分别继续 A 和切换到 B，记录旧技能损伤、动作敏感性与性能突降。附前 100k 的观察及复算入口，未启动增长训练。

- [2026-12-30 · Hopper 第二层 8 单元优势的离线补充分析](2026-12-30-hopper-activation-prefix-analysis.md) 零环境步分析显示，前 8 个单元的固定状态动作位移约为全量 R 的 0.71 倍，32 单元因丢掉其余单元的负向抵消而过冲到 1.21 倍；闭环中 32 单元失去 8 单元修复的 19 局。

- [2026-12-29 · Hopper 激活功能地图与 C 调用替换结果](2026-12-29-hopper-activation-recovery.md) 第一阶段 I1／I2 零训练完成，57 组、1,824 局、561,991 个评价控制步。主比较第二层 32 单元正向救回 11／32、反向使 R 32 局全失败；主组未过 C 门槛，等动作幅度对照因系数超出 [0,1] 无法匹配。探索性 8 单元正向通过门槛。

- [2026-12-29 · Goodfire 阅读卡与 Hopper 生长计划](2026-12-29-hopper-activation-to-agn.md) 新增激活恢复、A→B 与 AGN 对照的分阶段草案。仅文档，未批准执行。

- [2026-12-29 · Hopper 旧偏好保护与 EWC 对照](2026-12-29-hopper-preference-capacity.md) 补充神经元保留、更新、回收与增长的判断依据，区分 EWC 的方法限制和未验证的训练效果。仅文档。

- [2026-12-29 · Hopper 真实更新方向诊断结果](2026-12-29-hopper-update-audit-results.md) 完成 1M 重跑与 10,000 次更新审计，四处副本重放零差；附四张曲线图与四张数据表。平均参考冲突 16.7%、投影保留 99.93%，四处位置均未触发；单步方向敏感性出现在 925010／950010，但无单一请求份额独立致损证据，原版 A-GEM 平均约束意义有限。

- [2026-12-29 · Hopper 真实更新方向诊断入口](2026-12-29-hopper-update-audit-entry.md) 新增独立记录器、完整状态快照、副本重放与八候选单步对照，合成测试全部通过；1M 训练与评价后已完成，结果见上一条。

- [2026-12-29 · Hopper 925k 更新方向与旧技能损伤](2026-12-29-hopper-direction-pairs.md) 复算 16 对等距扰动，8 对只有一侧联合达标。补充 A-GEM 证据和真实更新实验方案，未新增训练或评价。

- [2026-12-29 · Hopper 冻结扩容与训练稳定性复核](2026-12-29-hopper-frozen-expansion.md) 改变新分支后，47,822 条旧输入的动作均未改变。原训练 60 个时点只在 925k 联合达标。

- [2026-12-28：Hopper 925k R1b 偏好调用诊断](2026-12-28-hopper-925k-r1b.md) 冻结权重只改整局偏好。1M 的 C 换混合输入后 32/32 且降高成立，B 在任何试过的输入下都未回到 2 m/s，共 3,424 局、零更新。

- [2026-12-28：Hopper R1b 与旧技能损伤的实验设计](../wiki/blue-print/hopper-925k-retrieval-and-damage.md) 区分调用恢复、控制失稳和任务干扰。R1b 已执行，其余实验仍待确认。

- [2026-12-28：Hopper 925k 冻结策略对照与图表](2026-12-28-hopper-925k-r1a.md) R1a 已完成 35 组、3,360 局。仅改变第一隐藏层就能让 C 全部因角度超限终止，正反向动作差的大小不足以预测结果。

- [2026-12-28：Hopper 925k 参数扰动与保持诊断](2026-12-28-hopper-925k-probe.md) 2,496 局只读评价显示 C 对等距正反扰动反应不同；附文献与下一窗口交接，不把快照连线当训练轨迹。

- [2026-12-28：Phase 2B 完整曲线、快照动画与估值复核](2026-12-28-hopper-phase2b-visual-diagnosis.md) 七个共享快照重放，复现 336 局估值检查；部分 Q 超出理论上界，修正高估首次出现与梯度裁剪的表述，并记录 CBP 原文代码与后续提案。

- [2026-12-27：Hopper Phase 2B 完整验收与失稳分析](2026-12-27-hopper-phase2b-results.md) 共享策略 1.5M 完成但末点未通过；925k 曾同时达标，随后 Q 高估与控制失稳共同恶化。Phase 2B 未通过，2C 未启动。
- [2026-12-27：Hopper Phase 2B 专家验收](2026-12-27-hopper-phase2b-experts.md) 四位专家各完成 500k，仅 A 稳定通过。B 末点 23／32，C 和 J 均为零。
- [2026-12-27：Hopper Phase 2B 开发协议](2026-12-27-hopper-phase2b-protocol.md) 记录先导试验成本、跳跃误计修复与末段保持标准。

- [2026-12-27：NeurIPS 2027 目标与 CCF-A 持续学习调研](2026-12-27-neurips-2027-research.md) 记录投稿优先级与近期正式论文，不新增训练。

- [2026-12-27：Hopper 配置核对、提前停止边界与 MuJoCo 动画](2026-12-27-hopper-config-and-preview.md) 核对实际学习率、熵系数与 replay 时钟，已生成最佳／末点的并排动画，未追加训练。
- [2026-12-27：SAC 曲线、配对高度轨迹与多目标后续安排](2026-12-27-hopper-sac-figures-and-next-plan.md) 新增三组图件与四局只读重放，未追加训练。
- [2026-12-27：Hopper-v5 Phase 2A 完整对比](2026-12-27-hopper-v5-phase2a-results.md) 两条基线各完成 1M。末点 TD3 有 32／32 局健康前进，SAC 有 14／32。仅采用 TD3 末点作为标准环境的开发参照。
- [2026-12-27：Hopper-v5 Phase 2A 的 100k 检查与 SAC 末点](2026-12-27-hopper-v5-phase2a-100k.md) 两条基线均通过 100k 查错检查。
- [2026-12-27：Hopper-v5 Phase 2A 社区参数与双进程准备](2026-12-27-hopper-phase2a.md)

- [2026-12-27：Hopper 技能调用 Phase 1 结果](2026-12-27-hopper-skill-reuse-p1.md) 两个种子在 1.5M 和 3M 都只覆盖近静止档，下一步先校准运动。
- [2026-12-26：MuJoCo 基线、分阶段计划与冻结快照评价](2026-12-26-mujoco-skill-reuse.md) 已完成 12 个父快照预检。
- [2026-12-26：Hopper 冻结策略迁移与触地复查](2026-12-26-hopper-v5-transfer.md)
- [2026-12-26：Hopper seed 102 同相位年龄复现结果](2026-12-26-hopper-s102-results.md)
- [2026-12-26：Hopper seed 102 同相位年龄复现启动](2026-12-26-hopper-s102-replication-plan.md)
- [2026-12-24：Hopper 同相位 3M 年龄扩展结果](2026-12-24-hopper-age3m-results.md)
- [2026-12-24：Hopper 阶段 2 后同相位 3M 年龄扩展启动](2026-12-24-hopper-age3m-plan.md)
- [2026-12-24：Hopper 阶段 2 H2／H3 干净协议 50k 年龄比较](2026-12-24-hopper-phase2-age-comparison.md)
- [2026-12-24：Hopper 阶段 0 critic 重拟合、干净协议与阶段 1 校准](2026-12-24-hopper-phase0-phase1.md)
- [2026-12-24：Hopper 首动作排序、行为复用剖面与短探针复核](2026-12-24-hopper-action-ranking.md)
- [2026-12-24：Hopper 从零 energy/low 完成与 H2／H3 energy_jump 短分支](2026-12-24-hopper-branch-results.md)
- [2026-12-24：Hopper 从零与接续训练的阶段对比、六篇论文和 SPEC-026 验证计划](2026-12-24-hopper-diagnosis-plan.md)
- [2026-12-24：Hopper D3 同策略估值复核、快照短拟合与步幅敏感性](2026-12-24-hopper-snapshot-diagnosis.md)
- [2026-12-24：神经科学启发补记与 Hopper 保持指标设计](2026-12-24-neurogenesis-inspiration.md)
- [2026-12-24：Hopper 1.5M 多阶段历史启动与 EWC 质疑补记](2026-12-24-hopper-d3-history.md)
- [2026-12-23：补入 EWC 与生长网络论文](2026-12-23-paper-caching-ewc-growing.md)
- [2026-12-23：Hopper 稳定性对照的图件与可塑性损失判断](2026-12-23-hopper-plasticity-figures.md)
- [2026-12-22：Hopper D2 训练稳定性对照（第一轮结果与第二轮启动）](2026-12-22-hopper-d2-stability-controls.md)
- [2026-12-22：Hopper D2 jump／energy 未学会的诊断与 500k 延长曲线](2026-12-22-hopper-d2-jump-diagnosis.md)
- [2026-12-22：MO-Hopper 连续控制训练器与 D1／D2 开发运行](2026-12-22-hopper-continuous-trainer.md)
- [2026-12-22：MO-Hopper 包装（D0）与实时查看基础设施](2026-12-22-hopper-wrapper-viewer.md)
- [2026-12-22：Hopper CBP 位置、效用记忆与成熟期校准计划](2026-12-22-hopper-cbp-calibration-plan.md)
- [2026-12-22：SPEC-025 Hopper 持续学习配置与初步测试计划](2026-12-22-hopper-pilot-plan.md)
- [2026-12-22：Sutton 演讲、OpenAI Voyager 与 Hopper 开发讨论](2026-12-22-sutton-voyager-hopper-plan.md)
- [2026-12-21：机器人前向迁移 benchmark、Sutton 愿景与 M5 本地预算](2026-12-21-robotics-benchmark-budget.md)
- [2026-12-21：后续学习收益与强可塑性退化分开研究](2026-12-21-subsequent-learning-plan.md)
- [2026-12-21：多摩擦四足控制、Sim-to-Real 与 Avalanche 训练规划](2026-12-21-robot-friction-continual-morl.md)
- [2026-12-21：CORE3 任务通俗说明与当前计划入口同步](2026-12-21-core3-task-explanation.md)
- [2026-12-21：CORE3 四环境长期可塑性研究优先级](2026-12-21-core3-long-horizon-plan.md)
- [2026-12-21：SPEC-024 CMORL 非平稳奖励压力实验草案](2026-12-21-cmorL-plasticity-stress-plan.md)
- [2026-12-21：SPEC-023 更长循环配置实现与 P1 历史扫描](2026-12-21-age-axis-extension-implementation.md)
- [2026-12-20：延长历史年龄轴的诊断规格草案与文献检索](2026-12-20-age-axis-diagnosis-plan.md)
- [2026-12-20：SPEC-022 多任务年龄探针实现、开发校准与三种子探索](2026-12-20-multitask-ftn-implementation.md)
- [2026-12-20：多任务年龄主实验与 FTN 自然序列计划](2026-12-20-multitask-ftn-plan.md)
- [2026-12-19：真实未见目标年龄实验的开发计划](2026-12-19-age-retention-plan.md)
- [2026-12-19：SPEC-020 现有产物的变化点与逐任务比对](2026-12-19-spec020-dynamics-analysis.md)
- [2026-12-17：SPEC-020 分离接口与有界配对实验](2026-12-17-spec020-decoupled-probe.md)
- [2026-12-17：CBP 分支整合与预算／资格／选择／操作规格草案](2026-12-17-cbp-branch-integration.md)
- [2026-12-17：CBP 功能门槛六组短程 pilot 与流式记录](2026-12-17-cbp-gate-pilot.md)
- [2026-12-17：CBP 成熟度信号快照审计与候选门槛](2026-12-17-cbp-maturity-signals.md)
- [2026-12-17：CBP 后续研究方向与开发交接](2026-12-17-cbp-research-handoff.md)
- [2026-12-16：按诊断标签分配参数／状态刷新](2026-12-16-cause-conditioned-refresh.md)
- [2026-12-16：FTN-7 宽 512 CBP-style 成熟期五档对照](2026-12-16-ftn-cbp-maturity.md)
- [2026-12-15：脑科学机制线索与目标抽象、灵活切换构想](2026-12-15-brain-inspired-plasticity-and-goals.md)
- [2026-12-15：CORE3 原图解读、FTN 逐任务保持与三环境接入计划](2026-12-15-core3-figure-comparison.md)
- [2026-12-15：回收索引、旧目标遗忘与参数／Adam 局部拆分](2026-12-15-recycling-mechanism-audit.md)
- [2026-12-15：宽 512 FTN-7 无回收、ReDo 与 CBP-style 三种子对照](2026-12-15-ftn-wide-recycling-results.md)
- [2026-12-15：Adam 后续机制假设与 CBP/ReDo 研究安排](2026-12-15-adam-hypotheses-recycling-plan.md)

- [2026-12-14：权重和偏置分别匹配，及第 2 步更新方向复核](2026-12-14-ftn-adam-split.md)
- [2026-12-14：匹配每层步幅后的 Adam 二阶矩置换](2026-12-14-ftn-adam-norm-control.md)
- [2026-12-14：宽 512 FTN-7 长程基线分析](2026-12-14-ftn-wide-analysis.md)
- [2026-12-14：稳定性—可塑性长期研究方向与 FTN regret 反弹](2026-12-14-stability-plasticity-roadmap.md)
- [2026-12-14：随机输出头的尺度对照](2026-12-14-ftn-head-scale.md)
- [2026-12-13：旧预测、Adam 和增加目标的对照](2026-12-13-ftn-attribution.md)
- [2026-12-13：FTN 训练前后的拟合能力](2026-12-13-boundary-plasticity.md)
- [2026-12-05：固定结构目标切换年龄探针与单种子结果](2026-12-05-age-probe.md)
- [2026-12-04：相关论文原文与中文阅读卡](2026-12-04-paper-library.md)
- [2026-12-04：确定目标切换时的可塑性研究计划](2026-12-04-plasticity-research-plan.md)
- [2026-12-04：基线行为与更新偏好的覆盖控制](2026-12-04-coverage-control.md)
- [2026-12-04：基线新目标退化的逐更新检查](2026-12-04-baseline-regression.md)
- [2026-12-04：新目标学习与旧目标诊断联合比较](2026-12-04-new-objective-learning.md)
- [2026-12-04：分层诊断与真实 Avalanche 评价接入](2026-12-04-diagnostics-integration.md)
- [2026-12-04：FTN 曲线跳变与 Avalanche 调用核查](2026-12-04-ftn-stability.md)
- [2026-12-04：FTN 三方法单种子 70k 比较](2026-12-04-ftn-three-methods.md)
- [2026-12-04：MPS 设备适配与 GPU 训练](2026-12-04-gpu-device.md)
- [2026-12-04：FTN 任务说明与首次基线校准](2026-12-04-ftn-calibration.md)
- [2026-12-03：本地 Git、停止源码快照与 FTN 实验准备](2026-12-03-git-experiments.md)
- [2026-12-03：实验记录、FTN-7 接入与轻量默认](2026-12-03-tracking-ftn.md)
- [2026-12-03：GitHub 提交与研发计划](2026-12-03-open-source-plan.md)
- [2026-12-03：CORE3 神经元再生主线、源码核验与在线诊断](2026-12-03-core3-neurons.md)
- [2026-12-03：补充输出风格约束](2026-12-03-output-style.md)
- [2026-12-03：入口结构修正、uv 与 Avalanche](2026-12-03-uv-avalanche.md)
- [2026-12-03：研究基线与诊断基础](2026-12-03-foundation.md)（历史状态与命令）

下一阶段见 [开发次序](../../README.md) 与 [实验协议](../specs/002-experiment-protocol.md)。
