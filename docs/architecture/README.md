# 架构与演进

已实现在线小树、FTN-7、MO-Hopper 开发训练器、实验记录与绘图。Grid、Ant 和完整论文复现仍待完成。

## 已实现的数据流

环境定义 → `MaskedTree` → 带 mask 的转移 → smoke 记录。
独立评估器 → 策略执行路径 → 完整真实回报 → 精确效用与 regret。

| 模块 | 当前接口与职责 | 边界 |
| --- | --- | --- |
| `contracts.py` | ObjectiveStage、ObservedReward、序列校验 | 目标身份稳定，缺失不等于零 |
| `envs.py` | 自定义树、阶段切换、终止行为 | 不向 step 结果返回不可见奖励 |
| `evaluation.py` | 偏好格点、叶回报、最优叶、执行评估 | 完整奖励仅用于特权评估 |
| `smoke.py` | seed、配置摘要、转移与评估输出 | 固定随机动作表，没有学习 |
| `avalanche_probe.py` | Avalanche 数据流、Naive、masked MSE、loss 评价 | 固定数据奖励回归，无在线 RL；评价不含未来阶段 |

诊断核心使用标准库；项目环境统一由 uv 管理 Python 3.11 和锁定依赖。Avalanche 接入在 `avalanche_probe.py`：通用 Dataset → experience stream → Naive 奖励回归 → 已遇标签视图的 loss。它不替代在线 MORL 训练器；详见 [SPEC-003](../specs/003-uv-avalanche.md)。

## 在线诊断与后续模块

[规格 SPEC-004](../specs/004-core3-neuron-recycling.md) 调整早期开发次序：先 CORE3 + ReDo/CBP，不以独立 Envelope 实现作为前置条件。

| 已实现模块 | 职责 | 限制 |
| --- | --- | --- |
| `replay.py` | 阶段清空、有界原始转移，校验可见标签 | 仅阶段 replay；无历史记忆 |
| `networks.py` | 小树两层 MLP；FTN 坐标/ID 偏好 GRU、四层 MLP 与动作输出头；`FixedSlotFTNVectorQ` 从初始化分配全部六槽位头 | 共享宽度可配置，pilot 不等于论文全部设置 |
| `ftn.py`、`reward_memory.py` | 固定官方 FTN 数据的校验/解析、阶段日程和持久奖励表 | 数据不随源码分发，表即时更新时序与原版不同 |
| `plasticity.py` | Q MLP 的 ReDo/CBP，全部消费者、Adam 切片与 target 切片；可选出边／Adam 门槛、保留矩、预算／资格／选择／操作分离与流式事件测量 | CPU/MPS Linear/ReLU 已实测，CUDA 待验；控制统计在 CPU，无净增宽；分离与门槛功能默认关闭，在线操作不含 `none` |
| `devices.py` | 显式设备选择、同步计时与加速器 RNG 隔离 | 不更改训练算法；GPU 不保证比 CPU 快 |
| `core3_probe.py` | 在线交互、奖励补全、向量 Bellman、固定偏好与训练状态重建 | 小树与 FTN 共用在线训练，FTN 可调用隔离拟合。尚无 HV/SP 和自动续训入口 |
| `experiment_config.py`、`experiment_cli.py` | 严格 TOML、显式 CLI 覆盖与新 run 目录 | 禁止未知字段和覆盖旧记录 |
| `tracking.py` | Git 版本/代码哈希、CSV/事件/标量/摘要；可选 checkpoint | 不复制源码，不负责算法或对外上传 |
| `analysis.py` | 新 run/旧 JSON 导出、按 seed 统计、PNG/SVG/PDF | 旧 JSON 只提供已有评价；不补造训练日志 |
| `diagnostics.py` | 固定偏好/路径、梯形积分、soft 策略期望、固定 Q 与补全审计 | 默认关闭，完整奖励只用于评价；不改训练更新 |
| `avalanche_diagnostics.py` | Avalanche 偏好评价和独立教师拟合。按 [SPEC-011](../specs/011-ftn-boundary-plasticity.md) 可在副本上固定两个头、增加零输出对照 | 运行内按数据、权重、优化器和预算复用随机分支。在线任务和训练年龄仍同时变化 |
| `boundary_checkpoint.py` | 核对来源和文件哈希并重建可信阶段模型 | 仅用于本地 FTN 诊断 |
| `ftn_attribution.py` | 复制原模型，独立修改 Adam 和输出头，调用 Avalanche 拟合 | 预测增量仅适用于固定顺序的全批样本 |
| `ftn_extension.py` | 从阶段 5 追加交互，复用在线代理和带掩码的环境 | 新增目标由固定排列生成，详见 [SPEC-012](../specs/012-ftn-attribution.md) |
| `scripts/refit_boundaries.py` | 校验并重建阶段模型，用另一组样本与教师复测 | 只接受本机可信的阶段文件。复测记录的步数指向原训练 |
| `coverage_probe.py` | 同起点的行为/更新偏好四组控制、掩码转移复用和标签使用计数 | SPEC-009 的有界阶段 5 off-policy 诊断；不改变默认采样，不提供年龄因果结论 |
| `age_probe.py` | 固定结构目标切换、训练年龄分支、目标分量损失选择与精确 Q 评价 | SPEC-010 的单 seed FTN 开发探针；固定头数不等于 CORE3 动态扩头复现 |
| `age_retention_probe.py`、`scripts/analyze_age_retention.py`、`scripts/audit_age_retention_modes.py` | [SPEC-022](../specs/022-multitask-ftn-age-patch.md) 与 [SPEC-023](../specs/023-age-axis-extension-diagnosis.md) 六槽位多任务循环历史、任意完整循环快照、`history_only` 历史扫描与循环末评价、共同切换父状态与 retain／reset 分叉、四旧任务与新旧组合特权评价、补全与 table 审计、main／reference 等价审计、manifest 哈希核验 | 固定全路径行为库与 CPU/MPS 单线程测量；只做固定数据受控年龄探针，未接在线历史、CBP、minerals 复测或 FTN 自然日程；SPEC-023 超长循环仍需按平台门槛冻结 |
| `scripts/analyze_age_axis_scan.py` | 只读校验历史扫描 manifest／产物哈希，汇总每循环旧任务指标、候选平台阈值与优化器矩状态 | 仅用旧任务指标；阈值是草案候选，须开发种子冻结；不代表年龄效应结论 |
| `refresh_probe.py` | 可信 CBP 快照→拟合数据诊断→逐层参数／状态六臂→Avalanche 固定全批拟合→独立特权策略评价 | [SPEC-018](../specs/018-cause-conditioned-refresh.md)；启发式标签，不修改在线 recycler；一次事件不能外推闭环收益 |
| `scripts/run_spec019.py`、`scripts/analyze_cbp_gate.py` | SPEC-019 六组门槛 pilot 的批量入口与核验汇总 | 记录自然剂量与候选池，不替代固定预算的因果对照 |
| `decoupled_probe.py`、`scripts/analyze_cbp_decoupled.py` | SPEC-020 共同快照上的选择信息与刷新操作配对诊断、状态动作分组面板、计划和操作审计 | 一次事件、固定数据拟合和特权评价隔离；不产生未见奖励证据，不保存权重 |
| `scripts/audit_cbp_decoupled_panel.py` | 六个 CBP 快照的面板去重、门槛候选数、预算与缺口审计 | 只读审计，不训练或改写 checkpoint |
| `scripts/analyze_cbp_maturity_signals.py` | 只读快照审计出边、Adam 二阶矩分布与门槛候选数 | 横截面测量，不改写 checkpoint，不训练或评价策略 |

训练器只接收状态维度、阶段身份和带 mask 的转移。完整叶奖励只由环境和评价器使用，预测奖励不写回 replay。每阶段新头加入优化器，target 对齐在线网络；旧奖励头冻结，奖励编码器与状态头在首阶段后默认冻结。显式配置可继续训练奖励编码器，作为消融；FTN 则用跨阶段保留的表格模型，只写入观察过的奖励。

神经元操作先重采样全部入边，再统一清零全部出边，避免相邻层回收相互覆盖。对应 Adam moments 清零而参数级 step 保留；target 复制修改切片，其余按配置执行周期硬更新或软更新。选择和扰动写入结果。

[SPEC-008](../specs/008-ftn-diagnostics.md) 已增量接入固定教师拟合、固定偏好评价与补全审计；拟合使用真实 Avalanche Naive，完整奖励只存在于评价副本中。后续继续对齐 FTN 完整协议、接入 Grid 与 Ant、完善 Hopper 和年龄对照，并检验强基线。首版未建立 `agents/`、`reward_models/`、`diagnostics/`、`experiments/` 空目录；相关类暂集中在上述文件，随复杂度拆分。

## Hopper 训练与快照诊断

[在线入口](../../scripts/hopper_train.py)按阶段调用 [HopperTrainer](../../src/cmorl/hopper_trainer.py)。训练器对真实奖励做可见性过滤后写入 replay，采样后才补全已遇的旧目标。双 critic 按偏好比较两个目标网络的标量值，选较低者的整个向量构造 TD 目标。actor 只用在线 Q1 更新。阶段切换清空 replay，重建奖励优化器，延续 actor 和 critic 的优化器与计数。快照恢复从新回合开始。

[快照探针](../../scripts/probe_hopper_snapshots.py)另开评价环境保存完整真实奖励，只从状态动作构建辅助拟合输入。Q1 副本用固定合成增量学习，结果只写到独立目录。D3 在线训练与这次副本拟合均未使用 Avalanche。训练器的干净协议分叉支持显式字段覆盖、按本地回合／环境步／更新号派生的配对随机流、可配置偏好混合与覆盖计数；[离线 critic 重拟合](../../scripts/refit_hopper_critic.py)和[固定面板评价](../../scripts/eval_hopper_fixed_panel.py)都只读快照并写独立目录。配对分叉和在线调度细节见 [SPEC-026](../specs/026-hopper-plasticity-diagnosis.md)、[阶段 0／1 记录](../changelog/2026-12-24-hopper-phase0-phase1.md)、[阶段 2 记录](../changelog/2026-12-24-hopper-phase2-age-comparison.md)、[3M 结果记录](../changelog/2026-12-24-hopper-age3m-results.md)与 [seed 102 结果记录](../changelog/2026-12-26-hopper-s102-results.md)。

[SPEC-027 只读评价](../../scripts/eval_hopper_skill_reuse.py)复用已有快照校验、无探索 rollout 和偏好网格。在同相位的两份父快照之间先取已遇目标交集，再分别评价两个冻结 actor。校准初态只决定候选，留出初态只用于计分。逐局真实回报、运动代理量与年龄差值写入独立目录，训练 replay 和优化器不接收评价数据。字段见[交接手册](../runbook/hopper-skill-reuse.md)。

Phase 2B 的 [925k 探针](../../scripts/probe_hopper_925k.py)从三个本地快照读取 actor。核对开发面板后，每份扰动都从 925k 单独构造，动作范围保持不变。探针一边按初态记录各策略的闭环表现，一边保存 925k 动作前的输入，供同状态查询使用。两路数据以请求和初态编号配对，均不进入训练。[离线分析](../../scripts/plot_hopper_925k.py)核验产物指纹后统计旧成功局的去留，另按参照触地时刻比较两条轨迹的姿态，无需模型或环境。详见 [R1a 记录](../changelog/2026-12-28-hopper-925k-r1a.md)。

[R1b 偏好调用探针](../../scripts/probe_hopper_925k_retrieval.py)沿用同一批只读校验，再从 925k 重建两个构造对象。它以 21 个偏好向量为输入集合，每条轨迹按 A、B、C 三个请求分别计分，输入因此与评价目标分开。校准面板为每个请求定下一个固定输入，选择表写盘并记哈希之后才读取留出面板。[离线分析](../../scripts/plot_hopper_925k_retrieval.py)只读这些表，核对指纹后生成恢复表与两张图。结果见 [R1b 记录](../changelog/2026-12-28-hopper-925k-r1b.md)。

[冻结扩容 actor](../../src/cmorl/hopper_expansion.py)复制双隐藏层 `PreferenceActor`，冻结副本的全部参数。新分支在每层读取对应的旧激活，输出三维增量，初始为零。偏好精确等于 `(0.25, 0.25, 0.25, 0.25, 0)` 的行在 tanh 之前加上该增量，其他行沿用原输出。纯旧请求直接调用副本，训练时应跳过优化步骤。优化器只接收 `branch.parameters()`。恢复模块需要同结构的 `FrozenExpansionActor` 和完整 `state_dict`，原训练器与预览入口仍使用原 actor 格式。[本次检查](../changelog/2026-12-29-hopper-frozen-expansion.md)只验证结构和历史数据，未改动线上训练路径。

[更新方向诊断模块](../../src/cmorl/hopper_update_audit.py)把一次真实 actor 更新按批次偏好拆成 A／B／C 三个梯度份额，并用独立训练记忆计算参考梯度、核验损失与单步反事实。[审计训练器](../../src/cmorl/hopper_update_audit_trainer.py)继承原 `Phase2BTrainer`，只复制张量与读取随机流，不改采样、损失或优化器顺序；四处位置保存在线／目标网络、优化器、回放、随机流、当前观测和 MuJoCo 积分状态，训练结束后由独立训练器从磁盘重放 actor 更新。诊断入口见[脚本](../../scripts/hopper_update_audit.py)与[运行说明](../runbook/hopper-skill-reuse.md#真实更新方向诊断)。这些模块未改动原训练器和旧快照。

[AA／AB 入口](../../scripts/hopper_switch.py)为每组单独加载 A 专家末点。[分叉训练器](../../src/cmorl/hopper_switch.py)继承原更新路径，保留网络、Adam 与随机流，清空回放并重计阶段时钟。预热使用带噪的父策略。AA 从预热回放复制固定观测，两个分支只在诊断时读取这份副本；AB 的优化器只接收 B 的训练批次。每次 actor 更新后测动作变化，独立环境按固定时点测 A 和 B。[离线复算](../../scripts/analyze_hopper_switch.py)区分短面板与完整面板，按初态统计得失。详见[训练与复核口径](../changelog/2026-12-30-hopper-switch-start.md)。

[生长分支](../../src/cmorl/hopper_growth.py)在预热之后扩展 actor 和目标 actor，critic 保持原宽度。原参数按矩阵左上块迁移，保留旧矩和偏差校正时钟；新坐标从零矩开始。Frozen8 仅在短程对照中冻结原块。`hopper-growth-v1` 另存 `actor_meta` 以区分实际宽度与原训练配置。[逐次诊断](../../scripts/probe_hopper_growth.py)读取每步的只读副本，先在 AA 训练观测上排序，再用独立环境评价回退和混合偏好。各类数据不返回优化器。详见[早期生长对照](../changelog/2026-12-30-hopper-growth.md)。[路径反事实脚本](../../scripts/analyze_hopper_growth_paths.py)直接读取可信快照的 `actor_meta`，在同一组固定输入上比较当前、原块、新增块和父块重建；它不调用环境、不更新参数，也不把固定状态上的重建结果当作可执行策略。

## 重置和扩展的实现风险

- incoming/outgoing 权重方向取决于张量布局；测试函数扰动而不只测试数组赋值。
- 出边置零只消除新特征的即时贡献；移除原低效用非零贡献仍可能改变输出。
- Adam 动量/二阶矩、单元年龄/效用、初始化快照与 target 参数必须有明确规则。
- 动态加入参数后优化器参数组和状态需同步；按目标 ID 对齐所有头、偏好及 replay。
- LayerNorm 耦合神经元统计，单元级重置可能影响其他单元；不能默认无扰动。
- InFeR 初始参考网络必须冻结；辅助头是否训练及参考目标尺度按论文/配置说明。

## ADR-001：先验证可见性与精确参照

选择轻量诊断环境，暂不下载外部源码或建立完整研究框架。原因：当前没有既有训练代码，最早的错误通常来自目标错位、标签泄漏与评估口径；小环境可精确验算。代价：首版没有任何性能或塑性结论，之后仍需正式环境。

## ADR-002：将论文复现与机制实验分开

CORE3 忠实复现涉及动态扩展、GRU 偏好编码与阶段清空 replay。机制实验先固定容量以排除扩展混杂。二者分别命名、记录配置与验收，不把简化版称为完整复现。

## ADR-003：uv 与 Avalanche 作为研究基础

按用户要求，入口改为两份内容完全一致的四块地图；Python 统一 uv，研究依赖进入 pyproject 和锁文件。Avalanche 首先用于固定数据奖励回归的阶段组织和训练/评价，后续复用适用策略与插件。向量奖励、缺失标签、在线 RL 和 MORL 指标保留显式适配，避免把监督分类协议误作强化学习协议。

关联：[基础规格](../specs/001-diagnostic-foundation.md)、[实验协议](../specs/002-experiment-protocol.md)、[uv 与 Avalanche](../specs/003-uv-avalanche.md)、[研发约定](../runbook/README.md)。
