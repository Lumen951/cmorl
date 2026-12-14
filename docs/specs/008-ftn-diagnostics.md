# SPEC-008：FTN 分层诊断与 Avalanche 评价

日期：2026-12-04。用户要求先补数据，再区分决策边界敏感、优化过程和奖励补全的影响，并实际复用 Avalanche 的任务与评价组织。

## 范围与覆盖关系

本规格增量扩展 [SPEC-003](003-uv-avalanche.md) 的 Avalanche 使用场景、[SPEC-004](004-core3-neuron-recycling.md) 的诊断指标及 [SPEC-006](006-experiment-tracking.md) 的评价记录。保留原在线 MORL 更新规则与 resolution=4 的旧评价，新增功能由 TOML 的 diagnostics 节显式开启；默认关闭。当前只支持 FTN，完整奖励与拟合分支均不回流主训练。

新配置为 [ftn7-diagnostics.toml](../../configs/ftn7-diagnostics.toml)。本次测量使用 seed 1、五阶段各 2,100 步，每方法总计 10,500 环境步及 10,185 次在线更新；三方法仍用原回收参数。它与每阶段 14,000 步的校准是不同批次，不能混合末值或作为新增独立 seed。后续真实结果与验证记入 changelog。

后续 [SPEC-009](009-ftn-coverage-control.md) 增量复用这里的评价器，分别控制基线的行为与更新偏好。它使用两份掩码轨迹和四组固定流，预算与五阶段主诊断分开，不替代本规格的默认训练规则。

## 数学口径

1. **固定偏好与积分。** 对每个已遇目标对使用 r=20、2r=40 的嵌套格点，保存逐偏好 regret，并用复合梯形公式近似对 lambda∈[0,1] 的均匀积分。端点只占半权；同时保留格点算术均值。两分辨率差异是收敛诊断，不是误差上界。对每个已遇目标前缀另用固定 seed 生成 64 个 Dirichlet(1) 偏好；进入后续阶段仍评价同一前缀集合，包括全分量为正的偏好。偏好点不是独立训练重复，不能由它们生成训练种子的误差带。
2. **动作与路径。** 保存各偏好的贪心终点、路径、每个左右动作的 Q 值、最小动作分差与相邻记录的终点变化。若旧动作分差 Δ>2ε，而每个动作 Q 的实际变化不超过 ε，则排序必定保持；这个不等式只检查已观察的前后模型，不预测未来更新。记录边界标记，避免把结构扩展和阶段内更新混在一起。
3. **平滑策略对照。** 在固定第一目标对上，另用 softmax(Q/T)、T=.1 定义辅助策略，枚举整棵树并通过概率递推计算精确期望效用。它不采样动作，也不改变训练或主贪心指标。温度会改变策略及其性能，不能把更平滑的曲线直接写成更好的算法。
4. **固定 Q 探针。** 在固定 seed 的 64 个状态/动作/第一目标对偏好上，分别计算标量 Q 对精确最优 Q* 的 MSE，以及使用真实即时奖励和当前 target 网络的 TD MSE。Q* 根据剩余树深使用训练 gamma 折扣；这些固定标签只供特权评价。TD 目标随 target 改变，因此不能将 TD MSE 误称为固定标签拟合误差。
5. **训练过程。** 每 25 次更新只读梯度范数、参数范数、优化器步长、batch TD 残差，以及缺失终止标签和未记录补全项的数量；不裁剪梯度、不改变损失或学习率。回收造成的变化仍由原事件单独记录。
6. **补全覆盖。** 针对每个已遇目标，用 128 个终点的真实奖励审计奖励表：分别记录覆盖、缺失条目数、全部条目 MSE 与缺失条目 MSE。真实零奖励和未观察条目按键是否存在区分；不再用 observed_reward_mse=0 推断补全准确。缺失集合为空时不产生其 MSE，而不是写成零或 NaN。

## Avalanche 的实际职责

### 在线策略的诊断评价

每个固定偏好组是一个 Avalanche evaluation experience，task label 恒为 0。冻结的 CPU Q 副本在模型 forward 中执行贪心树策略，得到真实效用；目标为对应精确 oracle 效用。调用 benchmark_from_datasets、Naive.eval、EvaluationPlugin 和自定义按样本计数的 Regret/Utility 指标；MSE Loss 只作辅助，不套用分类 accuracy。保存包实际生成的指标名称，并与本项目逐偏好记录聚合交叉核对。

评价不会调用 optimizer.step，副本不接收主训练的 optimizer，也不更新 replay、奖励表或神经元年龄。完整奖励只存在于评价副本中。Avalanche 不提供现成 FTN/CMORL 任务，本项目负责定义这些 experience 的数据与数学口径；包负责执行和聚合。

### 固定教师拟合

[十一号规格](011-ftn-boundary-plasticity.md) 增加可选的固定长度对照、零输出头和起点测量。下文描述旧配置，仍可原样运行。

每阶段结束，对固定状态/动作/偏好输入和独立合成教师目标建立 Avalanche benchmark，实际调用 Naive 训练三种分支：旧 Q 权重和原 Adam 状态副本、旧 Q 权重和新 Adam、随机 Q 权重和新 Adam。全量 batch=64，每分支固定 20 次更新，评价使用同一有限集合；不声称泛化。

教师只输出最早两个目标的探针标签，不读取真实环境奖励或线上 Q 预测。固定 seed 下，各阶段的数据与教师一致；额外偏好维补零。记录初始、逐更新、最终 loss、曲线面积、Adam step 和实际 Avalanche Loss_Exp，检查其与直接 MSE 一致。原优化器分支需防止 Avalanche 首次模型适配隐式清空状态，并在首次更新前验证复制的状态。

不同阶段的 GRU 序列长度仍不同，因此跨阶段拟合变化不能单独证明网络年龄导致塑性下降。三分支是诊断起点，正式机制实验仍需年龄、结构、输出维度、目标难度及种子的控制。所有模型、optimizer 和 RNG 均隔离，分支结束不回写主训练，也不默认保存 checkpoint。

## 配置与存储

diagnostics 节配置 enabled、pair_resolution、simplex_samples、probe_samples、gradient_interval、margin_threshold、softmax_temperature、fitting_samples、fitting_updates、avalanche 和独立 seed。fitting_updates=0 可只测不拟合；avalanche=false 用于隔离测试，不冒充包已实际执行。未知字段和非法预算拒绝。

新增 evaluation/diagnostics.jsonl 保存特权逐偏好路径、固定组索引、包指标与分支拟合结果；汇总标量进入原 evaluation/scalars.csv 和 TensorBoard，梯度等合法训练统计进入 train/scalars.csv。summary 只增补最后诊断标量和阶段拟合摘要。默认配置不产生额外诊断文件，不增加 sources、权重直方图或全网张量。

## 验收

- 固定标签的折扣、梯形端点权重、动作稳定不等式与 soft 策略精确期望有数学参照测试。
- 诊断开关不改变三方法相同 seed 的训练曲线、替换数、模型或优化器状态；主 RNG、梯度及训练激活记录保持。
- 奖励审计区分真实零与未知；特权数据仅进入 evaluation，未来目标不提前评价。
- Avalanche 实际执行自定义 regret 评价和三种固定数据训练，处理最后一个不满 batch 的样本权重，阶段结果可与直接计算核对。
- checkpoints 能重建新增配置；旧 checkpoint 缺少 diagnostics 字段时采用默认关闭。
- 运行完整测试、文档检查与短诊断，再核验 completed、预算、配置、CPU 参数、产物哈希和真实包指标；结论注明单 seed 与控制缺口。
