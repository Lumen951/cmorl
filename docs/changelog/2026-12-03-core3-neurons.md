# 2026-12-03：确定 CORE3 神经元再生主线并运行在线诊断

## 研究决策

用户确定第一阶段以 CORE3 为基础，在共享隐藏层中持续更新神经元，观察新目标学习速度、旧目标保持和多目标折中。先运行 ReDo/CBP，再依实验发现研究配置与新方法；不预设 CBP 具备保持保证。FTN、Grid、Hopper、Ant 四环境分步接入。

新增 [SPEC-004](../specs/004-core3-neuron-recycling.md)，双向说明它对早期开发次序的调整；同步研究路线、README、架构、runbook、规格索引及两份相同入口。

## 实际实现

新增 `replay.py`、`networks.py`、`plasticity.py`、`core3_probe.py` 和 `cmorl-core3-probe` CLI。自定义小树在线训练包含阶段清空 replay、GRU 偏好编码、动态目标头、向量 Q 与独立 target、奖励补全、当前真值覆盖，以及 Q 共享层 ReDo/CBP。

神经元操作处理所有消费者、相邻层回收顺序、Adam 切片 moments 和 target 切片；保留 Adam 参数级 step。CBP 使用贡献效用 EMA、成熟度和分数替换预算。日志记录选择索引、次数及同一 batch 上的 Q 扰动。三方法的固定偏好评价不改变训练随机数。

## 官方来源核验带来的修正

定位 [官方代码与完整附录](../vendor/core3.md)。FTN 默认 table reward model；神经奖励模型在首阶段后默认只优化当前奖励头，编码器和状态头冻结。因此，早先依正文推断编码器一直更新的假设已改成可训练消融。本地诊断默认也冻结，`--train-reward-encoder` 才继续更新。

第一次短运行在修正前使用可训练奖励编码器，产物保留在 `runs/core3-neuron-pilot-20261203T183422/`。该目录仅记录早期实现，不能当成当前默认配置结果；其中 CLI smoke 也使用当时实现。

## 当前默认配置的短时结果

修正后重新运行：seed=0，每阶段 600 步，A→B→A-return，共 1800 次交互、1731 次 Q 更新及对应奖励模型更新，宽度 32。当前 ReDo 阈值 .025、周期 100；CBP 替换率 .001、成熟度 100、衰减 .99，L2=0。这些只是试运行值，没有完成参数选择。

| 方法 | B 后旧 A regret | B 后跨阶段偏好 regret | 最终已遇目标平均 regret | 两层累计替换次数 |
| --- | --- | --- | --- | --- |
| 小树 CORE3 风格基线 | 0.000000 | 0.029167 | 0.025000 | 0 / 0 |
| +ReDo | 0.000000 | 0.018750 | 0.020833 | 11 / 47 |
| +CBP | 0.000000 | 0.002083 | 0.007500 | 47 / 47 |

regret 越低越好；跨阶段偏好指支持集未被任一已遇阶段的可见目标集完整覆盖的固定偏好。累计次数允许同一单元多次替换，不是唯一单元数。B 后旧 A 的单次结果没有显示遗忘；最终阶段已再次训练 A，也不能用最终 A 表现替代遗忘评价。

产物：`runs/core3-neuron-frozen-pilot-20261203T184235/{none,redo,cbp,summary}.json`。单 seed、小树、短序列不能判断方法优势、CBP 保持保证或可塑性恢复；本轮只验证在线训练和干预流程。

## 验证与限制

- `uv run --locked python -m unittest discover -s tests -v`：27 项通过，包含三方法数值复现、reward mask、阶段 replay、动态头/优化器、默认冻结与可训练消融、评价 RNG 隔离、CBP 成熟度、全部消费者/Adam/target 切片。
- 修正后的 CLI 已实际运行；`--method cbp --steps-per-stage 30 --width 8 --cbp-maturity 2 --cbp-rate 0.1` 输出保存为当前产物目录中的 `cli-cbp-smoke.json`。
- 依赖未变；增加包入口后 `uv run --locked` 成功，无锁文件变更。
- `uv run --locked python scripts/check_docs.py`：21 份文档检查通过；两份入口逐字节一致，各 73 行。
- 保留上游 JAXopt 弃用和 Avalanche 无 logger 提示；metrics 仍由现有 probe 收集。

正式四环境、论文架构与超参、table/ensemble 奖励模型、连续控制、HV/SP、拟合分叉、多种子与长期训练尚未完成。没有运行上游代码或引入其源码/奖励表，未启动正式长训练。
