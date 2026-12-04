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

研究构思在 [wiki](../wiki/README.md)，正式实现边界在本目录。后续 feature / patch / sunset 按 [研发约定](../runbook/README.md) 管理；不将未验证的研究方向标为已接受的算法结果。
