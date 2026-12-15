# CORE3 官方来源与接入差异

核验与接入日期：2026-12-03。已只读核对论文、配置与源码；后续显式下载固定 FTN 数据至忽略的运行目录，用于本地研究。没有把上游源码或奖励表放入本项目源码，也没有执行上游工程。

## 固定来源

- [官方仓库](https://github.com/lilh76/CORe3)，快照 `17473bc2b31eebdc7ae1a1c709597c0ad23f3859`（2024-12-25）；[作者主页](https://lilh.site/publications.html) 同时链接代码和论文。
- [IJCAI 正式版](https://www.ijcai.org/proceedings/2024/0490.pdf) 为 9 页；[作者完整版](https://lilh.site/data/file/core3.pdf) 为 17 页，B.1 环境见 PDF 11–12 页，C.1–C.4 见 12–16 页。
- 未发现仓库级许可证声明，GitHub 元数据为 `license:null`；不能标成 MIT。上游 Envelope 仓库也未发现仓库级声明。后续引入资产时记录授权依据，不把当前只读核验写成已 vendor。

## 四环境

| 环境 | 已核对定义与目标序列 | 兼容性 |
| --- | --- | --- |
| FTN | `ft7-v1`，深度 7、128 叶、六维固定奖励；阶段 `[[0,1],[1,2],[2,3],[3,4],[4,5]]`，每阶段 100k 步 | 当前用独立树接口接入，无需旧 Gym；坐标、mask 和叶奖励按固定官方数据验证 |
| Grid | 11×11、五目标、50 步；阶段 `[[0,1],[1,2],[2,3],[3,4],[4,0]]`；每阶段 500k 步 | 需核对角点不可进入等实现细节；不能只照论文简述重建 |
| Hopper | `MO-Hopper-v2`，forward/jump/backward/energy/low；阶段索引 `[[0,3],[3,1],[1,2],[2,4],[4,0]]`，每阶段 500k 步 | Gym 0.17.2、mujoco-py 2.1.2.14 旧栈；本机未验证 |
| Ant | `MO-Ant-v2`，+x/+y/-x/energy/-y；阶段索引同 Hopper，每阶段 500k 步 | 同上；奖励缩放/bonus 与现代环境及论文简化公式有差异 |

配置：[FTN](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/config/envs/ftn.yaml)、[Grid](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/config/envs/grid.yaml)、[MuJoCo](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/config/envs/mujoco.yaml)。

FTN 的 [固定奖励表](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/envs/ftn/ftn/envs/fruit_data/fruit_data.py) 与 [Envelope 原始表](https://github.com/RunzheYang/MORL/blob/68602002057762f0c5f318ecb9dddf36d0cc91ab/synthetic/envs/fruit_tree.py) 的深度 5/6/7 数值逐项相同。当前诊断树仍是项目自定义数据，不替代原表。

## 会影响实验解释的实现细节

1. FTN 默认是 table reward model，不是神经奖励 ensemble。因此正式 FTN 适合先隔离 Q 网络的神经元干预，再用 Grid/连续控制研究神经奖励模型。
2. [MLPWorldModel.parameters(phase_idx)](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/modules/world_models/mlp_model.py) 在 `world_model_update_newhead=True` 且阶段索引大于零时，只收集当前目标奖励头参数；编码器和状态头不再进入优化器。默认配置开启这一选项。因此不能把“共享奖励编码器持续更新”归为默认官方行为；它属于独立消融。该发现修正了早期仅依据正文参数列表的推断。
3. 官方离散网络使用目标位置与偏好权重组成的 GRU 序列，四层 512 共享 MLP，输出各动作 Q；本地小树用仅含权重的 GRU、两层窄 MLP，并显式输入动作。它只验证接口与操作，不构成该架构复现。
4. 官方离散更新是偏好条件向量 DQN，不要求 Envelope 跨偏好搜索。论文写单纯形均匀偏好采样，公开代码采用绝对高斯值再 L1 归一化；本地诊断采用 Dirichlet(1) 均匀采样，差异须记录。
5. 官方训练和评价折扣不同：FTN/Grid 训练 gamma=.99，评价用未折扣回报。本地诊断 gamma=1；正式复现必须分别配置。
6. 四环境 HV reference point 为全零；公开评价偏好会重新采样，本项目计划固定评价偏好以便纵向比较。BWT 零分母规则尚待明确。
7. MLP 模型训练参数在论文附录与公开 TD3 yaml 存在差别；源码参数收集也有疑点。接入前需要逐项验收，不能未经测试机械复制或把修复版冒充原代码原样结果。

相关源码：[模型训练器](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/learners/model_learner.py)、[DQN 设置](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/config/algs/dqn.yaml)、[TD3 设置](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/config/algs/td3.yaml)、[runner](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/src/runners/episode_runner.py)。

[官方依赖](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/requirements.txt) 与 [environment.yaml](https://github.com/lilh76/CORe3/blob/17473bc2b31eebdc7ae1a1c709597c0ad23f3859/environment.yaml) 面向 Python 3.7、旧 Gym/mujoco-py。本地继续使用 uv/Python 3.11；迁移现代后端时需验证奖励、动力学和终止差异。

## 当前本地资产与移植

`cmorl-ftn-data` 显式下载固定文件，SHA-256 为 `82ece1eb4cadb3e631be9ad98d8abf48c91887e1d4336a8043597ac65e99ff44`，1 MiB 上限，校验后仅用 AST 解析 `FRUITS['7']`。示例资产位于忽略目录 `runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py`；该文件不执行、不导入、不作为项目源码再分发。许可仍按上面的未发现声明记录。

本项目独立实现的 FTN 路径使用 `(depth,index)` 状态、目标 ID/偏好 GRU、四层共享 MLP、每目标动作输出头和跨阶段奖励表。当前 pilot 宽度 64、每阶段 210 步；即时更新奖励表、单纯形均匀偏好、无额外三次偏好复制、固定 epsilon 和逐转移更新均与原版时序不同。它是正式环境上的移植验证，尚非完整论文复现；原论文完整规模未运行。

当前实现差异与下一步验收见 [SPEC-004](../specs/004-core3-neuron-recycling.md)、[SPEC-006](../specs/006-experiment-tracking.md)。

## 2026-12-15：论文原图与最新实验状态

已重新阅读本地 IJCAI 正式论文第 5–6 页，保存用户提供的 Figure 2–3 截图至 `docs/wiki/papers/figures/core3-figures-2-3.png`，SHA-256 为 `0bb667d21fe0d50d233f8e5c35cc7cafffbbf723e96375a19903029ba002a05b`。用途是本地论文阅读和结果对照；图中 Ours 指原作者，不能标为本项目复现结果。版权和公开再分发许可未据截图重新认定，未发布图片到外部。

[阅读卡](../wiki/papers/core3.md)解释整体 HV 与逐任务保持、Oracle 和 Finetune 的信息差异。当前已完成宽 512、三种子的 FTN 五阶段长程对照；它补齐了早期 pilot 的训练规模，但偏好、更新时序和评价差异仍在。Grid／Hopper／Ant 尚未接入，[下一轮计划](../wiki/blue-print/core3-four-benchmark-comparison.md)优先原 CORE3 Grid。此次上游源码重新获取未成功，精确地图和奖励模型实现疑点沿用此前记录，接入前仍需复核。
