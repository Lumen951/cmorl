# Hopper D2 训练稳定性对照（第一轮结果与第二轮启动）

本轮只处理 SPEC-025 第 8.1 节候选训练配置的数值稳定性；没有进入 D2b 的 CBP 校准或 D3 的 1.5M 历史。

## 第一轮：每条只改一个变量（500k 步，seed 101，energy_jump）

| 运行 | 相对 500k 基线只改 | 结果 |
| --- | --- | --- |
| `runs/hopper-d2-stab-delay10-s101` | `actor_delay` 2 → 10 | 完成 500k；不稳定。`q/critic_abs_mean` 从 50–100k 的约 200 升到 150k 的 804.6、200k 的 1963.7、250k 的 10858、300k 的 22507；末步 critic loss 479、actor loss −2772；最终评价 `energy=−146.6, jump=+75.7, length=74.6`。 |
| `runs/hopper-d2-stab-replay1m-s101` | `replay_capacity` 100k → 1M | 完成 500k；前 400k 稳定，之后发散。`q/critic_abs_mean` 到 400k 为 333.5，450k 升到 2889.1、500k 为 3167.5；70–360k 之间大部分评价为 500 步且 jump 可达 +186 至 +198；380k 与 400k 出现短局，420k 后末段塌缩（480k length 19、500k length 9）；末步 critic loss 88.8、actor loss −3453。 |
| `runs/hopper-d2-stab-core3-s101` | `actor_delay=10, gamma=0.995, hidden=400, replay 1M` 一起改 | 在约 85k 步发散（critic loss 从 163 到 252、actor loss −1268），训练被停止，没有 `summary.json`，只作不完整记录。 |

两条完成运行的 `wall_seconds` 分别约 6266 秒和 6760 秒（三进程并行、每个 1 线程，约 74–80 环境步/秒）。新加入的 Q 诊断标量 `q/critic_abs_mean`、`q/actor_weighted` 已写入各自的 `train/scalars.csv` 和 TensorBoard。

结论：单独调整 `actor_delay`、单独加大 replay 都不能让 500k 训练稳定，把 CORE3 的多个数值一起套用反而在更早的步数发散。这些运行都没有进入 D2b 或 D3。

## 对照 CORE3 源码后确认的实现差异

只读核对固定快照 `17473bc2…` 的 `td3_learner.py`、`run.py`、`transition_buffer.py`、`td3_agent.py` 和配置文件后，确认了几处与当前候选不同的实现细节：

- 目标网络软更新写在 actor 更新块里（`actor_freq=10` 时每 10 次 critic 更新才软更新一次），当前候选却是每个 critic 步都软更新。
- replay 默认 `use_her=True, weight_num=3`：每条转移多存 3 份并配新采样的偏好向量。
- actor／critic 用 `xavier_normal_` 权重和零偏置初始化。
- 探索噪声按各动作维度上界缩放，`max_action * 0.1` 即 `[0.2, 0.2, 0.4]`，而当前候选统一用 0.1。
- 每个阶段都会重建 replay；critic／actor 在环境步数与批大小的 6 倍后开始每次环境步更新一次（与当前候选相同）。

`gamma=0.995` 与 `hidden=400` 第一轮混合改动时发散得更早，因此暂不引入。

## 第二轮：三个单项／组合对照（正在运行）

在已完成的 `replay 1M` 候选上加开关，保持其余条件（500k、seed 101、energy_jump、20k 评价网格、1 线程）不变：

| 运行 | 改动 |
| --- | --- |
| `runs/hopper-d2-stab2-target2-s101` | `soft_update_mode="actor_update"`（目标网络只在 actor 更新时软更新，`actor_delay` 仍为 2） |
| `runs/hopper-d2-stab2-her3-s101` | `preference_augment=3`（HER 偏好增广，其余保持原候选） |
| `runs/hopper-d2-stab2-core3cadence-s101` | `actor_delay=10` + `soft_update_mode="actor_update"` + `preference_augment=3` + `xavier_init` + `scale_exploration_noise`（贴近 CORE3 更新节奏的组合） |

配置在 `configs/hopper-d2-stab2-*.toml`。训练器新增四个默认关闭的字段（`soft_update_mode`、`preference_augment`、`xavier_init`、`scale_exploration_noise`），默认值不改变原路径；`tests/test_hopper_trainer.py` 新增 5 项测试覆盖，训练器测试 15 项通过。

判断标准：任一组在 500k 内保持 episode 长度 500、Q 幅度不出现发散性增长、jump 持续高于随机基线，才把它当作 D2b 的共同训练配置候选；否则继续用单变量对照定位原因。

## 第二轮结果（三条均完成 500k）

| 运行 | 评价长度低于 450 的时点 | 300k 之后的 jump 范围 | `q/critic_abs_mean` 峰值与末值 | 最终评价 |
| --- | --- | --- | --- | --- |
| `hopper-d2-stab2-target2-s101` | 20k、220k、240k、320k、400k | −224.5 至 +173.5 | 峰值 987.9（125k），末值 274.2 | energy +2472.7, jump −133.7, length 500 |
| `hopper-d2-stab2-her3-s101` | 20k、120k、180k、240k | −458.9 至 +200.8 | 峰值 1621.1（470k），末值 560.8 | energy +2482.8, jump +41.1, length 500 |
| `hopper-d2-stab2-core3cadence-s101` | 20k–220k 早期（随后全部 500） | +50.0 至 +242.6 | 峰值 343.5（275k），末值 238.2 | energy +2479.5, jump +242.3, length 500 |

三条完成后都没有复现第一轮那种持续塌缩，但只有 `core3cadence` 同时在 240k 之后不再出现短局、Q 幅度没有超过 400、300k 之后 jump 评价保持全部为正（最终 +242.3）。`target2` 与 `her3` 仍出现短局或 Q 尖峰。`core3cadence` 用时 4146 秒（120.6 环境步/秒）。

`core3cadence` 由多个改动合成，这一轮只能说明这一组设置能跑完 500k，尚不能归因到其中某一项。下一步按 SPEC-025 第 8 节把它记作 D2 的开发候选，进入 D2b（CBP 适配器、时钟和恢复验收）之前仍保留这一限制说明。
