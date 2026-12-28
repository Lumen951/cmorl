# 2026-12-27 Hopper-v5 双进程开发校准准备

[Phase 1](2026-12-27-hopper-skill-reuse-p1.md)未发现稳定的慢行或快行。按 [SPEC-027](../specs/027-mujoco-skill-reuse.md) 先检查单任务训练实现。本次只准备 2A，不改原生 MO-Hopper。已写入[参数](../../configs/hopper-v5-phase2a.toml)和[独立入口](../../baselines/hopper-v5/train.py)。用户同意后完成独立依赖安装和 SAC／TD3 烟测。随后两条开发运行都通过了 [100k 检查](2026-12-27-hopper-v5-phase2a-100k.md)，并已完成 [1M 验收与重放](2026-12-27-hopper-v5-phase2a-results.md)。

## 运行前约定

已逐项核对 [Farama 脚本](https://github.com/Farama-Foundation/minari-dataset-generation-scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/mujoco/train.py)、[RL Zoo 配置](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/hyperparams/td3.yml)和 [SB3 2.4.1](https://github.com/DLR-RM/stable-baselines3/tree/v2.4.1/stable_baselines3)构造参数。独立依赖及许可见[登记](../vendor/README.md)。不更改主环境，不执行外部脚本，不上传日志。开发种子 201，两个独立 CPU 进程，每个进程使用一个 Torch 线程。每条先跑 100k，检查通过后在同一进程接续至累计 1M。每 5k 步在该段更新结束后评价，避免把最后一步更新遗漏在检查点之外。

| 算法 | 社区来源与迁移 | 环境数 | 网络、学习率、探索 | 100k 时预期 critic／actor 更新数 |
| --- | --- | ---: | --- | ---: |
| SAC | Farama Hopper-v5，1M 档 | 5 | 256×256，3e-4，自动熵，无 gSDE | 18000／18000 |
| TD3 | Zoo 中 Hopper-v4 继承 HalfCheetah-v4，移植到 v5 | 1 | 400×300，1e-3，正态动作噪声 0.1 | 90000／45000 |

两者都先收集 10k 步，batch 256，replay 1M，γ=0.99，τ=0.005。每次向量交互后更新一次，因此不能按相同更新量比较。使用标准环境奖励和终止，不录制视频。验收只在独立环境中进行，不把评价样本或回报传给训练器。

- 开发集固定为 12000～12049，每次确定性评价 50 局。SAC 对应 Farama 每 1000 次向量调用；TD3 采用相同环境步间隔，属于本地约定。保留均分更高的快照，平局不替换。另存每 100k 快照。
- 检查集固定为 12100～12131，分别评价零动作、100k、末点与开发集最佳。检查集不参与最佳模型选择。逐局保存回报、健康终止、时限、位移、速度和动作平方和。这里只是开发检查，不作为正式测试集。
- 本地查错规则：计数或有限性检查失败即停止；100k 时保存模型与 replay，若检查集均分不高于零动作或平均净位移非正则暂停该进程，先复核失败轨迹。该规则不是社区及格线。末点还需审核健康满局且净前进的比例，不能仅凭均分宣称稳定。未验证从磁盘逐步复现续训。
- 使用独立 uv 项目完成锁定后，从仓库根目录运行 `uv run --locked --project baselines/hopper-v5 python baselines/hopper-v5/train.py --algo sac --out runs/hopper-v5-p2a-sac-s201-20261227`；另一进程将算法名和目录内的 `sac` 均换成 `td3`。首次先各用 `--smoke` 和独立新目录检查 60 步，烟测不计入开发成绩。已有目录拒绝覆盖。各进程分别写入解析配置、版本、代码指纹、训练与评价 CSV、快照和状态。按开发结果报告，不作为正式多种子实验。

## 完成后复算

只在本地可信的运行目录中加载已完成的快照。使用[复算入口](../../baselines/hopper-v5/analyze.py)核对清单、输入文件、解析配置和实际版本，再复算 200 个训练检查点和 204 行评价。下面以 SAC 为例，TD3 将三个 `sac` 都换成 `td3`。输出必须是 `runs/` 下的新目录。

```sh
uv run --locked --project baselines/hopper-v5 python baselines/hopper-v5/analyze.py \
  --algo sac --run runs/hopper-v5-p2a-sac-s201-20261227 \
  --out runs/hopper-v5-p2a-audit-sac-s201-20261227-recheck-01
```

`curve.csv` 对应开发曲线。`replay.csv` 重放零动作、100k、开发集最佳与末点各 32 局，检查每步动作范围、终止原因和原始回报。`audit.json` 汇总检查结果。若出现从全部健康前进降至不足 50 局的区间，`drops.csv` 记录首次回落、区间最低局数和下一次 50／50 的时间。`entry_loss` 是回落前一点评分减去回落点评分，可以为负。没有恢复的区间保留空值。这是事后描述，不改动训练或验收条件。
