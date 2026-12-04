# 2026-12-04：MPS 设备适配与 GPU 训练

## 实际实现

用户明确要求调用 GPU，并进一步限定只做设备适配后训练。硬件检查：Apple MPS 可用，CUDA 不可用；继续使用 uv 锁定的 Torch 2.5.1。新增 [SPEC-007](../specs/007-device-execution.md)，没有改变 FTN 任务、模型结构、学习规则或预算。

新增 `devices.py` 负责显式设备选择、同步、设备元信息及 RNG 隔离。在线训练支持 `--device cpu|mps|cuda|auto`，默认 CPU；指定不可用 GPU 报错。网络、训练张量和动态输出头使用所选设备，回收参数/Adam/target 的切片匹配其所在设备。环境交互、表格记忆与回收统计控制在 CPU，不声称所有程序都运行在 GPU。

checkpoint 保存加速器 RNG；可信文件可用 `torch.load(path, map_location="cpu", weights_only=True)` 读取，再以原设备或 `restore_agent(state, device="cpu")` 重建。当前仍没有自动 resume CLI。

manifest 记录请求设备、实际设备、参数设备及 MPS fallback 设置；摘要也保存实际设备与模型参数设备。运行计时前后同步所选设备。源码不复制到 run，仍使用 Git 版本和文件哈希。

## 验证与同配置短运行

- 完整测试 61 项通过，包括 6 项在本机 MPS 实际执行的网络、回收和在线集成测试，无设备测试跳过。
- CPU FTN 基线的全部阶段末评价与适配前保存的结果逐项完全相同。
- 正式 FTN 数据上执行两次相同设置的 CBP 入口验证：seed 0、每阶段 210 步、总计 1,050 环境步、735 次更新，宽度 64、batch=32。

| run 目录 | 设备 | 训练墙钟 | 各层累计替换 | 最终全集 regret |
| --- | --- | ---: | --- | ---: |
| `runs/ftn7-cpu-device-check-20261204-cbp` | cpu | 1.614 秒 | 208/208/208/208 | 2.641471 |
| `runs/ftn7-mps-smoke-20261204-cbp` | mps | 23.409 秒 | 208/208/208/208 | 2.641471 |

MPS run 已 completed，Q 和 target 参数均为 mps:0，未启用 CPU fallback。两次是设备验证，不是两个独立种子；本次相同末值不能推广成所有跨设备训练均逐位一致。这些开发 smoke 启动于提交前，manifest 保留 dirty=true，不冒充干净版本的正式实验。

这次小模型/小 batch 的 MPS 短运行明显比 CPU 慢，因此不能宣称设备适配已经实现加速。按用户明确要求，后续训练仍使用 MPS；本轮不通过扩大 batch、增宽网络或改变更新规则去追求吞吐，以免改变实验条件。CUDA 路径尚无实机验证。

## GPU 训练入口与预算

在设备改动提交、工作区干净后，使用现有 [校准配置](../../configs/ftn7-calibration.toml) 执行同一基线的 MPS 训练。范围为 none、seed 1、五阶段各 14,000 步，总计 70,000 步、69,685 次更新，宽度 64、batch=32。没有自动扩展为三方法、多种子或 500k 步正式实验。

```sh
uv run --locked cmorl-core3-probe \
  --config configs/ftn7-calibration.toml --device mps \
  --ftn-data runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py \
  --method none --seed 1 \
  --run-dir runs/ftn7-mps-calibration-20261204-none-s1
```

以上目录保存本次 GPU 训练的实际状态与轨迹；状态和完成进度以 manifest 为准，只有 completed 后才报告末值。已有的 CPU 70k 校准保留，不能将跨设备重复作为新增独立种子。

相对规格无算法或预算偏离；本次只扩展执行设备。文档、入口一致性与锁文件检查在提交前执行，GPU 训练独占新的输出目录，不覆盖历史产物。
