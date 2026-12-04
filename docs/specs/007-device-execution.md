# SPEC-007：训练设备适配

日期：2026-12-04。状态：CPU 与 Apple MPS 已实测；CUDA 设备路径已实现，本机无 CUDA，尚未实测。

## 范围与覆盖

用户要求只做设备适配并调用 GPU 训练。本规格扩展 [SPEC-004](004-core3-neuron-recycling.md) 的执行设备与 [SPEC-006](006-experiment-tracking.md) 的设备记录，不改变任务、网络结构、采样、损失、替换规则或预算。不为使用 GPU 修改 batch、宽度、UTD 或开启混合精度。

`ProbeConfig.device` 和 CLI `--device` 接受 cpu、mps、cuda、auto，默认 cpu 以保持既有行为。auto 按 CUDA→MPS→CPU 的可用性选择，不代表性能优先；显式请求不可用的设备会报错，不自动换成 CPU。CLI 在创建 run 前解析设备。用户后续明确以同配置实测速度选择执行设备，本次小 FTN 选择 CPU；换模型或 batch 后重新测量，不假定任一后端始终更快。

## 设备与数据边界

- Q、target、神经奖励模型、训练输入、偏好和索引位于所选设备；动态新增目标头先按原 CPU RNG 初始化，再迁移到共享层设备与 dtype。
- 树环境、replay、表格奖励记忆和回收器的年龄/效用/选择控制保留在 CPU。回收器只把激活与出边的汇总量送回 CPU，参数、Adam moments 和 target 切片操作在对应参数设备上执行。
- 替换随机数继续使用独立 CPU generator，保持原有抽样顺序；先重采样全部入边，再清零全部出边。CPU 路径数值行为保持。
- 保存 CPU 与所选加速器 RNG，运行结束恢复调用方 RNG；checkpoint 可在相同设备重建，或显式 `restore_agent(state, device="cpu")` 重建。跨设备不承诺逐位相同。
- manifest 和摘要记录实际设备与模型参数设备；manifest 另记请求设备、设备描述和 MPS fallback 环境设置。设备计时前后执行同步，不把异步提交时间当作完成时间。

## 验收与限制

1. 显式不可用设备报错，auto 的实际选择被记录。
2. CPU 原有测试及历史 FTN 阶段末评价不变。
3. MPS 实际执行 GRU 前后向、动态扩头、在线更新、回收/优化器/target 切片和 checkpoint 恢复；测试不能只检查字符串。
4. 实际 FTN run 的模型参数设备为 mps:0，损失有限，回收确实发生。
5. 报告相同配置的真实耗时，不预设 GPU 更快。小网络与逐步交互会受到调度、同步和数据传输开销影响。

本轮不自动设置 `PYTORCH_ENABLE_MPS_FALLBACK`，不更换 GRU 实现或安装其他 Torch 版本。CPU/MPS 浮点差异可能经离散动作选择放大；同 seed 跨设备运行不是独立训练样本。

来源：[PyTorch 2.5 MPS](https://pytorch.org/docs/2.5/notes/mps.html)、[MPS API](https://pytorch.org/docs/2.5/mps.html)。实际验证和训练入口见 [设备接入记录](../changelog/2026-12-04-gpu-device.md)。
