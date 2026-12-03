# 2026-12-03：本地训练追踪、配置、绘图与 FTN-7 接入

## 实际完成

按用户要求开始下一阶段，并先补实验记录能力。新增 [SPEC-006](../specs/006-experiment-tracking.md) 和 [操作指南](../runbook/experiment-tracking.md)，对应 SPEC-005 的 D1，不执行 GitHub 发布或其他开源工程计划。

- `configs/diagnostic.toml`、`configs/ftn7-pilot.toml`：严格 TOML 输入，CLI 显式覆盖；未知字段拒绝。
- `tracking.py`：实现配置/哈希、逐更新 CSV、阶段事件、TensorBoard、状态/产物 manifest，以及可选源码快照/阶段 checkpoint/逐偏好详情。初版默认全量保存，随后按用户反馈调整为轻量默认，详见下节。
- `experiment_cli.py`：在线入口默认建立自动命名的新目录；旧 `--output` 保留摘要副本，不再只有结束时 JSON。直接 `run(config)` 仍仅返回内存结果。
- `ftn.py`：固定官方来源、SHA-256、AST 字面量数据解析、FTN-7 目标日程和坐标映射；外部文件不执行。
- `FTNVectorQ`、`TableRewardMemory`：坐标状态、目标 ID/偏好 GRU、四层共享 MLP、每目标动作输出头和跨阶段奖励表；target 支持软更新。
- `analysis.py`、`cmorl-plot`：新 run/旧 JSON 导出指标长表、按 seed 聚合，生成 PNG/SVG/PDF；配置不兼容、重复 method/seed 和旧 JSON 的逐更新日志请求拒绝。
- 训练状态包含模型、target、优化器、replay、奖励模型/表格、CBP 统计与 RNG，恢复后可继续相同更新；当前没有自动断点 CLI。

通过 `uv add` 声明 TensorBoard、tomli-w、matplotlib 并更新锁文件；来源/许可见 [vendor](../vendor/README.md)。MLflow 只查阅本地方案，未安装；未接入 W&B 或上传记录。

## 实际短运行

固定数据缓存：`runs/assets/core3-ftn-17473bc2-20261203/fruit_data.py`，19,868 字节，SHA-256 为 `82ece1eb4cadb3e631be9ad98d8abf48c91887e1d4336a8043597ac65e99ff44`。它只放在忽略目录，本项目源码未内置奖励表。

三种方法使用 `configs/ftn7-pilot.toml`，seed=0，五阶段各 210 步，总计 1050 环境步、735 次 Q 更新、共享宽度 64：

| 目录 | 方法 | 四层累计替换次数 | 状态 |
| --- | --- | --- | --- |
| `runs/ftn7-tracked-20261203-none/` | 基线 | 0 / 0 / 0 / 0 | completed，5 个阶段 checkpoint |
| `runs/ftn7-tracked-20261203-redo/` | ReDo | 43 / 45 / 52 / 83 | completed，5 个阶段 checkpoint |
| `runs/ftn7-tracked-20261203-cbp/` | CBP | 208 / 208 / 208 / 208 | completed，5 个阶段 checkpoint |

这里的累计数可包含同一单元的多次替换。短运行只验证正式环境接入和轨迹保存，不用于判断方法优势或塑性恢复。

图表与表格在 `runs/analysis-ftn7-20261203/`；旧的可训练奖励编码器三组 JSON 已单独导出到 `runs/analysis-legacy-20261203/`，不与 FTN 或冻结版本混合比较。PNG 已目视检查，图中标注单 seed 与阶段目标集合变化；颜色在浅/深主题均通过 dataviz palette validator，使用固定线型、标记、图例、端点标签和 CSV 表辅助辨识。

本地启动 TensorBoard，仅绑定 127.0.0.1:6006；`/data/runs` 实际返回以上三个 FTN run。终端命令和重启步骤在操作指南中。

## 用户反馈后的默认缩减

以下记录第一次缩减时的状态；随后用户要求使用 Git，源码快照功能及开关已移除。新规则见 [本地版本与实验准备](2026-12-03-git-experiments.md)，旧 run 保留。

用户指出每次运行保存的内容过多，尤其是 sources。检查三个旧 FTN run：每组 sources 有 27 文件、约 321 KB；阶段 checkpoint 约 1.6 MB，完整 summary 约 1.4 MB，含权重直方图的 TensorBoard 约 1.1 MB。全量归档作为日常默认过重。

因此默认只保留解析配置、代码文件哈希/已有 Git 信息、逐更新 CSV、训练事件、评价汇总 CSV、TensorBoard 标量与简短阶段摘要。`snapshot_sources`、`checkpoints`、`weight_histograms`、`detailed_evaluation` 均默认 false，CLI 支持显式开启。summary 不再重复完整曲线和偏好明细，旧 `--output` 仍可明确导出兼容格式。

用同一 FTN 配置重新验证 `runs/ftn7-light-20261203-none/`：从旧基线 40 文件、5,229,308 字节减至 7 文件、379,232 字节，约减少 93%。新运行没有 sources、checkpoints 或完整评价 JSONL。旧三组运行保留，未删除任何历史产物。代码哈希可以识别版本但不能恢复旧代码；正式结果优先用已提交版本，需要保留未提交代码时再显式启用快照。

## 验证

- `uv run --locked python -m unittest discover -s tests -v`：最终 48 项通过，包含新增的轻量默认行为测试。
- 新增验证覆盖 FTN 数据/坐标/全部路径与 mask、表格保持、日志开关数值一致、CSV/TensorBoard 对齐、checkpoint 的相同后续更新、异常/中断状态、旧记录不覆盖和统计边界。
- 三组 FTN CLI、数据获取 CLI、旧 JSON 绘图 CLI、新 run 绘图 CLI 均实际执行。
- `uv lock --check` 通过；文档检查通过，共 24 份文档，两份入口逐字节一致、各 77 行。

## 边界与偏离

SPEC-006 描述的能力已实现，checkpoint 仅阶段末保存且没有自动 resume；这不是未声明偏离。强制结束进程无法保证最后状态写盘，已有文件和失败记录保留。

FTN 环境已正式接入，但完整 CORE3 复现仍未完成：pilot 预算/宽度、即时表格更新、固定 epsilon、偏好分布及额外偏好重标注、逐转移更新、梯度裁剪等与上游不同。差异写入结果 limitations 和来源文档。HV/SP、拟合分叉、正式长训练、多种子统计与其余三个环境尚未运行。

同步维护 README、入口地图、架构、runbook、规格索引、源码核验和变更记录；AGENTS/CLAUDE 保持完全一致。
