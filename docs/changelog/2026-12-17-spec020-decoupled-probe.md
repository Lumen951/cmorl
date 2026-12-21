# 2026-12-17：SPEC-020 分离接口与有界配对实验

本轮实现了 [SPEC-020](../specs/020-cbp-decoupled-refresh.md) 要求的预算、资格、选择与操作分离，并在六个可信 FTN-7 CBP 快照上完成阶段 A（选择信息）和阶段 B（刷新操作）的有界配对诊断。实验没有新增环境交互，没有启动长期训练，也没有改写或恢复停滞的 `agecorr` 批次。工作区仍未提交，两个实验 manifest 记录 `code.dirty=true`、源码文件哈希和输入快照哈希。

## 实现与默认路径

- `plasticity.py` 增加 `decoupled`、`selection_policy`、`refresh_operation` 与 `selection_seed` 配置字段；默认值分别是 `False`、`utility`、`both` 与 `-1`。`-1` 表示由训练种子派生独立选择 RNG（`seed + 1000003`），其余值显式指定。
- 新增 `plan_step`：年龄与效用更新后，以 `age > maturity` 的年龄合格池累加预算；门槛只生成候选掩码，不参与预算缩放。单层计划记录 `pool_count`、`candidate_count`、`gate_excluded_count`、`planned_count`、`shortfall`、`budget_before` 与 `budget_after`。计划数量从余额扣除，候选不足的差额记录为缺口并丢弃。
- 新增 `select_from_plan` 与 `_step_decoupled`；随机选择使用独立生成器，不消耗模型或初始化 RNG；效用排序采用稳定升序索引处理并列。`recycle_units` 增加 `reset_parameters` 与 `sync_target` 参数，默认值保持旧行为。
- `state_dict` 保存计划数、执行数、选择 RNG 状态与账目；`experiment_cli.py` 增加 `--cbp-decoupled`、`--cbp-selection-policy`、`--cbp-refresh-operation` 和 `--cbp-selection-seed`。
- 实现差异：在线 `RecyclerConfig.refresh_operation` 只接受 `both`、`parameters_only` 与 `state_only`；`none` 只由本地探针入口执行，避免在线路径把一次“选中但不操作”误记为刷新。

## 新增实验工具

- `src/cmorl/decoupled_probe.py`：按 `(state, action)` 分组划分 256 行拟合面板与 256 行留出面板；六快照各保存面板索引、哈希、偏好种子和唯一状态动作统计。采用 Avalanche `Naive` 完成固定全批拟合，样本 task label 恒为 0；训练与留出 MSE、terminal／非 terminal 与可见／补全标签误差、旧偏好输出漂移和独立特权策略 regret 分开记录。
- `scripts/audit_cbp_decoupled_panel.py`：运行前审计快照、面板和事件计划。
- `scripts/analyze_cbp_decoupled.py`：核验 manifest、产物哈希、面板无状态动作重叠、选择臂共同剂量、提案共享、计划账目与操作后的即时 Q 一致性，输出配对表、种子汇总和审计 JSON。
- `tests/test_decoupled_probe.py`：覆盖预算按声明池累积、门槛只过滤候选、随机选择独立复现、状态字典恢复、并列计数、参数切片、Adam 矩切片和保留的 `step`。

## 面板与事件审计

六个快照为种子 1、2、3 的阶段 4 与 5。每个快照的状态动作总数为 210–238，抽样后拟合面板包含 50–75 个唯一状态动作，留出面板包含 43–75 个，二者的状态动作交集为 0；每侧各 256 行，terminal 行为 19–46 行。审计文件为 `runs/spec020-panel-audit-20261217.json`。

阶段 4 的计划数量为每层 3，阶段 5 为每层 2；所有 24 个快照×层案例的候选池（270–466）都大于计划数量，因此本轮实际 `shortfall=0`、被放弃计划数为 0。门槛臂的候选数确实缩小，和 `utility` 的选择位置重叠均值只有 0.12（约 12%），说明门槛改变的是位置而不是剂量。候选不足与缺口丢弃路径由单元测试覆盖，本轮没有出现自然缺口。

## 阶段 A：固定操作，比较选择信息

运行目录 `runs/spec020-selection-20261217`，每层单次事件、四个选择臂，各分支从同一快照做 100 次固定全批更新；共 96 条臂曲线，24 个快照×层案例。分析目录 `runs/spec020-selection-analysis-20261217`。

- `utility` 相对 `random_eligible` 在三个种子上的最终留出 MSE 都更低，差值为 `+0.00356`、`+0.00385`、`+0.00579`（正值为随机臂减效用臂）；留出 AUC 也同向。与此同时，随机臂相对效用臂的平均最终旧任务 regret 增量更小，三个种子的差值为 `-0.0128`、`-0.0182`、`-0.0106`，说明旧任务保持没有和留出误差同向占优，固定旧偏好输出误差的种子方向也混合。因此保留为“有留出误差同向差异，但旧任务保持未同步改善”的结果，不写成选择信息已确认有效。
- `outgoing_gate_utility` 相对 `utility` 的留出 MSE 在种子 1 略好、种子 2／3 变差；`adam_gate_utility` 在三个种子都略差。两者都没有形成可重复收益。
- 所有臂在固定面板上的留出误差从第 0 步均值约 0.251 上升到末步约 0.319，说明这小面板过程主要反映拟合过度，不能把绝对误差写成策略恢复；结论只看同快照、同剂量、同提议的配对差。

## 阶段 B：固定选择，比较刷新操作

运行目录 `runs/spec020-operation-20261217`，分析与审计通过，共 96 条臂曲线。四个操作臂使用与阶段 A `utility` 相同的层、位置和共享全层提议；`none` 与 `state_only` 的即时 Q 变化均为 0，`parameters_only` 与 `both` 的即时 Q 变化相同，target 保持不变。

- `parameters_only` 相对 `none` 的最终留出 MSE 在三个种子都略低，差值为 `-0.000017`、`-0.000623`、`-0.000657`；效应量约 0.0004，远小于固定旧偏好输出漂移均值约 0.13。留出 AUC 只有种子 2／3 略好，旧偏好输出漂移方向混合，平均最终旧任务 regret 在种子 1 相同、种子 2 略好、种子 3 变差（均值 `+0.0232`，最差任务 `+0.0625`）。
- `state_only` 与 `none` 的留出 MSE 差量方向为 `+0.00112`、`+0.00069`、`-0.00067`，`both` 为 `+0.00050`、`-0.00058`、`-0.00028`，都没有跨种子同向优势。
- 因此阶段 B 没有满足“同一选择下出现稳定操作作用且旧任务保持没有被牺牲”的判断标准；不展开 `m_only`／`v_only`、状态路由或闭环训练。

## 验证与限制

- `uv run --locked python -m unittest discover -s tests -v`：134 项通过。原有 128 项保持不变，新增 6 项覆盖分离接口。
- 从 `HEAD:src/cmorl/plasticity.py` 动态加载整合前实现，与当前默认关闭路径在相同种子、模型和 30 步合成激活序列下比较 ReDo／CBP：事件、预算、替换数、年龄、效用、RNG 状态、参数、target 与优化器状态逐项一致。
- 两个实验目录均完成 manifest、产物哈希与协议核验；`avalanche_heldout_mse` 与直接计算末步 MSE 一致。
- 本轮只使用三个训练种子的六个快照，每个快照每层一次事件；层、阶段和单元只算种子内测量。固定面板的留出误差上升和旧偏好输出漂移都提醒，这些短程差值不能替代长期策略表现或未见新目标的证据。
