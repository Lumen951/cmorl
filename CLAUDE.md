# CMORL 开发入口地图

本文件是 Agent 的入口地图（≤120 行）。不放细节，只告诉你去哪里找。
AGENTS.md 与 CLAUDE.md 内容必须完全一致；修改时同步维护，检查命令见下表。

## 输出风格约束

句间连接不许省。两个判断挨着放时，如果第二句不是对第一句的直接延续，中间必须有一句话交代它们的关系。读者不应该需要自己猜两句话之间是转折、因果、还是补充。问题和回答之间同理：问题出现后，至少停一句话再展开回应。

修饰语不超过两层。一个名词前面的定语不超过两层嵌套。需要三层以上时，先把最内层的概念用一句话说清楚，再往外套。「用户行为数据分析模型优化方案」这类写法禁止出现。

同一段内，抽象概念做主语并搭配动作动词的句子不超过两句。「这个框架吞噬了…」「这条规则抓住了…」「这个机制驱动了…」——每一句单独看没问题，密集出现时读者的理解负担会累积。第三句起必须换成具体的人、事物或场景做主语。

写完后自检搭配。逐句检查名词与动词的搭配，问：这个搭配在日常口语里说不说？如果说不出来，换成说得出来的。每个字都认识但连在一起别扭的表述，就是需要换的。

## 仓库地图

```text
./                         # 唯一开发入口：持续多目标强化学习研究
├── pyproject.toml         # Python 包、依赖与 CLI 定义；统一使用 uv
├── uv.lock                # 可复现依赖锁；随依赖变更维护
├── .python-version        # Python 3.11；由 uv 管理项目 .venv
├── configs/               # TOML 实验输入；运行时保存完整解析参数
├── src/cmorl/             # 在线训练、实验记录、评估与 Avalanche 适配
├── tests/                 # 数据边界、数学参照与集成测试
├── scripts/               # 项目检查入口
├── docs/
│   ├── specs/             # 做什么：功能规格、patch 与验收
│   ├── changelog/         # 做了什么：变更时间线
│   ├── architecture/      # 怎么连接：接口、数据流与 ADR
│   ├── runbook/           # 怎么开发：约定、运行与踩坑
│   ├── vendor/            # 外部依赖、来源与版本记录
│   └── wiki/              # 中文研究笔记与未定案蓝图
└── runs/                  # 生成产物，不纳入版本控制
```

## 快速命令

在项目根目录执行；依赖变更使用 `uv add` / `uv remove`，随后验证锁文件。

| 操作 | 命令 |
| --- | --- |
| 安装已锁定依赖 | `uv sync --locked` |
| 测试 | `uv run --locked python -m unittest discover -s tests -v` |
| 环境与精确评估烟测 | `uv run --locked cmorl-smoke --seed 0 --output runs/smoke-uv.json` |
| Avalanche 奖励回归 | `uv run --locked cmorl-avalanche-probe --seed 0 --epochs 5 --output runs/avalanche-probe.json` |
| 在线神经元再生诊断 | `uv run --locked cmorl-core3-probe --method redo --output runs/core3-tree-redo.json` |
| 多任务年龄探针（SPEC-022） | `uv run --locked cmorl-age-retention --config configs/ftn7-age-retention.toml --seed 1 --output runs/example-age-retention-s1` |
| 本地训练轨迹 | `uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006` |
| 入口一致性、行数与文档链接 | `uv run --locked python scripts/check_docs.py` |

## 关键约定速查表

| 约定 | 一句话 | 详见 |
| --- | --- | --- |
| Python 与包管理 | 统一 uv、项目 .venv 与 uv.lock；不直接 pip 安装 | [运行约定](docs/runbook/README.md) |
| 开发前必读 | 先看 runbook，再读对应 spec 与架构 | [研发约定](docs/runbook/README.md) |
| 规格生命周期 | 蓝图先入 wiki；feature/patch/sunset 入 specs；替代内容双向指针 | [规格索引](docs/specs/README.md) |
| 上下文沉淀 | 变更、约定与架构分别落入对应模块，显式记录 spec 偏离 | [研发约定](docs/runbook/README.md) |
| Avalanche | 复用持续学习流、策略与评价；MORL 交互/目标更新由本项目适配 | [接入规格](docs/specs/003-uv-avalanche.md) |
| 数据边界 | 缺失奖励与零奖励不同；训练与特权评估分开 | [诊断规格](docs/specs/001-diagnostic-foundation.md) |
| 研究证据 | 遗忘与可塑性分别测量，不将烟测或代理指标写成结论 | [实验协议](docs/specs/002-experiment-protocol.md) |
| 实验记录 | 新 run 保存配置/代码/轨迹，训练与特权评价隔离 | [记录指南](docs/runbook/experiment-tracking.md) |
| 修改范围 | 当前工作区内开发；外部论文库只读；不隐式启动长期训练 | [研发边界](docs/runbook/README.md) |
| 外部资产 | 引入前记录来源、版本、许可证及用途 | [外部参考](docs/vendor/README.md) |

## 当前状态表

| 模块 | 状态与已具备能力 |
| --- | --- |
| 工程环境 | uv 管理依赖与入口；CPU/MPS 已实测，CUDA 待验；暂无 hooks/CI |
| 诊断基础 | 目标 mask、二叉树、精确效用与 regret、可复现 smoke |
| Avalanche 接入 | 固定奖励回归、FTN 固定偏好评价与隔离拟合；实际 Naive/插件指标 |
| 在线 MORL | FTN-7 宽 512、三训练种子、五阶段各 100,002 步的无回收/ReDo/CBP 长程对照完成（探索性）；完整协议及其余环境待接入 |
| 实验记录 | Git 记录源码；run 只保存配置/指标/哈希/标量，可选 checkpoint |
| 可塑性研究 | Q 共享层 ReDo/CBP、门槛与 SPEC-020 分离接口已接入；有界配对未确认方法收益，机制与新方法待研究；SPEC-022 六槽位多任务年龄探针已实现并完成校准与三种子探索（探索性）；SPEC-023 长循环配置与 101／102 的 24 循环历史扫描已完成，P2 待启动 |

研究问题见 [研究蓝图](docs/wiki/blue-print/CMORL研究路线.md)，开发顺序见 [README](README.md)，交接见 [变更记录](docs/changelog/README.md)。
