# 2026-12-03：研究基线与诊断基础

## 实际变更

- 补齐 AGENTS 与 CLAUDE 入口，建立 docs 六模块及导航。
- 整理 CORE3、Envelope、Sutton/CBP、Lyle/InFeR 等文献的结论边界，形成研究蓝图。
- 建立奖励模型漂移、偏好条件休眠和新目标学习能力的可证伪假设；尚未验证。
- 实现无第三方依赖的目标阶段、缺失奖励协议、二叉树、精确效用参照、固定随机策略 smoke。
- 添加边界与数学参照测试，以及入口行数、文档模块和 Markdown 路径链接检查。

## 验证

本地 Python 3.9.6：

- `PYTHONPATH=src python3 -m unittest discover -s tests -v`：15 个测试全部通过。
- `PYTHONPATH=src python3 -m cmorl.smoke --seed 0 --output runs/smoke.json`：成功生成三个阶段的可见转移与独立精确评估，无训练更新。
- `python3 scripts/check_docs.py`：通过，检查 13 份编写文档，AGENTS.md 为 50 行。

未执行正式训练、论文 benchmark 复现或性能比较；没有将测试通过解释为研究假设成立。

## 限制与后续

无神经网络、学习训练、replay、CORE3 复现或正式 benchmark 结果；自定义树仅用于接口诊断。当前目录未初始化 Git，也未安装依赖或自动化门禁。优先开发 replay 与完整奖励下的向量 Q 基线，再接入奖励补全和拟合探针。
