# 研究论文原文与来源记录

获取日期：2026-12-04。用途：本地只读研究，配套 [中文阅读卡](../wiki/papers/README.md) 与 [下一阶段计划](../wiki/blue-print/目标切换与可塑性研究计划.md)。

## 缓存与版本

PDF 位于被 Git 忽略的 `docs/vendor/papers/`，每篇单独建目录，下载时使用新目录并拒绝覆盖。下载过程没有执行论文或上游脚本，没有向外部发送私有研究内容。每份响应均检查 `%PDF-` 文件头、末尾 `%%EOF` 和大小上限，并计算 SHA-256；这属于文件格式与指纹检查，不代表复现过论文结果。

本地 `docs/vendor/papers/manifest.json` 保存请求 URL、实际响应 URL、Content-Type、字节数、哈希及状态。Nature 请求包含出版方的 cookie 提示跳转参数，但返回内容通过 PDF 头尾检查；C-CHAIN 官方镜像返回 `application/octet-stream`，也按文件内容检查为 PDF。稳定来源 URL 列于下表，不以临时跳转参数作为引用。

| 缓存 ID | 保存版本 | 下载来源 | 字节数 |
| --- | --- | --- | ---: |
| `li2024-core3` | IJCAI 2024 正式版，9 页版本入口 | [IJCAI PDF](https://www.ijcai.org/proceedings/2024/0490.pdf) | 839873 |
| `lyle2022-capacity` | arXiv:2204.09560v2；ICLR 2022 论文 | [固定版本 PDF](https://arxiv.org/pdf/2204.09560v2) | 3863474 |
| `dohare2024-cbp` | Nature 2024 正式版，DOI 10.1038/s41586-024-07711-7 | [出版方 PDF](https://www.nature.com/articles/s41586-024-07711-7.pdf) | 9163939 |
| `sokar2023-redo` | ICML 2023，PMLR 202 | [正式版 PDF](https://proceedings.mlr.press/v202/sokar23a/sokar23a.pdf) | 5202110 |
| `lyle2023-plasticity` | ICML 2023，PMLR 202 | [正式版 PDF](https://proceedings.mlr.press/v202/lyle23b/lyle23b.pdf) | 6622445 |
| `lyle2024-disentangling` | arXiv:2402.18762v1，2024-02-29 | [固定版本 PDF](https://arxiv.org/pdf/2402.18762v1) | 6428677 |
| `tang2025-churn` | ICML 2025，PMLR 267 的官方资产镜像 | [论文页面](https://proceedings.mlr.press/v267/tang25g.html)、[镜像 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tang25g/tang25g.pdf) | 4921667 |
| `liu2025-expansion` | arXiv:2410.07994v3，2025-06-02；ICLR 2025 论文 | [固定版本 PDF](https://arxiv.org/pdf/2410.07994v3) | 6331349 |
| `kirkpatrick2017-ewc` | arXiv:1612.00796v2，2017-01-25；PNAS 2017 正式版见 DOI 10.1073/pnas.1611835114（出版方页面返回 403，未取得版式 PDF） | [固定版本 PDF](https://arxiv.org/pdf/1612.00796v2) | 1250137 |
| `kong2026-growing` | arXiv:2608.01475v1，2026-08-02 | [固定版本 PDF](https://arxiv.org/pdf/2608.01475v1) | 7110789 |

缓存中每个 ID 下的文件名均为 `paper.pdf`。以上十篇总大小为 51,734,460 字节，约 49.34 MiB，不包含 manifest。EWC 与 growth 两篇于 2026-12-23 补入，其余八篇于 2026-12-04 获取。

## SHA-256

| 缓存 ID | SHA-256 |
| --- | --- |
| `li2024-core3` | `d1820e4dbf0c11828828ed4782463dd364c60a0fff98bc907125604e7d637f07` |
| `lyle2022-capacity` | `396e4d2a941b8fbfb67d1b09eed62e513e44466493c793b352187f04f1ecd701` |
| `dohare2024-cbp` | `273b70522c1c428744b1e9abf2f7523c08845a2d5ecb3ee0959c825eefdadccd` |
| `sokar2023-redo` | `01f9edf6f7519b024359ad6413cc2e7d444acbf4362231b220c09f7260c505f0` |
| `lyle2023-plasticity` | `31f0c32b4ca88bc7099cff46d4880bcf779aeff4dd1783c76076774cd152b9b4` |
| `lyle2024-disentangling` | `815b00d9d87eb371ef001d8798ea6fe7ee173b46a2b486b99902e5750b82b7b8` |
| `tang2025-churn` | `2e1d555ba0509fc23d72efa18fe728f2e9b1ae4734a94652e244f070f0f0d3e2` |
| `liu2025-expansion` | `a356bb9cc1a9cd2d1141c83dfc5bd75c419fef3a83f93b090b1cb0cf61a051cc` |
| `kirkpatrick2017-ewc` | `5e181839191ab4582da2b5ff9666f5222e40b8b8d2f1cdf4fa7100b3a58d7a29` |
| `kong2026-growing` | `fb764e56adcae5ce54906557af94392dda138521b91222d9f037fa6bf8b167ed` |

## 版权、版本与引入范围

各原文版权与使用条款以论文和来源页面为准；本次未统一完成各版本的再分发许可核验，因此全文仅作本地缓存，不随 Git 分发。项目只维护原创阅读卡和来源元信息，没有引入上游实现，也没有据论文下载推断代码许可证。

CBP 缓存采用 Nature 的《Loss of plasticity in deep continual learning》，不是较早题为《Maintaining Plasticity in Deep Continual Learning》的 arXiv 版本；二者的作者表和实验版本不能混写。Disentangling 缓存采用明确的 2024 预印本版本，另有 [PMLR 274 页面](https://proceedings.mlr.press/v274/lyle25a.html)；会议与出版年份应按具体版本核对，不沿用讨论中的未核实会议信息。

CORE3 这里只下载公开正式论文。其奖励资产、代码来源及尚未发现仓库级许可证的情况仍以 [CORE3 核验记录](core3.md) 为准，论文可下载不构成重分发代码或奖励资产的授权。
