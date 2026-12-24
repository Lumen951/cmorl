# 2026-12-23：补入 EWC 与生长网络论文

用户要求把 EWC、CBP 与 Sutton 2026 年 8 月的生长网络工作抓取到 `docs/` 作为参考，已经缓存的论文不重复下载。

## 实际完成内容

- CBP 原文已在 `docs/vendor/papers/dohare2024-cbp/paper.pdf`，本轮未重新抓取。
- 新下载 `docs/vendor/papers/kirkpatrick2017-ewc/paper.pdf`：arXiv:1612.00796v2，2017-01-25，1,250,137 字节。PNAS 出版页面返回 403，因此缓存 arXiv v2，并在来源记录中注明不是版式 PDF。
- 新下载 `docs/vendor/papers/kong2026-growing/paper.pdf`：arXiv:2608.01475v1，2026-08-02，7,110,789 字节，标题 *Plasticity of Growing and Elastic Neural Networks in Online Continual Learning*，作者 Jeong Min Kong、Richard S. Sutton。
- `docs/vendor/papers/manifest.json` 与 [来源清单](../vendor/paper-sources.md) 增加两项的请求 URL、字节数与 SHA-256；缓存总计 10 篇、51,734,460 字节。
- 新增阅读卡 [EWC](../wiki/papers/ewc.md) 与 [生长与弹性网络](../wiki/papers/growing-elastic-networks.md)，更新 [论文索引](../wiki/papers/README.md) 的篇数、阅读顺序与本地路径，以及 [外部来源说明](../vendor/README.md) 的缓存篇数。

## 验证

下载文件检查了 `%PDF-` 头、`%%EOF` 结尾和 SHA-256；阅读卡内容来自本地 PDF 的定向核查，未复现论文实验。`uv run --locked python scripts/check_docs.py` 通过（123 个受管文件，AGENTS.md 78 行），`git diff --check` 无输出。

## 限制

EWC 只取得 arXiv v2，正式 PNAS 版式和页码未核对。两篇论文都没有引入代码，也没有据此得出新方法结论。
