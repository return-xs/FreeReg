# 文献检索记录（统一入口）

本文件是项目唯一的文献检索流水记录，随代码库一起保存。论文本身不入库：解析后的笔记在
`research-wiki/papers/*.md`，总索引在 `research-wiki/index.md`；PDF 只留在本机
`research-wiki/pdf-library/`（已忽略）。

## 记录规则

每次检索后追加一行，写清：日期、渠道、查询式、返回条数/筛选结果、落盘位置。
不写“某篇论文很重要”这类无法复核的结论；结论写进对应的论文笔记或 idea 文档。

## 渠道

| 渠道 | 用途 | 备注 |
|---|---|---|
| arXiv API | 标题/摘要检索、新预印本跟踪 | 原始结果曾落盘到 `.scratch_lit/arxiv_results.json`（草稿目录，不入库） |
| Semantic Scholar | 引用关系、会议/期刊信息 | 由 `research-lit` 等技能按可用性调用 |
| OpenAlex | 开放引用、机构/基金信息 | 同上 |
| Gemini / Exa / Firecrawl / AlphaXiv / DeepXiv | 宽覆盖发现、单篇速读 | 由对应技能调用；不可用时跳过，不阻塞 |

## 检索流水

日期为记录日期；早期检索未逐条留日期，统一标为“早于 2026-12-06”。

| 日期 | 渠道 | 查询式 | 结果与落盘 |
|---|---|---|---|
| 早于 2026-12-06 | arXiv API | `all:"2D-3D matching" OR all:"2D-3D registration"` | 见 `.scratch_lit/arxiv_results.json`；相关论文已收入 `research-wiki/papers/` |
| 早于 2026-12-06 | arXiv API | `all:"image-to-point cloud registration"` | 同上；I2P 主线论文（FreeReg、CA-I2P、Hg-I2P、RayI2P、SparseGraph-I2P 等） |
| 早于 2026-12-06 | arXiv API | `all:"local geometric descriptor" AND all:"point cloud"` | 同上；局部几何描述子与匹配相关工作 |
| 早于 2026-12-06 | arXiv API | `all:"density" AND all:"point cloud registration" AND all:"descriptor"` | 同上 |
| 早于 2026-12-06 | arXiv API | `all:"zero-shot point cloud registration"` | 同上；免训练/零样本配准相关工作 |
| 2026-12-05 | arXiv API + 人工核对 | Ex-Sim(3)-Reg 原文与其对比方法 | 笔记：`research-wiki/papers/an2026_exsim3_2d3d_pruning.md` |
| 2026-12-05 | 人工核对 | SC²-PCR、MAC（极大团）、RANSAC-P3P、SparseGraph-I2P | 笔记：`chen2022_sc2pcr_second_order.md`、`zhang2023_registration_maximal_cliques.md` 等 |
| 2026-12-06 | 人工核对 | 候选生成/描述子排序方向（多假设、验证器、图匹配） | 结论写入 `idea-stage/IDEA_REPORT_20261206_candidate_ranking.md`；相关笔记见 `research-wiki/papers/` |

## 当前规模

- 论文笔记：141 篇（`research-wiki/papers/`）
- idea 记录：12 条（`research-wiki/ideas/`）
- 实验记录：1 条（`research-wiki/experiments/`）
- 索引：`research-wiki/index.md`（由 `research_wiki.py rebuild_index` 重建）

## 新增检索时

1. 先在本表追加“日期 / 渠道 / 查询式 / 结果落盘”。
2. 每篇新论文在 `research-wiki/papers/` 建一个 Markdown 笔记（创新点、模块作用、未解决问题、失效场景、可借鉴点）。
3. 重建 `research-wiki/index.md`。
