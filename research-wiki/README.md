# Research Wiki 目录规范

只放 Markdown 笔记与索引；临时抓取、检索原始结果、工作清单、日志一律不放这里。

```text
research-wiki/
├── index.md                 # 自动生成的论文/idea/实验索引
├── LITERATURE_RETRIEVAL.md  # 唯一的检索流水（日期、渠道、查询式、落盘）
├── library-2026.md          # 2026 模块库清单（原 library-2026.tsv）
├── log.md                   # 研究过程日志
├── gap_map.md               # 领域空白与稳定编号
├── query_pack.md            # 常用检索式集合
├── NOTE_TEMPLATE.md         # 论文笔记模板
├── papers/                  # 每篇论文一个 .md
├── ideas/                   # 每个 idea 一个 .md
├── experiments/             # 每个实验一个 .md
├── lit/                     # 按专题组织的文献综述（每个专题一个 README.md）
├── graph/edges.jsonl        # research_wiki.py 维护的关系图，勿手工改
└── pdf-library/             # 本机 PDF 库，不入 git
```

规则：

- 论文笔记统一放 `papers/`，文件名用 `作者年份_短标题.md`。
- 专题综述放 `lit/<主题>/`，正文写在 `README.md`，子笔记用 `.md`。
- 不再新增 `.tsv`、`.json`、`.log`、`tmp_*`；检索原始结果用完即删，查询式记入 `LITERATURE_RETRIEVAL.md`。
- 图片不存仓库；需要图时按脚本重新生成。
