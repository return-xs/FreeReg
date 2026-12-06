# freereg_partialot（方案阶段，尚未实现）

本目录对应 2026-12-04 的方案三研究方案：用部分/非平衡最优传输替换 `utils.utils.nn_match.find_corr(mutual=True)`。

**当前状态**：只有设计说明，没有可运行代码。按 `AGENTS.md` 的规约，正式实现时先从 `FreeReg/pipeline/` 复制一份到本目录，再只改匹配算子；不得在 `pipeline/` 原地修改。

## 计划中的文件

| 文件 | 作用 |
|---|---|
| `partial_ot.py` | 代价归一化、top-k、dustbin、Sinkhorn、软边阈值、回退 |
| `driver.py` | 三库/三臂驱动，保存边、位姿、OT 统计 |
| `diag_split.py` | Phase 0：互选丢 vs 剪枝丢拆分诊断 |
| `README.md` | 本文件 |

## 不改的东西

特征、PCA、0.5/0.5 拼接权重、深度、τ=0.3 剪枝、RANSAC/PnP、三专家选择。

## 设计要点

- 代价：现有平方 L2，逐对除以中位数。
- 稀疏：每源 top-k=16。
- 方法：增广 dustbin + 非平衡 Sinkhorn（ε=0.05、λ=0.5、50 次）。
- 输出：质量阈值 + 每源最多 2 条 + 总量 ≤5000；交回原剪枝/求解。
- 回退：不收敛、有效质量 <10%、边数越界时用互选。
- 无训练、无新权重、无梯度。

## 关联

- 方案：[`idea-stage/IDEA_REPORT_20261204_partialot.md`](../idea-stage/IDEA_REPORT_20261204_partialot.md)
- 提案：[`refine-logs/FINAL_PROPOSAL_20261204_partialot.md`](../refine-logs/FINAL_PROPOSAL_20261204_partialot.md)
- 计划：[`refine-logs/EXPERIMENT_PLAN_20261204_partialot.md`](../refine-logs/EXPERIMENT_PLAN_20261204_partialot.md)
- 流程图：[`idea-stage/figures/plan3_partialot_20261204.png`](../idea-stage/figures/plan3_partialot_20261204.png)
- 文献：[`research-wiki/lit/cross-domain-ot/README.md`](../research-wiki/lit/cross-domain-ot/README.md)
