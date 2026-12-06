# 实验进度：逐阶段诊断（2026-12-05）

| 阶段 | 状态 | 证据 |
|---|---|---|
| 研究动机、四阶段定义、流程图 | 完成 | `refine-logs/DIAGNOSTIC_PLAN_20261205_loststage.md`；`idea-stage/figures/loststage_diag_20261205.png` |
| 外部评审（方向+代码） | 完成：REVISE | gpt-6-astra max，线程 `01a24484-6fb1-7530-bde2-d51d2168356c`；要求先修定义/汇总并做每库一对复现检查 |
| 冒烟（3DMatch 12 对，orig/multi） | 完成 | `output/freereg_multires/diag_smoke/`；池 0.740、top1 0.118、互选 0.016、剪枝 0.002 |
| 复现检查（每库一对） | 通过 | `output/freereg_multires/diagnose24/repro_check.json`：pps/kept/top1 与上一轮保存一致，阶段包含关系成立 |
| 正式 24 对（3DMatch 12 + ScanNet 12，orig/multi） | 完成 | `output/freereg_multires/diagnose24/summary.md`：3DMatch 池 0.740、top1 0.1185、互选 0.0158、剪枝 0.0021；ScanNet 0.615/0.1987/0.0302/0.0077 |
| 成功样本对照（每库 4 对） | 未做（按评审：只有要声称失败特有才需要） | — |
| 结果归档、实验树、知识库 | 完成 | `refine-logs/EXPERIMENT_RESULTS_20261205_loststage.md`；`实验树.md`；`research-wiki/experiments/freereg-loststage-20261205.md` |

## 口径

- 有效源点：源评测深度有效，与上一轮 top-1 指标同一集合。
- 正确目标：目标评测深度有效，GT 变换后距离 < IR 阈值。
- “池”是完整目标关键点集合（约 1,400），不是 top-N 候选池；top-N 由 rank≤1/5/10/16 体现。
- 真值只用于标签；不进入匹配、互选或剪枝。
