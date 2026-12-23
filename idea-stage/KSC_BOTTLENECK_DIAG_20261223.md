# KSC-TF 最小原型瓶颈诊断与方案调整（2026-12-23，全量 2629）

## 实验
- 脚本 `experiments/freereg_ksc/diagnose_ksc_bottleneck.py`；输出 `output/freereg_ksc/diag_bottleneck_full2629.json`（wall 25.9s, 48 jobs）。
- 对同一 D4-KSC 候选 beam（32）离线比较：
  - `comb`：D5 token+point log 选 argmax；
  - `token`：仅 token 核；
  - `point`：仅点结构核；
  - `oracle_beam`（仅离线诊断，GT 选择）：beam 内是否含任一 RR1 候选 / 最佳 RRE。
- 无 GT 进入推理/选择；无新阈值/权重。

## 结果
| 选择/诊断 | RR | RRE mean° | RTE mean m | bad_pose |
|---|---:|---:|---:|---:|
| comb（当前最小 D5） | .0329 | 41.80 | .656 | 2596 |
| token-only | .0021 | 80.30 | 1.118 | 2626 |
| point-only | .0334 | 41.48 | .657 | 2598 |
| D4 beam oracle any RR1 | .0407 (107/2629) | — | — | — |

- beam 内任一 RR1 候选仅 **4.07%（107/2629）**；beam 内最佳 RRE 中位 14.59°。
- 因此当前瓶颈主要在 **D4-KSC 候选生成/KSF token 表示**：96% 样本 beam 内根本没有 RR1 位姿；D5 选择只再损失约 .8pp（.0407→.0329）。token-only 极差（.0021），当前 voxel-token 核不可靠；point-only≈comb（.0334），说明 D5 主体由点结构核主导。
- 正常数学下 `token+point` 是可解释的连续似然，但当前 token 观测/约束种子不成立，不能据 D5 调权重调尺度补救。

## 方案调整（保持单一路径、无阈值/无表型分支）
1. **暂停优化 D5 权重/核尺度**；下一步先修 **KSF 约束单元与 D4-KSC 种子**：
   - 不再用 voxel 质心作为刚性三角点（遮挡/量化漂移大）；
   - 改用稳定结构约束：可观测边/平面、真实交点、线面入射、内部间距/共享支撑；按约束类型定义最小解/增长树；
   - 保持固定预算/来源追踪/合法 SE(3)，无阈值分类。
2. **用 D4 oracle-beam 覆盖率作离线诊断门**（仅开发诊断，不进入推理）：在固定样本上先要求 beam 中出现足够 GT 可配准位姿，再评价 D5 选择；oracle 只作诊断，不作 GO 唯一证据。
3. **D5-KSC 暂不改架构**：保留统一固定分母 token+点结构连续似然；等 KSF/D4 可产生有效候选后，再对照 partial-observation visibility/occlusion 与点-only/token-only，不堆通道。
4. **不按失败表型分支/不调参数**；若改进 KSF/D4 后 oracle beam 覆盖仍低，则问题在约束表示/最小解设计本身，继续调整或停止该实现（不否定机制）。
