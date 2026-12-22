# RRE-only 旋转候选共识选择：实现/审计记录（2026-12-19）

- 文件：`idea-stage/RRE_CONSENSUS_SELECTION_PLAN_20261219.md`、`figures/rre_consensus_flow.png`、`experiments/freereg_swapview/eval_rre_cluster_selection.py`、`RRE_CONSENSUS_SELECTION_RESULTS_20261219.md`、输出 `output/freereg_swapview/rre_cluster_selection_ind56_v2.json`。
- 范围：dev56 冻结 56 对（7 scene×8）、冻结 plus=D4(13)+Structural(13)=26 槽；仅用候选旋转计算 `S_cons(R_i)=Σ_j exp(-0.5(theta_ij/10°)^2)` 选 top1；无平移精化、无训练、无 GT 进选择、无阈值分类；GT 只在离线 `eval_ours_pair` 使用。
- 已按上一轮评审（threads `01a28d8c-a56c-7a31-a11f-435f7bbfd188` 与最终 `01a28d93-4ba2-75d0-83e2-d0bf93b3ad2a`）加固：
  - 56 唯一 ID/7 scene 各 8 对/候选文件 ID 集合一致；每 pair 13+13 槽；`valid_T`、候选平移 `[-2,2]^3`、int rank/index/group/src_rank 校验；基线完整 metrics 必需并重算与旧 selection 一致；reference 两组指标完整性严格校验（无静默跳过）。
  - 基线 metrics 与 fixed high27 IDs 在评分前独立保存；新方法选择/评测异常隔离，不清空基线/reference；非有限分数置 `-inf` 不可选，全非有限记方法失败并记录有效候选分数数；GT 读取/评测独立 try；固定 56 分母。
  - 高27 pooled 与 scene-macro 统计分开标注；逐 scene 有效数与参与场景数上报；p 探索性未校正；成功判据使用原始未舍入值并记录更强目标未达。
- 最终评审修复：新增 evaluation_complete（基础设施/GT评测异常不得宣告成功）；基线/参考指标完整性+NaN/标志校验、reference pool/index/T 与重算指标校验；high27 锁定断言恰好27且主判据用 scene-macro（pooled仅描述）；保存26槽分数/有限性/来源/rank/错误；计划与图严格 RRE<5>两基线(≥30/56)、RRE<10≥52/56；重复旋转/自项/并列/原平移/σ超参数披露。
- 结果核对：meta `infra_errors=0, new_selection_errors=0, new_metric_errors=0, evaluation_complete=true, high27_locked_n=27`；56/56 pose_valid；7 scenes×8；预注册 6 项被检判据全部通过，更强目标高27≥14/27<5°为13/27未达。
- 披露：只声称 RRE 改善；次要 RR .3393 vs plus_f1 .3929、bad48 vs43、RTE .220 vs.198 未改善；dev56 开发集探索、非独立确认、p 未校正、σ=10° 固定；相机链 P0/proxy≠D3 等限制不变。
- 附：第二轮 `eval_rre_selection.py` 结果作为负结果留档 `RRE_SELECTION_RESULTS_20261219.md` / `rre_selection_ind56_v1.json`；未用于本轮主结论。
