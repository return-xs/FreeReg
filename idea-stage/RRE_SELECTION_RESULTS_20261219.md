# RRE-only 粗位姿选择（第二轮：软最近邻法向 / 平移最大化相关峰）结果（2026-12-19）

- 背景：按用户澄清，TF-Global 粗位姿阶段只做 RRE，不做平移精化。冻结 dev56 plus 26 槽池（D4+Structural）上 oracle min RRE<5 为 51/56，而 plus_f1 选中 29/56；27 个 RRE≥5 对中 22 个池内已有 RRE<5 候选。
- 计划/图/代码：`idea-stage/RRE_SELECTION_PLAN_20261219.md`、`idea-stage/figures/rre_selection_flow.png`、`experiments/freereg_swapview/eval_rre_selection.py`；输出 `output/freereg_swapview/rre_selection_ind56_v1.json`（评审 thread `01a28d8c-a56c-7a31-a11f-435f7bbfd188` 指出该脚本异常隔离/非有限分数/输入校验问题；本轮结果 0 error、全有效分数，但该脚本不作为后续主线；新共识脚本已按评审加固）。
- 两个预注册选择器（固定 top-1，连续、无训练、无 GT；`rot_corr_max` 是 lag 网格上对平移取 max 的旋转评分，并非连续平移精确 max）：
  - `rot_nn_normal`：RRE<5 **26/56 (.464)**，RRE<10 44/56 (.786)，RRE mean 18.41°/median 9.60°；高27中 9 降到<5、17 降到<10；未达判据。
  - `rot_corr_max`：RRE<5 **31/56 (.554)**，RRE<10 46/56 (.821)，RRE mean 10.97°/median 6.00°；高27中 11 降到<5、18 降到<10；未达判据（RRE<10 低于基线 52/56，mean 变差）。
- 同池冻结基线：`plus_d5` RRE<5 29/56 (.518), RRE<10 52/56 (.929), mean 5.717°/median 5.258°；`plus_f1` 29/56, 52/56, 5.678°/5.197°；RR/RTE/bad 仅次要字段。
- 结论：这两个选择器均未通过预注册 RRE-first 判据；不调参、不挑最优。随后第三轮改用候选旋转共识（见 `RRE_CONSENSUS_SELECTION_RESULTS_20261219.md`）。
- 限制：dev56 开发集探索、p 探索性未校正；相机链 P0/proxy≠D3 等限制不变。
