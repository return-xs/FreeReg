# SwapView-TF 连续信号验证方案（2026-12-19，实验前预注册）

**用户目标更新**：不要求两侧都用上，只要存在连续、可复现的判别信号就是好事；不要引入各种阈值，保持连续变化。用户补充：这些失败 pair 没有足够明显的平面供 D4 贴合，因此容易丢失锚点。

## 1. 本轮只验证什么

- 只验证**仅源视角交换的连续结构一致性分数**（source-only），不要求双向融合，不修改 D4/D5/默认流程，不调阈值/权重。
- 不把当前阶段当方法确认；只判断：在独立固定新样本上，该连续分数是否显著更常把精确 GT 排在当前 TF_GLOBAL 错姿之前，且能否用支持/置乱/平移对照解释，以及它与“平面锚点弱”的关系。

## 2. 固定样本（运行前冻结）

`output/freereg_swapview/independent_pairs.json`：
- 7Scenes 2629 pair manifest 中，排除已见开发样本：named 6 + DUALPOSE p2b/p3/p4/p5 中的 34 个 7S pair_id，及这些 pair 对应的 62 个 source 图像文件。
- 每个 scene 剩余 pair 按 `md5(pair_id)` 升序，取前 8 个；得到 **56 对（每 scene 8 对，7 scenes）**。
- 这是“未见 pair/source 的固定诊断样本”，不是全量最终确认，也不用于调参；主结果不按 scene/RR 结果挑样本。

## 3. 固定评分（连续、无阈值）

- 同一 `experiments/freereg_swapview/swapview_common.py` 实现：
  - 原生源场 E_s 由 DA3 深度 `Ds` 在源相机计算；原生目标场 E_t 由目标点云 Q 在目标相机原始 z-buffer 渲染（不填洞）后 D1–D3 计算；
  - 候选位姿 T（source→target）。源视角交换：Q 以 `inv(T)` 投到源相机原始 z-buffer（不填洞），D1–D3 得 E_{t→s}(T)，与 E_s 在同一 coarse 网格（stride=4）比较；
  - 主分数：**去均值软 Dice**，高斯容忍 σ=2 coarse cells（连续；不进行任何阈值/二值化/删点/候选依赖归一化）；分母为去均值后的 L2 软 Dice；
  - 无 GT 用于计算分数。GT 仅用于离线计算 `GT vs ours` 排序及误差统计。
- 预注册主检验：在 56 对上 `S_source(GT) > S_source(ours)` 的 win rate（Wilcoxon signed-rank 及 per-scene win，作为小样本诊断，不作最终推广）。`ours` 为已存 `TF_GLOBAL_CONF_ADAP_V2.json` 的 T（image→cloud = s2t）。
- 预先固定的次要/对照（同一次运行，不用于挑主指标）：
  - σ=0/1/4 连续敏感性；
  - support-only 去均值 Dice（仅支持/置信图，不含边缘）、平滑后像素置乱、固定非循环平移、target-only、对称平均（参考）；
  - 按 ours RR 成功/失败分层（RR 来自既有 v2 compare，仅离线）；报告 win rate 和分数差分布。
- 平面锚点诊断：用既有 `failure_modes_diag.json` 的 source/target 结构描述（`lam_top`, `dir_ratio`, `w_mean`, `tr_med`, `w_ess` 等）作为平面/结构强度代理，检查 ours RR 成败、score gap 与这些代理的关系；明确其不是直接连通平面面积，不能做因果定论。

## 4. 通过/失败标准（预先固定）

- 先验关注：source-only GT>ours 的 win rate 是否高于 0.5 且有跨 scene 一致性；是否优于 support-only 和置乱/平移对照（至少主均值差方向一致），且 σ 连续变化不出现依赖临界阈值的突变。
- 若独立样本上 win rate 不高于 0.5、或 support-only/置乱能复现主要排序、或仅在某一个 scene 成立，则判该连续信号未验证，不进入方法集成；记录负结果，不调 σ/权重。
- 不论结果，保留所有 56 对输出，不用局部/事后子集替代整体结果。

## 5. 本轮不做的

- 不做训练、无 GT 推理、无阈值分类、无 RoMa/FreeReg 分支、不修改默认；不宣称确认评测；不把 6 named dev 结果当独立验证；未闭合相机链 P0 仍作为 caveat；“平面缺失导致锚点丢失”仅检验描述性关联，不声称已证因果。
