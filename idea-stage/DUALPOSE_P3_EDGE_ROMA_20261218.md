# P3 pilot：RoMa 在两侧 D1–D3 结构边缘深度图上的对应可行性（2026-12-18）

**问题来源**：用户观察到同一 pair 重叠区域在相机视角与点云侧得到的是不同的结构边缘权重（一侧强/一侧弱），旋转贴合时重叠结构的边缘常有一侧不完整；但直接看两侧结构边缘深度图仍能人工找到对应部分。因此询问：该信息能否帮助优化？更直接地，冻结 RoMa 能否直接在两侧结构边缘深度图上做对应？

**动机**：TF_GLOBAL D4/D5 用两侧独立权重的乘积 `wP_s² * wP_t²` 计分，若同一物理结构在源侧（DA3 深度）和 target 侧（cloud 渲染 + fill-confidence）边缘权重不一致，真正对应会被低权重侧压低；但边缘场的空间布局仍可能被跨模态密集匹配器读出。本 pilot 直接检验“source D3 edge map ↔ target D3 edge map”是否包含可用跨侧对应，以及是否能作为与 RGB↔depth 分支互补的提议来源。

**实现（training-free；无 GT/标注/ROI 推理；无 FreeReg 分支/特征/缓存）**：
- 边缘图：与 notebook §3.5 完全相同，源侧 DA3 深度与 target 侧 cloud 渲染深度各自执行 `local_features(D,K,stride=2)` → `plane_mixture` → `continuous_edge_field`，得到 D3 `edge_score` 2D 网格；将连续值线性缩放为 0–255 灰度三通道图（不做裁剪阈值/归一化调参）。
- 匹配与几何：冻结 MatchAnything-RoMa（symmetric、resize_by_stretch，与 P2b 相同 frozen forward），取 A→B dense 主峰 `warp[:, :Wg]` + certainty；固定预算 5000 概率采样（无置信度阈值）；target 像素通过确定性 z-buffer 原始点 ID 表 `render_depth_ids` 绑定原始 target cloud 3D 点（support 外 null 剔除）；用与 P2b fixed 相同的 threshold-free 连续 Cauchy 鲁棒 solver（P3P 256 提案、768 子集评分 top8、Adam 250 步、sigma=16px，固定分母+负深度软惩罚）；统一输出 `T_cloud→image`。
- 代码：`experiments/freereg_dualpose/prep_edge_maps_pilot.py`、`p3_roma_edge_pilot.py`；输出：`output/freereg_dualpose/edge_maps_pilot*`、`p3_roma_edge_pilot.json`、`p3_roma_edge_corr.npz`。固定样本同 P2：6 点名失败 + 14 hash 对照。

**结果（固定 20 对，micro 与 scene macro 分开；GT 仅离线 v2 评测）**：

| 分支 | 20 对 RR | scene macro RR | scene-median RRE 宏平均 | RTE 宏平均 | bad_pose | IR(valid) micro | FMR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| **P3 edge-map RoMa** | **9/20 = .450** | **.4524** | 10.23° | .265m | 16/20 | .299 | .950 |
| P2b fixed RGB↔render-depth RoMa | 12/20 = .600 | .5833 | 7.685° | .204m | 16/20 | .498 | 1.000 |
| A 现有 TF_GLOBAL | 3/20 = .150 | — | — | — | — | — | — |
| raw（外部对照） | 12/20 = .600 | — | — | — | — | — | — |

- 分组：P3 named6 RR **2/6**（`55d`、`698` 成功；与 RGB↔depth 分支相反，后者 55d/698 失败）；hash14 RR **7/14=.500**。P3 RR 成功 9 对中 5 对仍 bad_pose=True。
- **互补性**：P2b(R) 与 P3(E) 成功集合重叠 6 对，R-only 6 对、E-only 3 对；**union R∪E = 15/20 = .75**（R 单独 .60，E 单独 .45）；R∪E∪A 仍 15/20；若把 raw 也作为外部对照，raw∪R∪E=18/20=.90。E-only 成功例子：`55d`(R 失败/E RR1 4.56°/.162m)、`698`(E 7.79°/.163m)、`0ed09` stairs(R/E 均 raw/ours 失败)。
- 失败差异：`c91d`/`cf3b`/`0b88`/`eb5` 等 R-only；`0b88` 在 E 上甚至 138°/6.04m，说明 edge map 配错也能自洽，需要跨分支验证/评分。
- 速度：RoMa dense forward 平均 .243s/pair（GPU0）+ CPU solver 1.975s/pair（模型加载另计）；与 P2b 同量级。
- 未闭合：本 pilot 仍用 RoMa 官方 `attenuate_cert`/sigmoid 而非 raw `gm_cls`；Ks/Kt 相机链未审计；20 对非总体估计；P3 依赖源 DA3 边缘场形状（不是完全尺度无关），仍需在 90 对 B0/B1 验证。

**结论（对用户问题的直接回答）**：
1. **能**：冻结 RoMa 确实可以在源/目标两侧 D1–D3 结构边缘深度图上找到跨侧对应，并产生有效 2D–3D 位姿；虽然单独精度和 RR 低于 RGB↔depth 分支（.45 vs .60），但两者成功集明显互补（union .75），且能救回 RGB↔depth 分支失败的 `55d`、`698`。
2. **这个信息如何帮助优化**：它支持把“边缘权重两侧不对称”视为**跨侧证据校准/融合问题**，而不是继续强制两侧权重乘积：可直接把 edge-map RoMa 作为独立对应/提案分支（Branch C 或 Branch B 的另一种输入表示），进入多分支候选池；也可用 edge-map 对应作为结构目标中真实重叠结构的软对应证据/重加权来源。注意简单乘积或简单两路打分仍不可靠（P2c 已验证 D4/D5 偏好错姿、自洽分数偏自身）；下一步需在 90 对固定块验证 edge-map 分支的增益、与 RGB↔depth 分支的互补性、raw gm_cls/无阈值契约和候选评分。
