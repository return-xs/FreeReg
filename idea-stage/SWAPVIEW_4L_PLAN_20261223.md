# SwapView-4L 实验方案（2026-12-23；F0 已跑，评审后修订）

## 研究动机
在 training-free 图像—点云配准中，源 RGB/DA3 场与目标点云场各自在原生视角观测，存在跨源稀疏/可见性不一致。用户澄清共有 4 个“跨源/跨视角结构场似然”候选，不能预设只保留两个，由调研和实验决定保留/删除：
1. `orig`：源 RGB/DA3 原生结构场 vs 目标 pcd 原生结构场（双向连续核）。
2. `srcview`：目标 pcd 按 `T⁻¹,K_s` 渲染到源相机视角 vs 源原生场（跨源同视角）。
3. `tgtview`：源 RGB/DA3 点云按 `T,K_t` 渲染到目标 pcd 相机视角 vs 目标原生场（跨源同视角）。
4. `crossswap`：`srcview pcd 场` 与 `tgtview rgb 场` 在共同坐标系中的互一致（跨源跨视角）。

## 子集选择
对非空子集 S⊆{orig,srcview,tgtview,crossswap}（15 臂）：
`J_S^a(T) = (1/|S|) Σ_{v∈S} log L_v^a(T)`，`S_D5 = J_S^sel + J_S^search`；等权、无 zscore/手工通道权重、无阈值分类；候选无关乘法常数不影响排序。

## 当前 F0 实现合同（必须显式记录，不得超范围宣称）
- 前三项：沿用旧 SwapView-3L raw 观测核（有向 `max(n·m,0)` 法向对齐，固定查询集合/分母，无填洞，radius=2 splat 后的 raw 支持）；旧 raw 最近邻核存在删除最近邻反例，固定分母只防分母缩小，不保证重渲染/遮挡/密度变化下不变。
- `crossswap`：固定 400/400 原始 ID 样本、uniform 质量 `w_i=w_j=1`、原始点云一次 kNN PCA 本征法向、**无向 `|n·m|`** 对齐、固定分母 `N_t*N_s`（非可见分母）、每原始 ID 可见性取 0/1，不复制/重分配质量，F0 raw 无填洞；`sel/search` 目前共用同一 log 值（非独立证据）。统计显著性 `w∈[0,1]` 尚未实现，属后续属性消融。
- 数值/失败：crossswap 用 log-domain（逐对 log-kernel + logsumexp）；正常数学下空可见或全零结构权重返回 `-inf`（`cross_status` 显式区分 ok/empty_visibility/zero_structural_weight/nonfinite/exception）；NaN/非有限显式记入 `view_errors`；逐 view 异常隔离；runner 预冻结 `meta.ids/scene_by_id`，缺失输入行按原 scene 补为固定分母失败行（含多 scene 宏平均/空 scene/全失败安全输出）。
- 相机/数据合同：`FourLLEngine` 显式记录 `K_s,K_t,H_s,W_s,H_t,W_t`（当前数据集两侧均 480×640；7Scenes K=585 来自代码常量 K7，ScanNet 从 manifest intrinsics 读）；helper/转换路径统一用各自尺寸，`from_base_engine` 保留已有目标尺寸；P0 审计支持当前深度网格接口，但上游生成链未完全闭合；DA3 有单目尺度/图间误差，需分项诊断。
- 证据质量守恒（v4 前期评审）：固定分母≠质量守恒；固定 ID/质量；splat/插值/填充必须共享质量；粗格平均 depth/normal 会造不存在的平面，主方案为原始 ID 锚定 3D 测度。

## 填充合同（未实现部分，作为下一步）
- **F0 raw**：已实现于本轮冻结池实验；仅诊断。
- **F1 fill-for-estimation-only**：只改善已有原始观测点的属性估计；**不改原始 XYZ/ID/质量/原始可见性**，不新增独立证据；可影响属性分数（不能称零影响），不能直接修复 crossswap 的可见性支持。
- **F2 fill-soft-evidence**：填充点带 parent ID，满足 `Σ_{g,c: parent(c)=i} a^f ≤ m_i` 的质量守恒，重复 splat/插值共享质量；报告填充总质量占比、边界/遮挡/无支持/ID 块留出验证，不得用权重 floor 抬高可靠度；若控制不合格退回 F1/F0。
- **F3** 旧 fill-as-evidence 仅历史对照。

## 冻结池实验矩阵（本轮已完成 F0 首轮）
- 候选池：dev56 首池 56 对×13 候选；v3 dev 4 对完整池（37/36/37/37=147）；v3 7-scene 诊断 7 对×37。冻结池来自旧 3L 搜索，不能当各子集自身搜索后的端到端结果。
- 已做：
  - 15 子集同池比较 + 脚本生成 paired W/L/T vs orig；固定分母。
  - `crossswap` 分数分解（可见质量 vs 条件几何核）与 6 个 GT-free 选择器控件（orig/cross_full/vis_only/vis_t/vis_s/kernel_only）。
  - 变体控制（§3.2 RESULTS）：同 56 对/728 候选，同 ID/seed/候选 T，`summarize_variants.py` 合同校验（IDs 唯一、scene 映射完整一致、row.scene、meta.n、input、候选数/T）；主臂 normal directed、planarity 固定结构属性权重（无 floor）、density 100/200 嵌套样本、kNN 12/48；**追加探索臂** density600、directed+planarity；fast crossswap-only 与 full 一致由单测（合成）及 Codex 首个真实 pair 117 组验证；全部 728 候选有限。所有变体 RR .0536–.1071、RRE≥13.3，均远低于 orig .2857/5.783；未调默认。planarity 是平面性结构属性，非校准可靠度/D3 显著性；kernel 反射/定向语义已记录。
  - 评审修复：log-domain、view 异常隔离、固定分母 error rows、显式相机合同、旧接口拒绝、20/20 单测（含 planarity NaN/zero/no-floor 与 full-fast 状态一致；快照单测用合成 200/k16，不代表全部真实候选）。
- 尚需（按顺序，先诊断再 F1/F2）：
  1. 已完成 normal/planarity/density/kNN 变体控制与局部 GT-vs-near-wrong（F0 GT 胜率 .603、0/56 local peak；见 RESULTS §3.3，属离线诊断，未进入选择）；尚需**专项**重渲染扰动/遮挡揭露/复制 ID/质量守恒对照与 2×2 桥接（绑定同一原始查询 ID、填充策略），区分 raw 稀疏、属性表示与 crossswap 机制；常规每候选重渲染不等于这些专项对照；不调固定权重/核尺度/阈值。
  2. F1 实现与单测（不改变可见性）；F2 实现与 parent-ID 质量守恒/留出单测；同冻结池复评。
  3. 完成控制/守恒检查后，对预注册全部 15 个子集/对照做同预算 D4/D5 端到端搜索（不以旧池排名筛赢家；统一初始化/种子/入池），再外部预先冻结、审计、非空确认 corpus（7S 排除 dev56 两侧 18 序列后剩 0/2629，当前无 7S 独立确认）。
- 成本口径：分别记录 D4/D5、渲染、核、crossswap 组件与批 wall；不把冻结池 wall 当端到端 FPS；当前为 training-free 迭代配准。

## KILL/GO 边界
- 若 crossswap/属性控件在冻结池不显示稳定 GT-vs-near-wrong 排序或 RR/误差改善，停止该扩展；不靠调权重/阈值/数据集参数凑 `.5424/.7324`。默认配置不改；未通过前不宣称 4 似然取舍完成。

## 决定（2026-12-23）
- 当前默认只保留 `orig`；`srcview`/`tgtview`/`crossswap` 暂不纳入默认（依据 RESULTS §6 的不稳定/负结果与局部判别诊断）。R1/F1/F2 与专项桥接保留为未来非默认研究，不阻塞当前默认取舍；默认配置未改，目标 `.5424/.7324` 未验证。
