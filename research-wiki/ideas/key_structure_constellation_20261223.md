# Idea: Key-Structure Constellation Hypothesis Generation (KSC) — novelty check (2026-12-23)

## Local literature survey
- 本地 corpus：`research-wiki/papers/`（290 篇 md）与 `research-wiki/LITERATURE_RETRIEVAL.md`；本轮针对 `key structure / geometric primitive / partial overlap / occlusion / image-to-point-cloud / spatial relation / constellation` 重新核对。
- 直接相关/最接近：
  - `jiao2026_g2ia_instance_aware.md`：学习式实例感知候选重排；使用 source instance mask 裁剪投影 target geometry 做 shape/layout 验证。不同：学习式、多视图检索/候选重排、非 training-free 6DoF 假设生成。
  - `an2026_hgi2p_bridging_modalities.md` / `hg_i2p2026_heterogeneous_graph.md`：学习式 2D/3D 区域异构图匹配。
  - `sg_reg2025_scene_graph.md` / `xie2024_sg_pgm.md`：学习式场景图/partial graph matching 与语义-几何节点；依赖语义与训练。
  - `planareloc2026_planar_relocalization.md`：学习式平面基元跨模态重定位；`zfloc2026_geometric_primitives.md` 零样本 BEV 线/圆基元最小解算器（非同域多视图）；`padloc2026_sparse_geometric.md` training-free 稀疏几何（接近，但为楼层/平面场景且非单帧 RGB→无色点云全局 6DoF）。
  - `graffmatch2022_lines_planes_graph.md`：同模态 3D 线/面 affine Grassmannian 不变量 + 最大团 + 最小二乘；`strlpose2024_dual_graph.md` 学习式线/点双图；`ranade 1906.05888` 线交点约束稀疏 3D 配准（同模态/已知线对应）。
  - `parte2026_plane_assisted.md`：学习式平面上下文兼容图配准；`pesto2026_limited_overlap.md`：有限重叠结构元/统计形式。
  - `wang2024_zeroreg.md`：对象场景图消歧但多视图彩色点云、学习式。
  - `sam6d2023.md` / `foundationpose2023.md` / `freeze2023.md`：学习式 mask/instance + pose 验证/重排。
  - occlusion/instance-boundary 系列（`modot2025_occlusion_boundary_depth.md`、`twinsurface2021_occlusion_depth_completion.md`、`calib_anything2023.md`、`p2orm2020.md`）：学习式/深度补全/遮挡关系验证先例。
- 检索环境记录：2026-12-23 尝试 arXiv API 定向查询（key structure/geometric primitive/partial overlap/occlusion/constellation/image-to-point-cloud）连续 429/timeout，未有新 fetch；原始尝试输出 `output/key_structure_constellation_lit_arxiv.json`；本结论仅基于本地已落盘 corpus，不声称覆盖最新未索引工作。

## What is already known
- 线段/平面/角点图与最小解/几何哈希是经典几何配准工具；线面图匹配已有同模态先例。
- 学习式 instance/scene-graph/partial graph matching 已能做对象/关系对应与候选重排。
- 遮挡边界/深度补全/instance boundary ownership 已有学习式先例。
- Training-free 的单帧 RGB→无色点云全局 6DoF 中的“关键结构 token + 空间关系星座 + 遮挡部分-整体匹配 + 结构星座驱动候选生成”在当前本地检索中未见直接同设工作；但不能宣称首创，需以**training-free、无色目标不对称、人眼观察流叙事、结构化候选生成与部分观测匹配**定位。

## Differentiation / novelty claim (candidate)
1. 把**结构纯度/遮挡归属**与**空间关系星座**作为候选生成的驱动，而不仅是后验评分/重排（区别于 G2IA/SG-Reg 学习式重排、PlanaReLoc 平面重定位、MVF 多视图场搜索）。
2. **结构化候选生成**：由 2/3 key-structure token 星座直接解最小位姿，并按明确几何歧义（轴向旋转/平面翻转/深度方向/重复结构）分支生成候选，替代 MVF 式多视图/多路候选堆叠；候选可解释且数量由结构与歧义决定。
3. **遮挡不对称的部分-整体结构匹配**：允许单侧片段 token ↔ 另一侧完整结构，以结构骨架/边交点/局部标架匹配并以部分支撑验证，不惩罚未重叠背景；区别于稠密场/整块区域平均和需完整 mask 的验证。
4. **注视-复查（focus-recheck）**：假设由少数星座生成，随后投影预测邻近结构验证/回吸，失败换星座，直接映射人眼流程。

## Risks / unresolved
- token 提取（RGB DA3 结构模糊、目标稀疏）是首要瓶颈；必须先测共同结构 token 召回。
- 关系图组合爆炸/错误关系导致候选爆炸；需固定预算、最小星座与关系剪枝，不能退化为 MVF 穷举。
- “忽略非共同背景”可能把错误假设下的不匹配合理化为 clutter；必须有双向共同结构支持/关系冲突惩罚和成功-失败对照。
- 仍须遵守 no training / no threshold classification / no GT inference / uniform fixed-denominator evaluation；候选池 oracle recall 只作离线诊断。


## Correction after external review (2026-12-23)
- 设计审查（Codex gpt-6-astra max）：MAJOR；研究问题值得继续，但原 v1 需修正。已同步到 `idea-stage/KEY_STRUCTURE_CONSTELLATION_IDEA_20261223.md` v2：
  - pair_6980 当前 MVF RR0 RRE13.92/RTE.684 bad；pair_cf3b 当前 MVF RR1 RRE6.20/RTE.119 bad（不能说 MVF 无有效候选）；旧诊断数字来自旧 TF-Global 结果。
  - 不预设“不纯区域稀释”为唯一瓶颈；竞争解释包括渲染/填充表示损失、DA3 偏差、评分排序偏差。D2 K/entropy 不是共同结构数/纯度直接测量。
  - 已有 E14/E0c/IVR-C/SSCOF 已包含关系图/最小解/星座/部分匹配/复看；必须有新增机制：部分观测约束状态 + 约束增长假设树 + 遮挡公平验证，不能改名重做；SSCOF M0 负结果和有向遮挡归属无增量须披露。
  - 删除片段质心稳定、可见比例已知、三轴总决定 SE(3)、镜像作为合法旋转等不成立假设；最小解按约束类型；平面退化与结构退化区分；离散歧义 vs 连续未定自由度分开，固定预算实际展开数；验证需固定证据/原始支撑去重/独立验证/源 2D vs DA3 3D 对照/等成本复看。
  - 文献校正：ZeroReg 不简单算学习式必需 3D 训练（有单视图/对象关系）；FreeZe 为预训练模型 training-free 位姿并处理对称；PROSE 是 training-free 对象图提出刚体候选（双侧 RGB 差异）；GraffMatch 是核心视角依赖几何对照；PlanaReLoc 需机制比较；补 PPF 与 SparseGraph-I2P。
  - 阶段 0 定位约束丢失 + 阶段 1 生成器×验证器 2×2，oracle recall 不作 GO 条件；纯度/遮挡只是消融，不作为失败退路。
