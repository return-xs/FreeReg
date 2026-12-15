# Gap Map

_Field gaps with stable IDs._

编号规则：`G-xx` 一旦分配不再复用；状态为 `open`（本材料未证明已解决）、`partial`（有部分证据/部分方法覆盖）、`closed-for-us`（对我们的设定已被阴性证据排除，不代表领域已解决）。

来源缩写：`MAP` = `research-wiki/lit/feedforward-i2p/README.md`；`PAPERS` = `research-wiki/papers/<slug>.md`；`EXP` = `实验树.md` / `refine-logs/`。

---

## G-01 真值对应是否进入候选池（候选召回）

- 问题：在冻结特征 + 固定区域/邻域下，真值 2D-3D 对应是否已经出现在候选池里；缺失比例是多少。
- 为什么重要：不训练时，选择器只能在池内选；池外缺失无法靠事后评分补回。
- 证据：
  - `MAP` §11.2、§13.1：项目失败对里“池缺失”约 490 对（ScanNet 347 + 3DMatch 143），约为“选择错误”170 对的 2.9 倍。
  - `PAPERS/an2025_topi2p_explore_opendomain.md`、`bie2025_graphi2p_imagetopoint_cloud.md`：结构/拓扑方法的目标之一就是提高跨域候选质量。
  - `PAPERS/zeng2017_3dmatch_learning_local.md`、`choy2019_fully_convolutional_geometric.md`：冻结描述子的训练域限制。
- 状态：`open`。需要把“池缺失”和“池内但评分找不出”分开定量（`MAP` §11.2 第 1 条）。
- 相关实验：`EXP` Anchor v2/v3（0/36）、候选池诊断（`output/freereg_hybrid_weight/`）。

## G-02 冻结表示下的真假边可分性

- 问题：冻结特征给出的 2D-3D 对应，真边与假边的代价分布是否可分。
- 为什么重要：若 AUC 接近 0.5，任何基于代价的剪枝/选边/OT 都缺少信号。
- 证据：`MAP` §13.1：真假边代价 AUC 3DMatch 0.546、ScanNet 0.660；top-1 精度 9.5%/20.2%。
- 状态：`partial`。已测“现有代价不可分”；未测“换一种冻结表示后是否可分”。
- 相关实验：`EXP` 评分/融合、部分 OT、结构选边（均阴性）。

## G-03 预测几何的整体尺度误差 vs 局部形状误差

- 问题：单目深度误差里，多少是整体尺度/偏移（可被相似变换吸收），多少是局部形状失真（不能）。
- 为什么重要：前者不值得做复杂方法，后者才是 I2P 的真难点。
- 证据：
  - `MAP` §11.2 第 2 条：KITTI 深度比值 1.06@0–5 m → 0.62@40–80 m（项目诊断）。
  - `huang2026_depthi2p_generalized.md`：用尺度不变深度一致性做位姿检索。
  - `haitman2026_cgenreg_trainingfree_point.md`、`an2026_hgi2p_bridging_modalities.md`：预测几何/虚拟点云的桥接路线。
- 状态：`open`。项目只做过整体二次标定（阴性），未单独测局部形状误差。
- 相关实验：`EXP` 深度比值诊断、逐对二次标定。

## G-04 投影歧义与区域尺度不一致

- 问题：同一图像块对应一条视线上的多个 3D 点；固定像素块在不同深度覆盖不同物理尺度。
- 为什么重要：只要坚持“patch ↔ 点”的对应形式，这两类歧义就必然存在。
- 证据：
  - `PAPERS/al2026_rayi2p_learning_rays.md`（ICLR 2026）：把 patch 改成射线，明确绕开两类歧义。
  - `PAPERS/li2023_2d3dmatr_2d3d_matching.md`：多尺度金字塔处理尺度歧义。
  - `PAPERS/yao2023_quantityaware_coarsetofine_correspondence.md`：点集与图像块数量不匹配。
- 状态：`open`。领域有参数化层面的解法（射线），但没有免训练版本。
- 相关实验：无（本轮未做）。

## G-05 真实重叠、可见性与非同步输入

- 问题：不可见/非重叠区域没有正确对应；非同步帧进一步放大这个问题。
- 为什么重要：冻结模型容易把“同场景”当成“同可见部分”，错误约束会持续进入求解。
- 证据：
  - `PAPERS/ren2022_corri2p_deep_imagetopoint.md`：对称重叠区域检测。
  - `PAPERS/li2025_implicit_correspondence_learning.md`：几何先验引导的重叠检测。
  - `PAPERS/bie2025_graphi2p_imagetopoint_cloud.md`：明确讨论非同步帧。
  - `PAPERS/li2026_zil_zeroshot_imagetolidar.md`：非同步 + 跨数据集零样本。
- 状态：`open`。免训练的重叠/可见性估计未系统验证。
- 相关实验：`EXP` 三态可见性代价（阴性）。

## G-06 粗语义相似 → 精确空间定位

- 问题：预训练语义特征把相似物体聚在一起，但不区分重复实例和像素级位置。
- 为什么重要：I2P 需要的是空间精确对应，不是语义检索。
- 证据：
  - `PAPERS/wang2023_freereg_imagetopoint_cloud.md`：扩散对应“粗但稳健”。
  - `PAPERS/peng2025_ldfi2p_learning_discriminative.md`：弱纹理/低几何变化区域特征不可分。
  - `PAPERS/edstedt2024_roma.md`：通用匹配特征的邻域证据。
- 状态：`open`。需要按“语义 vs 几何”分层评估，而不是只看总体 IR。
- 相关实验：`EXP` 图像-only / FCGF-only / 融合的对照（图像 2/24、几何 2/24、融合 3/24）。

## G-07 跨传感器/跨数据集的输入规范

- 问题：相机内参、LiDAR 安装高度、点云密度/尺度差异，是否必须先归一化才能用冻结表示。
- 为什么重要：不训练时不能靠数据适应，只能靠输入规范。
- 证据：
  - `PAPERS/li2026_zil_zeroshot_imagetolidar.md`：相机内参归一化 + LiDAR z 轴归一化。
  - `PAPERS/seo2025_bufferx_towards_zeroshot.md`：球度自适应体素 + 密度感知半径 + 逐 patch 尺度归一化。
  - `MAP` §6：综述把“数据生成/多模态/半监督”列为开放问题。
- 状态：`partial`。点云—点云/图像—LiDAR 有证据；单图—独立点云的免训练规范未验证。
- 相关实验：`EXP` BUFFER-X 36 对诊断（阴性/有限）。

## G-08 位姿可信度与弃配

- 问题：什么时候应该拒绝输出位姿，而不是强行给一个错解。
- 为什么重要：在低重叠/重复结构/深度故障下，错误位姿比“拒绝”危害更大。
- 证据：
  - `MAP` §13.1：支持度 top-1 AUC 0.926/0.890/0.926；弃最低 20% 后 80% 覆盖率准确率 0.981/0.996/0.960；但作为排名项无效。
  - `cegc2025_overlap_confidence.md`：重叠置信。
  - `ransac_scoring2025_reality_check.md`：RANSAC 评分校正。
- 状态：`partial`。有正信号，但没有跨域校准和统一指标。
- 相关实验：`EXP` 支持度消融（support_w=0 与 0.02 完全相同）。

## G-09 推理预算内的覆盖/精度权衡

- 问题：增加候选、视角、搜索次数能提高覆盖，但会超出 3× FreeReg 预算。
- 为什么重要：前馈式配准的卖点之一是速度；方法一旦重型化就失去意义。
- 证据：
  - `MAP` §11.2 第 6 条；`PAPERS/al2026_rayi2p_learning_rays.md`（0.11 s 单次前馈）。
  - `EXP` 3× 速度约束。
- 状态：`open`。缺少统一口径的整链耗时比较。
- 相关实验：`EXP` 各方向的速度核算不完整。

## G-10 评测协议与“零样本/免训练”口径

- 问题：RR 阈值、训练/测试划分、是否用目标 RGB、是否同帧、是否大规模预训练，各论文不一致。
- 为什么重要：跨论文比较容易被口径差异误导。
- 证据：`MAP` §2.2、§12.1、§15；`PAPERS/li2026_zil_zeroshot_imagetolidar.md`（明确训练量）。
- 状态：`open`（社区规范问题）。
- 相关实验：无。


---

## 跨文献批判新增（2026-12-06，来源 `research-wiki/lit/cross-paper-critique/README.md` v2）

> 复核后修订：多数“变量”其实已被研究，不能称领域忽略；以下只保留“在冻结 I2P 链路上仍缺”的部分。G-14 与 G-22 是竞争假设。

### G-11 候选集合缺什么才导致筛选与求解失败

- 问题：覆盖率、正确对应数量、空间分布、几何一致性，哪一项决定成败（合并原候选召回/筛选/IR-RR 三条）。
- 证据：项目池缺失 ~490 对、Anchor v2/v3；GMOR 外点比例实验；SC²/MAC 一致集；CoFF 空间集中。
- 状态：`open`（已有部分答案，缺冻结 I2P 联合测量）。

### G-12 特征对齐是否等于判别（margin）

- 问题：正确对应相对“最强错误对应”的间隔，是否比平均距离更能预测 IR/RR。
- 证据：`kabra2026_mixed_diet_makes`；FreeReg 粗语义 vs 精确几何；项目真假边 AUC 0.55/0.66。
- 状态：`open`。

### G-13 弱纹理/重复结构下语义与几何的贡献分解

- 证据：`peng2025_ldfi2p_learning_discriminative`、`wang2025_crossmodal_feature_fusion`、`authors2026_glass_geometryaware_local`。
- 状态：`open`。

### G-14（竞争假设 A）免训练与训练式差距随域差扩大

- 证据：FreeReg 历史结果；GraphI2P/GLASS 表内有 FreeReg 对照但条件不一致。
- 状态：`open`（与 G-22 并列，二者只能有一个成立或都不成立）。

### G-15 2D-3D 对应的可识别性理论

- 证据：`al2026_rayi2p_learning_rays`（投影歧义）、`clerc2026_hotpot_optimal_transport`（已标定双目的射线退化）、`bangerth2025_estimating_using_information`（线性反问题的信息密度，不是配准定理）。
- 状态：`open`（理论空白）。

### G-16 描述子可分性 → 位姿误差的传播界

- 证据：项目真假边 AUC；`lit/pose-score/` 的不确定性 PnP 专题（无 I2P 实例）。
- 状态：`open`。

### G-17 置信度的校准与弃配

- 证据：`narnhofer2024_posteriorvariancebased_error_quantification`（要求同分布）；`cegc2025_overlap_confidence`；项目支持度 AUC 高、线性重排无效、未校准弃配有效。
- 注意：校准映射拟合属于数据拟合；弃配不改变完整分母成功率。
- 状态：`partial`（有正信号，无跨场景与校准验证）。

### G-18 OT 在 I2P 中的假设

- 证据：`cheng2025_cai2p_channeladaptive_registration`（Sinkhorn）、`partialtransport2023_registration`（部分 OT 处理质量不守恒）。
- 更正：OT 不要求代价对称或双随机；Chen 2025 的连续二次正则性不适用离散描述子匹配。
- 状态：`open`。

### G-19 冻结表示下哪些改动能改变候选

- 证据：FreeReg/DepthI2P 已用冻结表示建立对应/搜索空间；项目未验证换哪种冻结表示能改善候选池召回。
- 状态：`open`。

### G-20 位姿验证信号的判别力

- 证据：项目渲染验证阴性（1/16）；`anon2024_mafree_i2p`、`huang2026_depthi2p_generalized`。
- 状态：`open`（需先测“同一样本真假位姿”的 AUC，门槛待定）。

### G-21 统一评测协议与排序敏感性

- 证据：`chen2026_ggpt_geometrygrounded_point`（对齐后指标）、`kocur2026_depth2pose_posebased_benchmark`（评价口径）、`wang2025_crossmodal_feature_fusion`（IR 低 RR 高）。
- 状态：`open`。

### G-22（竞争假设 B）免训练与训练式差距随域差缩小

- 证据：GraphI2P/GLASS 表内对照；共同瓶颈（深度、重叠）可能主导跨域结果。
- 状态：`open`（与 G-14 并列）。

### G-23 候选召回、置信度校准、IR-RR 关系的报告缺失（限定）

- 证据：本轮笔记范围内少见；但 SC²/MAC 报过一致集、Depth2Pose 报过评价、ZIL 报过分项消融，不能称领域没人做。
- 状态：`open`（报告规范）。

### G-24 动态/非刚性场景

- 证据：多数 I2P 假设静态；Dutta 博士论文、`yang2025_piecewiseicp_efficient_robust`。
- 状态：`open`。

### G-25 未知内参与非同步采集

- 证据：`li2026_zil_zeroshot_imagetolidar`、`bie2025_graphi2p_imagetopoint_cloud`。
- 状态：`partial`（训练式有处理，冻结 I2P 未验证）。

### G-26 极端外观（透明/反射/强光/雨雾）

- 证据：`authors2026_glass_geometryaware_local`、`zeng2025_temporal_lineshifting_structured`。
- 状态：`open`。

### G-27 大尺度室外稀疏 LiDAR 与嵌入式实时

- 证据：GLASS KITTI RTE 1.54 m、1.382 FPS/12.1 GB；RayI2P 0.11 s；项目 3× 约束。
- 状态：`open`（不预设“无法低于 1 m”）。
