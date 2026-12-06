# Idea Discovery 报告（2026-12-04，方案一/方案三新方向）

**方向**：在冻结推理链与免训练跨模态表示都已阴性之后，按 AGENTS.md 方案一（近两年顶会即插即用模块）与方案三（从算子层瓶颈做跨领域迁移）重新定方向。
**日期**：2026-12-04
**Pipeline**：research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline
**状态**：证据收集与流程审计材料已就绪；方向决策待 gpt-6-astra（max）返回后填写。

## Executive Summary

（待外部评审返回后填写：主方向、关键证据、下一步。）

## 研究动机

FreeReg 是免训练前馈图像—点云配准基线：源 RGB 经 ZoeDepth 得伪深度，RGB 与目标原生深度分别走冻结扩散特征与冻结 FCGF 几何特征，逐对 PCA、0.5/0.5 拼接、双向互最近邻、τ=0.3 尺度剪枝、一次 RANSAC SE(3)。过去数轮把冻结推理链上的工程改造逐条试完：

- 评分/融合：三专家、固定/动态权重、深度分档、三态可见性、plain 截尾，全量最多 +2 对，多数净亏；
- 剪枝/种子/免对应搜索：失败对真边本来就少（3DMatch 中位 1/14.5、ScanNet 4/20），8 种子并集救回 <5%，粗网格搜索 1/16；
- 选择器：cost-only 部分 OT 5/24、结构感知谱匹配 3/24（与无结构、打乱结构打平）；
- 跨模态表示：ControlNet 生成伪 RGB 单源 38/60、融合 52/60（baseline 57/60）；冻结 Utonia tiny 替换几何分支 24 对 0/24、60 对 1/60。

算子层诊断把瓶颈收窄到“候选池缺失”：室内约 490 对池缺失，是选择错误（约 170 对）的 2.9 倍；24 对同口径 726 条互选真边，τ=0.3 剪枝后只剩 197 条；真/假边代价 AUC 只有 3DMatch 0.546、ScanNet 0.660。缓存诊断显示“理想几何”能救到 19/24，说明下游能用好几何，限制在几何分支/候选质量。因此下一方向必须改变“候选质量”，而不是再加一层选边规则。

## Literature Landscape

见下节分类。完整 70 篇索引在 `research-wiki/`；本轮新增 UniCorrn（CVPR 2026）与 GLASS（preprint）两篇直接相关的 2D-3D 配准工作。

### 免训练图像—点云配准

FreeReg（baseline）、DepthI2P（深度检索）、MaFreeI2P（免匹配位姿检索）、ZIL（零样本图像—LiDAR）、π²（简单 2D-to-3D）、C-GenReg（多视角一致几何→图像生成 + MASt3R + 概率融合）、GRIP（高斯渲染桥）、ReFineR（点溅射精修）、RARE（零样本精修）、FounRef（冻结单目先验 + 稀疏锚点度量精修）。这些工作大多在“已有候选”上做检索/精修/融合，没有正面解决本案的候选池缺失。

### 训练式图像—点云配准

2D3D-MATR（2D-3D 匹配 Transformer）、ICL++（隐式对应 + 由粗到细）、CA-I2P（通道自适应 + 全局最优选择）、GraphI2P（图学习对应模式）、Hg-I2P（2D/3D 异构图交互）、GLASS（法向增强图像特征 LGE + 图分布一致性 GDC）、UniCorrn（统一 2D/3D 对应 Transformer）、RayI2P（射线束回归位姿）、Mask 2D-3D（双掩码自编码）、OCA（ODE 跨模态注意力）、Diff2I2P（扩散先验可微配准）。共同前提是任务内训练数据与跨模态监督；本案三库场景数少（3DMatch 8、KITTI-DC 4），只能用跨库泛化证明。

### 匹配器与对应筛选

RoMa（稠密鲁棒）、EfficientLoFTR（高效半稠密）、MatchAnything（跨模态通用）、WovenAnchor Matcher（图内 Mamba + 图间锚点交叉注意力）、EDM（高效深度匹配）、SC2-PCR（二阶空间兼容）、部分 OT、谱图匹配/IsoRank/GW、GMS/AdaLAM/LPM（局部运动统计/局部保持）。前三者已在本案试过：严格设置 59/60、46/60、38/60，融合成功率与 FreeReg 持平；SC2 53–55/60 不占优；OT 5/24；谱匹配 3/24。

### 3D 基础模型与点云编码器

Utonia（跨域统一点云编码器，已试阴性）、PointVGGT（多视角 RGB-D 零样本配准）、FlashVGGT（压缩描述子注意力）、LitePT（更轻点 Transformer）、STELLAR（稀疏视觉表示/token 选择）、Invaria（尺度/密度不变预训练）。Utonia 的阴性说明“换一个通用 3D 编码器”不是充分条件；需要能改变“跨模态判别力”的表示或适配。

### 深度估计与校正

ZoeDepth（baseline）、Depth Anything 3（已试，方向正但门槛未过）、Depth Anything v2（伪法向）、测试时度量深度适应、FounRef（稀疏锚点度量精修）、DVP-MVS（深度边缘/可见性先验，三态已试阴性）。

### 频域/结构/动态模块（方案一候选）

When Lines Meet Textures（空间—频率对齐扩散特征，原任务照片—素描且需训练）、Fuse2Match（免训练多源融合，已试 59/60）、Beltrami Flow（跨模态流形交互）、OCA（ODE 交叉注意力）、WovenAnchor 的 WovenMamba（横纵状态空间传播）、STELLAR token 选择。

### 与本案瓶颈直接相关的空白

1. 候选池缺失没有免训练工作正面解决；现有免训练方法都在已有候选上做选择/精修。
2. 真假边代价不可分（AUC 0.55/0.66）说明冻结描述子判别力不足；换 Utonia 阴性，说明“换通用编码器”不充分。
3. 图像分支与几何分支的代价尺度/可靠性没有对齐：IIMG 10/24 vs FUSE 4/24，实际几何分支可能在融合时压过图像分支；此前只试过权重/分布/名次融合。
4. 训练式跨模态适配器是唯一没试过的杠杆：把冻结扩散特征与 FCGF 投影到同一判别空间，用 GT 位姿生成正负对做对比学习；可用缓存特征，成本低。
5. 法向/局部几何注入图像特征（GLASS 的 LGE）在训练式方法里有效，本案图像分支只有扩散语义特征，没有显式 3D 结构。
6. 高重叠子集的可靠性/弃配没有系统做；但不是全量召回的主矛盾。

## 瓶颈与基线

- 当前默认（三专家 + 混合权重）：全量 6,507 对中 5,853 对成功；ScanNet 4,187/4,632、3DMatch 1,023/1,209、KITTI-DC 338/342、KITTI-Odom 305/324。
- 开发集 4,974 对六指标：IR .8780、IN 177.8、FMR 97.0%、RR 4,522、RRE 3.481°、RTE 0.181 m。
- 严格 I2P 60 对：FreeReg+剪枝 57/60；IR 3DMatch/KITTI/ScanNet = .944/.923/.751。
- 失败分解：室内池缺失约 490 对、选择错误约 170 对；池缺失约 2.9 倍。
- 候选质量：24 对 21,619 个源点有真目标，726 条互选真边，τ=0.3 后 197 条；真/假边代价 AUC 3DMatch 0.546、ScanNet 0.660。
- 缓存诊断（24 对，2026-12-04 复跑）：IMG 2、GEO 2、FUSE 3、IGEO 19、IIMG 9。逐边聚合：IMG 340/2,483（13.7% 真）、GEO 567/3,592（15.8%）、FUSE 726/3,315（21.9%）、IGEO 2,569/3,161（81.3%）、IIMG 1,228/2,772（44.3%）。真边并不缺（FUSE 已有 726 条），缺的是精度：假边占 78%，RANSAC 会形成错误共识。FUSE 成功对的真边比例 0.31–0.60，失败对多在 0.00–0.30；有 3 个失败对落在 0.28–0.30，说明只靠“真边比例”也不能完全分开。

## Ranked Ideas

（待外部评审返回后填写。）

## Novelty Verification

（待外部评审返回后填写。）

## External Critical Review

（待 gpt-6-astra max 返回后填写，附线程 id 与逐条修正。）

## Refined Proposal

（待方向确定后写 `refine-logs/FINAL_PROPOSAL_20261204_plan3_next.md` 与 `EXPERIMENT_PLAN_20261204_plan3_next.md`。）
