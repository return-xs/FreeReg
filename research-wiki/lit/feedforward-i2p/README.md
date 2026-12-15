# 专题：前馈式图像—点云配准（I2P）领域地图（2023–2026）

更新：2026-12-06
配套：跨文献批判性分析见 `research-wiki/lit/cross-paper-critique/README.md`（矛盾 D1–D10、隐藏变量、科学问题 Q1–Q10）。
用途：research-wiki 内容增强；回答“在禁止训练的前提下，前馈式/免训练 I2P 还能不能做”。
证据边界：本轮只使用 OpenAlex、arXiv、期刊/会议元数据、MedSci 基金库和学校机构库页面；没有对所有论文做统一复现，也没有逐篇精读全文。凡是摘要没写的数字，本文不补。参考文献见文末。

---

## 0. 先给结论

**能做，但不能再靠“在 FreeReg 后面再加一个剪枝器/选边器/打分器”来做。**

原因不是这个方向没人做了，而是这个方向的“做法”已经换了两轮：

1. **2019–2021 年**，主流是“先检测再匹配”：图像和点云各自提关键点与描述子，再做互选和 PnP。问题是跨模态关键点不可重复、描述子不可比。DeepI2P 干脆绕开对应，做“点在不在视锥内”的分类；P2-Net 试图学一个共享的像素—点描述空间。
2. **2022–2024 年**，主流是“检测无关的粗到细稠密匹配”：2D3D-MATR 用 patch 级 Transformer 做粗匹配，再细化到像素—点；VP2P 把 PnP 做成可微概率求解；CoFiI2P 加全局约束；FreeReg 走另一条路，用冻结的扩散特征和单目深度把“跨模态”变成“同模态”，不训练任务专用网络。
3. **2025–2026 年**，主流是“泛化/开放域”：GraphI2P 用虚拟点云把模态差转成点云域差，Top-I2P 用拓扑关系，Hg-I2P 用 2D/3D 异构图，CA-I2P 用通道自适应和全局最优分配，Diff2I2P 用扩散先验做可微配准，RayI2P 直接回归射线再解位姿，DepthI2P/ZIL 用深度或大规模预训练做零样本/跨域。与此同时，DUSt3R、MASt3R、VGGT、PointVGGT、UniCorrn 这类 3D 基础模型把“前馈式几何”整体抬高了一档。

所以“前馈式配准”本身没有死，**死的是“固定候选池 + 事后选择”这一小类**。本项目自己的证据已经把这条路走到阴性：Anchor v2/v3 在 36 对上都是 0/36，v3 只移动了 13 条对应，救回 0 条；真假边代价 AUC 只有 0.55/0.66。文献里 2025–2026 年还在出的 I2P 论文，几乎都在改“观测/表示/假设空间”，而不是在固定候选池上再加一个选择器。

**仍然成立的子问题**（详见第 12 节）：

- 换“观测”：用更强的冻结深度、冻结 2D 语义特征、冻结 3D 几何特征，改变候选的**生成质量**，而不是事后挑。
- 换“假设空间”：从对应空间转到位姿空间，用物理可验证的准则（深度/重投影/渲染）做多假设选择与弃配。
- 换“评价目标”：把“跨数据集/跨传感器泛化”和“知道什么时候不该配”当作主 claim，而不是只追室内 RR。
- 用“冻结的 3D 基础模型”做新主干：DUSt3R/MASt3R/VGGT/PointVGGT/UniCorrn 提供的是通用几何先验，不是任务专用训练；但要注意它们仍然是大规模训练过的，“零样本”不等于“免训练”。

**已经拥挤/不适合的子问题**：

- 再设计一个训练式的 I2P 主干模块（通道注意力、图剪枝、拓扑推理、Agent 选择）——需要训练，且 2025–2026 年已经很挤。
- 在固定候选池上再做一次 SC²、极大团、最优传输、谱匹配、动态权重——本项目已多条阴性，文献里的增益大多来自训练式特征，不是选择器本身。
- 用通用 3D 基础模型直接替换 FCGF 几何分支——本项目 Utonia 替换已阴性（24 对 0/24，60 对 1/60），说明“换个更强的通用编码器”不是充分条件。
- 先生成伪 RGB 再匹配——本项目伪 RGB 线已关闭；文献里的 C-GenReg 仍然依赖重型生成 + MASt3R，推理代价高。

---

## 1. 检索方法与证据边界

### 1.1 渠道与查询

| 渠道 | 用途 | 本轮做法 |
|---|---|---|
| OpenAlex API | 论文元数据、DOI、venue、摘要 | 13 组主题检索（每组前 50 条）+ 53 个精确标题检索 |
| arXiv API | 预印本元数据、摘要、版本/venue 备注 | 16 个精确标题检索 |
| MedSci 国自然查询库 | 近年基金项目 | 8 组中文关键词（点云配准、点云、配准、跨模态、视觉定位、激光点云等） |
| 学校机构库 | 学位论文摘要 | UWA、TU Dresden、NTU、theses.fr |
| 已有 research-wiki | 项目内部笔记与实验证据 | 检索前已有 141 篇论文笔记、12 条 idea、Anchor v1/v2/v3 实验树；本轮新增 8 篇后为 149 篇 |

检索流水已追加到 `research-wiki/LITERATURE_RETRIEVAL.md`。原始 JSON 在 `.scratch_lit/landscape/`（草稿目录，不入库）。

### 1.2 入选标准

- **近三年代表论文（18 篇）**：2023–2026 年 I2P 主线，优先选有明确方法名、有公开 venue 或 arXiv、在后续工作中被反复对比的。
- **领域综述（7 篇）**：覆盖点云配准、图像匹配、视觉定位/建图、跨源点云配准。
- **经典论文（8 篇）**：定义任务、定义评价、定义求解器或特征主干的。
- **基金项目（8 项）**：2021–2024 年，标题与图像—点云配准/点云配准/跨模态定位直接相关。
- **学位论文（4 篇）**：能拿到公开摘要、且主题与 I2P/点云配准/图像定位直接相关的博士论文。

### 1.3 证据边界（必须先说清楚）

1. **没有统一复现**。不同论文用不同数据集划分、不同 backbone、不同训练量；表里的“结论”是论文自报，不是本文复现。
2. **部分 2026 年论文是预印本或刚录用**。RayI2P（ICLR 2026）、Hg-I2P（CVPR 2026）、PGCR（LNCS 2026）、CylindFormer（IJCV 2026）等，本文按元数据记录，不保证最终版数字不变。
3. **部分 IEEE 论文没有公开摘要或全文**。Beltrami Flow、PGCR、CylindFormer、Register Any Point、几篇综述在 OpenAlex 中没有摘要，本文只用标题/venue，不编内容。2026-12-06 已补读 7 篇全文并重写笔记：DeepI2P、P2-Net、CorrI2P、VP2P、Top-I2P、3DMatch、FCGF；LDF-I2P 仍因 IEEE TIM 付费墙只有摘要，笔记已明确标注“不满足全文处理要求”。
4. **基金项目来自 MedSci 二级库**。项目名称、负责人、单位、金额、年度是库中记录；批准号在静态页面中没有显示，本文不编批准号。
5. **学位论文只读了公开摘要**。没有读全文的“总结与展望”章节；本文只总结摘要里明确写的贡献与问题，不替作者补未来工作。
6. **“零样本”与“免训练”不是一回事**。ZIL 在 7 个数据集、约 140 万帧上训练，然后零样本评测；Buffer-X 在 3DMatch 或 KITTI 上训练一次，再跨 11 个数据集；FreeReg 完全不训练任务专用网络，只用冻结的扩散/深度/FCGF 权重。本文统一把三者分开写。

---

## 2. 任务定义与评测口径

### 2.1 任务

给定一张 RGB 图像 `I`（已知内参 `K`）和同一场景的一份点云 `P`（LiDAR 或 RGB-D 重建），估计点云坐标系到相机坐标系的刚体变换 `T = [R | t]`，或等价的相机在点云坐标系下的 6-DoF 位姿。

两个容易混淆的设定：

- **同帧（synchronized）**：图像和点云在同一时刻、同一视角附近采集。3DMatch、ScanNet、KITTI-DC 的常见评测属于这一类。
- **非同步/跨帧（non-synchronized）**：图像和点云可以来自不同时刻，只要场景重叠、距离在允许范围内。GraphI2P、ZIL 明确讨论这个设定；ZIL 允许 ±10 m。

### 2.2 数据集与指标

项目使用的三库：

| 数据集 | 场景 | 配对数（项目记录） | 特点 |
|---|---|---|---|
| 3DMatch | 室内 RGB-D | 1,210 | 小场景、纹理丰富、重叠高 |
| ScanNet | 室内 RGB-D | 4,660 | 场景多样、部分低重叠 |
| KITTI-DC | 室外 LiDAR | 342 | 大尺度、稀疏、深度范围大 |

指标：IR（内点率）、IN（内点数）、FMR（特征匹配率）、RR（配准召回）、RRE（旋转误差）、RTE（平移误差）。项目验收：RR 门槛旋转 10°、平移 4 m（室外）；速度不超过 FreeReg 的 3 倍。

**指标层面的坑**：

- IR/IN/FMR 衡量的是“对应好不好”，RR/RRE/RTE 衡量的是“位姿好不好”；前者高不代表后者高，因为 RANSAC 可能被少量高权重假边带偏。
- 低重叠场景下，RR 对阈值很敏感；不同论文的 RR 阈值不完全一致。
- 速度很少被统一报告；FreeReg 的 3 倍限制是自己的工程约束，不是领域标准。

---

## 3. 发展历史：四次转折

### 3.1 第一阶段（2019–2021）：检测—描述—匹配—PnP

**代表**：2D3D-MatchNet（2019）、DeepI2P（CVPR 2021）、P2-Net（ICCV 2021）、CorrI2P（TCSVT 2022）。

**要解决的问题**：图像和点云没有共同外观，传统 2D 特征和 3D 几何描述子无法直接比较。

**两条解法**：

- **绕开对应**：DeepI2P 把每个 3D 点分类为“在相机视锥内/外”，再用逆相机投影优化位姿。优点是避开了跨模态描述子；缺点是监督太粗，只知道“在不在画面里”，不知道“像素往哪看”，位姿精度有限，而且需要任务训练。
- **学共享描述**：P2-Net 用双分支全卷积网络把像素和点映射到共享隐空间，同时做描述和检测；CorrI2P 进一步做稠密对应。优点是精细；缺点是跨模态关键点不可重复、描述子分布不对齐，低重叠/弱纹理下容易崩。

**留下的问题**：检测器跨模态不一致；描述子判别力不足；训练依赖标注；位姿求解对对应噪声敏感。

### 3.2 第二阶段（2022–2024）：检测无关的粗到细稠密匹配

**代表**：2D3D-MATR（ICCV 2023）、VP2P（NeurIPS 2023）、CoFiI2P（RA-L 2024）、FreeReg（ICLR 2024）。

**要解决的问题**：检测—匹配范式在跨模态下关键点不可重复，导致“第一步就错了”。

**核心变化**：

- **2D3D-MATR**：不做关键点检测，直接在降采样的图像 patch 和点云 patch 之间做 Transformer 粗匹配，再在 patch 内细化到像素—点；多尺度图像金字塔解决 patch 尺度歧义。
- **VP2P**：把 PnP 换成可微概率求解，直接对变换做监督，避免 PnP 不可微导致的训练不稳定。
- **CoFiI2P**：指出只在点/像素级匹配会陷入局部最优，加入全局约束和粗到细匹配。
- **FreeReg**：不训练任务专用网络，用冻结的 depth-to-image 扩散模型中间特征做语义粗对应，用冻结的单目深度 + FCGF 做几何细对应，把跨模态问题转成同模态问题。

**留下的问题**：训练式方法仍有域 gap；FreeReg 虽然免任务训练，但候选池质量受冻结描述子限制；粗匹配的召回率成为新的天花板。

### 3.3 第三阶段（2025–2026）：开放域/泛化

**代表**：GraphI2P（CVPR 2025）、ICL（CVPR 2025）、CA-I2P（ICCV 2025）、Top-I2P（IJCAI 2025）、LDF-I2P（TIM 2025）、Diff2I2P（ICCV 2025）、RayI2P（ICLR 2026）、Hg-I2P（CVPR 2026）、DepthI2P（TMM 2026）、ZIL（arXiv 2026）、Adaptive Agent（AAAI 2026）、PGCR（2026）、CylindFormer（IJCV 2026）。

**要解决的问题**：在训练集上刷点已经不够，换数据集/换传感器/换场景就掉。Top-I2P 明确说“深度学习方法在开放域经常失败”；Hg-I2P 把“泛化”写进标题；ZIL 直接做零样本跨数据集。

**五类做法**：

1. **把模态差转成域差**：GraphI2P 用单目深度生成“虚拟点云”，图像侧也变成点云，跨模态问题变成点云—点云的域适应问题；再用虚拟球面表示解耦像素位置和深度，用分布自适应采样统一两片点云的分布，最后用图选择剪掉假对应。
2. **结构化推理**：Top-I2P 用像素—点的拓扑关系做跨模态特征交互；Hg-I2P 用 SAM 区域建 2D/3D 异构图，多跳边同时做特征适配和对应剪枝；CA-I2P 用通道协方差找跨模态敏感通道，再用最优传输做全局分配。
3. **换监督信号/参数化**：RayI2P 不预测“像素对应哪个点”，而预测“像素对应哪条 3D 射线”，用 Plücker 坐标回归射线，再由可微头解位姿，绕开投影歧义和深度尺度不一致；Diff2I2P 用深度条件扩散模型的 score distillation 直接优化变换。
4. **换深度/几何先验**：DepthI2P 用深度估计构造尺度不变的深度分布度量，做粗到细位姿检索；ZIL 用相机内参归一化和 LiDAR 高度归一化，把跨数据集差异显式消掉，再用大规模混合数据训练。
5. **换可靠性机制**：LDF-I2P 针对弱纹理区域特征不可分，做显著性/几何增强和高置信内点 Transformer；Adaptive Agent 用可学习 Agent 选择可靠表示；PGCR 做位姿—几何耦合推理。

**留下的问题**：训练成本更高；开放域评测协议不统一；“零样本”往往仍是大规模训练；低重叠、弱纹理、重复结构、动态场景仍没有通用解。

### 3.4 第四阶段（2024–2026，并行）：3D 基础模型与前馈几何

**代表**：DUSt3R（CVPR 2024）、MASt3R（ECCV 2024）、VGGT（CVPR 2025）、RoMa（CVPR 2024）、MatchAnything（arXiv 2025）、PointVGGT（arXiv 2026）、UniCorrn（CVPR 2026）、Buffer-X（ICCV 2025）、RARE（ICCV 2025）、ZeroReg（arXiv 2023）、Zero-Shot RGB-D（CVPR 2025）。

**核心变化**：不再为 I2P 设计专用网络，而是用大规模预训练的通用几何/匹配模型提供：

- **稠密 2D-2D 匹配**：RoMa、MatchAnything、XoFTR、MINIMA；
- **前馈 3D 重建/点图**：DUSt3R、MASt3R、VGGT；
- **2D/3D 统一对应**：UniCorrn；
- **多视图 RGB-D 零样本配准**：PointVGGT；
- **零样本点云配准**：Buffer-X、ZeroReg、RARE、Zero-Shot RGB-D。

**对 I2P 的意义**：这些模型可以直接给出“图像像素在 3D 中的位置”或“图像—点云的通用对应”，把 I2P 的一部分变成“用通用几何先验 + 一个轻量求解器”。代价是：它们仍然是大规模训练过的；单图—大场景点云的度量尺度、相机内参、内存和延迟仍要单独解决。

**留下的问题**：2D-3D 的度量对齐；单目/多视图点图的尺度；大场景显存；推理速度；如何判断通用模型的对应是否可信。

---

## 4. 六条技术路线

> 这一节按“方法把力气花在哪”分类，而不是按论文年份。同一篇论文可能跨两条路线。

### 路线 A：共享描述子/检测—匹配

**核心假设**：只要学到一个跨模态可比的像素/点描述子，后面就是标准匹配 + PnP。

**代表**：P2-Net、CorrI2P、2D3D-MATR、CoFiI2P。

**在做什么**：双分支 backbone 提图像/点云特征，做互选或粗到细匹配，再用 PnP-RANSAC 解位姿。

**适用边界**：同域、重叠较高、纹理/结构足够；训练数据覆盖测试域。

**共同弱点**：跨模态关键点不可重复；描述子分布不对齐；低重叠/弱纹理下候选缺失；需要任务训练。

### 路线 B：模态统一/桥接

**核心假设**：与其硬学跨模态描述子，不如先把一种模态转换成另一种，或映射到共同的可比空间。

**代表**：FreeReg（图像→伪点云+扩散语义）、GraphI2P（图像→虚拟点云）、Diff2I2P（扩散先验）、C-GenReg（几何→图像生成）、DepthI2P（深度分布）、Depth Anything 类单目深度。

**在做什么**：用冻结的生成/深度模型把图像侧变成“点云侧”或“深度侧”，再在同模态内匹配。

**适用边界**：冻结模型在目标域足够准；深度尺度可处理；生成/扩散的推理代价可接受。

**共同弱点**：误差会从冻结模型直接传进配准；单目深度的尺度/偏移在室外尤其严重；生成模型可能“编”出不存在结构；推理慢。

### 路线 C：结构化推理

**核心假设**：对应不是孤立的像素—点对，而是有拓扑/图/区域/通道结构；利用结构可以同时降模态差和剔假边。

**代表**：GraphI2P（对应图）、Top-I2P（拓扑）、Hg-I2P（异构图）、CA-I2P（通道协方差 + 全局最优传输）、LDF-I2P（显著性/几何增强）。

**在做什么**：在区域/图/通道层面建模跨模态关系，再用图选择、最优传输、注意力等做对应筛选。

**适用边界**：场景有可分割的区域/结构；图构建可靠；训练数据足够。

**共同弱点**：图/区域构建本身可能错；计算量随图规模上升；很多模块需要训练；对弱纹理/重复结构仍脆弱。

### 路线 D：位姿空间/直接回归

**核心假设**：不显式建对应，直接在位姿空间搜索/回归，避免对应歧义。

**代表**：DeepI2P（视锥分类 + 逆投影）、MaFreeI2P（候选位姿 + 跨模态代价体）、RayI2P（射线回归 + 可微位姿头）、ZIL（全局注意力 + 位姿头）、PGCR（位姿—几何耦合）。

**在做什么**：网络直接输出位姿，或在候选位姿上打分选最优。

**适用边界**：位姿候选覆盖真值；训练数据覆盖场景；位姿参数化合理。

**共同弱点**：位姿回归精度受参数化/尺度影响；候选位姿采样范围限制；训练需求强；可解释性差。

**口径提醒**：这条路线里只有 RayI2P、ZIL 是严格单次前馈；DeepI2P 含有逆投影迭代优化，MaFreeI2P 是“候选位姿 + 迭代检索”，两者不能算“一次前向直接出位姿”。本文把它们放在这条路线，是因为它们共享“把力气花在位姿空间”的机制，而不是因为它们满足严格前馈。

### 路线 E：可微/概率求解

**核心假设**：把 PnP/RANSAC 换成可微/概率求解，让位姿误差能反传到特征。

**代表**：VP2P（可微概率 PnP）、Diff2I2P（可微对应 + 扩散先验）、ICL（隐式对应 + 位姿回归）。

**在做什么**：用软对应/概率模型替代硬对应，端到端训练位姿。

**适用边界**：训练时能用真值位姿监督；软对应近似足够好。

**共同弱点**：可微近似与真实 PnP 有差距；训练不稳定；对异常值仍敏感。

### 路线 F：通用基础模型/通用匹配

**核心假设**：大规模预训练的通用几何/匹配模型已经学到了可迁移的对应先验，I2P 只需要接一个轻量求解/验证。

**代表**：DUSt3R、MASt3R、VGGT、RoMa、MatchAnything、UniCorrn、PointVGGT、Buffer-X、ZeroReg、RARE。

**在做什么**：用通用模型出稠密对应/点图/描述子，再做配准或精修。

**适用边界**：通用模型的训练分布覆盖目标场景；2D-3D 对齐可解；算力足够。

**共同弱点**：仍然是大规模训练；单图—大点云的尺度/内参问题；显存/延迟；对应可信度未知。

---

## 5. 代表论文速查（18 篇）

> 表中的“结论”只来自论文摘要或项目内已精读笔记；“论文未报告”表示摘要没有给数字。

| # | 论文（年份/venue） | 研究问题 | 创新点 | 论文结论 | 主要局限 |
|---|---|---|---|---|---|
| 1 | DeepI2P（CVPR 2021） | 跨模态图像—点云配准，缺少可比描述子 | 把配准转成“点是否在视锥内”的分类 + 逆相机投影优化 | 在 Oxford RobotCar、KITTI 上验证可行 | 监督粗、精度有限、需训练、依赖迭代优化 |
| 2 | P2-Net（ICCV 2021） | 像素—点细粒度对应 | 双全卷积共享隐空间，同时描述和检测；超宽感受野 + 新损失 | 室内视觉定位/匹配有竞争力 | 需训练；跨域/低重叠脆弱 |
| 3 | CorrI2P（TCSVT 2022） | 稠密图像—点云对应 | 稠密对应 + 端到端位姿估计 | 论文自报优于当时方法 | 需训练；尺度/域泛化有限 |
| 4 | 2D3D-MATR（ICCV 2023） | 检测—匹配在跨模态下关键点不一致 | 检测无关的 patch 级 Transformer 粗匹配 + 多尺度 + 像素—点细化 | 比 P2-Net 的 IR 高约 20 个百分点、RR 高 10 个点以上 | 需训练；主要是室内；粗匹配召回是天花板 |
| 5 | VP2P（NeurIPS 2023） | PnP 不可微导致训练不稳定 | 结构化跨模态隐空间 + 可微概率 PnP | 直接对变换监督，配准更稳 | 需训练；概率近似；LiDAR 场景为主 |
| 6 | FreeReg（ICLR 2024） | 跨模态度量学习难 | 冻结扩散特征 + 单目深度 + 冻结 FCGF，把跨模态转成同模态 | 三库平均 IR +20.6%、IN 3 倍、RR +48.6%（论文自报） | 依赖冻结模型；候选池受描述子限制；推理链长；无任务适配 |
| 7 | CoFiI2P（RA-L 2024） | 点/像素级匹配缺全局约束，易局部最优 | 双流编解码 + 粗到细 I2P Transformer + 全局信息 | 成功率和鲁棒性提升 | 需训练；全局约束仍依赖特征质量 |
| 8 | MaFreeI2P（ICME 2024） | 对应方法有信息损失 | 免匹配：候选位姿 + 跨模态代价体 + 主动位姿检索 | 提出新范式 | 需训练代价体；候选位姿范围受限 |
| 9 | GraphI2P（CVPR 2025） | 非同步帧、模态/域差 | 虚拟点云桥接 + 虚拟球面解耦 + 分布自适应采样 + 图选择剪枝 | 优于当时方法（论文自报） | 需训练；虚拟点云依赖深度；图构建成本 |
| 10 | ICL（CVPR 2025） | 重叠检测不可靠、跨模态直接对齐难、间接优化不稳 | 几何先验重叠检测 + 隐式对应学习 + 位姿回归 | 端到端更稳（论文自报） | 需训练；位姿回归的可解释性弱 |
| 11 | CA-I2P（ICCV 2025） | 通道注意力跨模态不一致；相似结构导致多对一 | 通道自适应调整 + 全局最优选择（最优传输） | RGB-D V2/7-Scenes SOTA（论文自报） | 需训练；OT 的全局分配假设仍可能错 |
| 12 | Top-I2P（IJCAI 2025） | 开放域泛化差 | 用像素—点拓扑关系做跨模态特征交互；拓扑纠正 + 快速交互 | 7-Scenes/RGBD-V2/ScanNet/自采数据上开放域更稳 | 需训练；拓扑构建依赖分割/邻域 |
| 13 | LDF-I2P（TIM 2025） | 弱纹理区域特征不可分 | SAFE 显著性增强 + GAFE 几何增强 + HIA-Transformer | 四个 benchmark 上 IR/FMR/RR 提升（论文自报） | 需训练；弱纹理之外的失效场景未充分讨论 |
| 14 | Diff2I2P（ICCV 2025） | 度量学习忽视模态差；PnP 不可微 | 深度条件扩散 score distillation + 可变形对应调优，全可微 | 端到端配准（论文自报） | 需训练；扩散推理成本高 |
| 15 | RayI2P（ICLR 2026） | 投影歧义 + 深度尺度不一致 | 每个 patch 回归 Plücker 射线，再由可微头解位姿 | 前馈一次，论文报告 0.11 s、49 MB | 需训练；射线监督依赖真值位姿/内参 |
| 16 | Hg-I2P（CVPR 2026） | 跨域泛化；特征精炼与对应剔除割裂 | SAM 区域异构图 + 多跳边特征适配 + 图投影一致性剪枝 | 未见数据集上更稳（论文自报） | 需训练；SAM/FastSAM 依赖；图规模成本 |
| 17 | DepthI2P（TMM 2026） | 学习式跨模态匹配泛化受限 | 无训练：尺度不变深度一致性 + 粗到细位姿检索，可作即插即用精修 | 摘要称在 KITTI/nuScenes 与学习式方法可竞争，且随深度质量提升 | 依赖深度估计；搜索延迟；低纹理深度分布区分度未知 |
| 18 | ZIL（arXiv 2026） | 跨数据集零样本图像—LiDAR | 相机内参归一化 + LiDAR 高度归一化 + 大规模混合训练 + 全局注意力位姿/点双头 | 未见数据集上亚米级、约 98% RR（论文自报） | 训练量巨大（7 数据集/140 万帧）；不是免训练；室外为主 |

### 5.1 几条值得单独说的线

**DeepI2P 的意义**不只是“第一个深度 I2P”，而是它把问题定义成“分类 + 几何优化”，为后来的“位姿空间”路线开了口。它的失败也很有代表性：视锥分类只告诉网络“点在不在画面里”，没有告诉网络“像素对应哪条视线”，所以精度上不去。RayI2P 在 2026 年本质上是在补这个监督信号——用射线代替“点在不在视锥内”。

**2D3D-MATR 的意义**是把“检测”从流程里拿掉。跨模态关键点检测本来就不一致，检测器错了后面全错；patch 级粗匹配 + 多尺度 + 像素级细化，把“检测不一致”换成了“patch 尺度歧义”，后者可以用多尺度金字塔处理。这是任务级的方法论进步，不是模块级堆料。

**FreeReg 的意义**是把“跨模态”变成“同模态”：扩散模型的中间特征在图像和点云渲染深度上都语义一致，单目深度把图像变成伪点云，FCGF 在同模态里匹配。它的代价也很清楚：所有误差都来自冻结模型；单目深度的尺度/偏移、扩散特征的语义粒度、FCGF 的几何判别力，三者任何一环不够，候选池就缺失。本项目后来的 Anchor 实验，实际上是在这条链路上做“候选生成/选择”的工程改造，结果证明固定候选池上的事后选择救不回来。

**GraphI2P / Top-I2P / Hg-I2P 的共同点**：都不再相信“像素—点特征最近邻”这件事，而是引入区域/图/拓扑结构。这说明 2025–2026 年的前沿共识是：**I2P 的瓶颈不是“特征不够强”，而是“对应关系的结构没有被建模”**。但它们的结构建模都需要训练，而且图/区域构建本身会引入新的错误源。

**RayI2P / Diff2I2P / ZIL 的共同点**：都在换“输出参数化”或“监督信号”。RayI2P 输出射线而不是点；Diff2I2P 用扩散 score 直接优化变换；ZIL 用相机内参/LiDAR 高度归一化消掉跨数据集差异。这些是“改问题表示”，不是“加模块”，也是本项目可以借鉴的思路。

**DepthI2P 的特殊性**：它是 2026 年少数明确写“无训练”的 I2P 工作，用深度分布做位姿检索。它和 FreeReg 同属“冻结模型 + 几何一致性”，但路线是位姿空间而不是对应空间。项目笔记判断：它可能作为失败回退/精修器，但整条检索链的延迟可能超过 3 倍上限；低纹理/重复结构下深度分布是否可分，未知。

---

## 6. 领域综述（7 篇）

| 综述 | 年份/venue | 覆盖范围 | 对本领域的判断/开放问题 |
|---|---|---|---|
| Deep Learning-Based Point Cloud Registration: A Comprehensive Survey and Taxonomy | IJCV 2026；arXiv 2404.13830 | 深度学习点云配准，监督/无监督两大类的细粒度分类；统一训练设置下比较 3DMatch/3DLoMatch/KITTI | 开放挑战：更真实的数据生成、互补多模态（拓扑/语义）、视觉语言模型、半监督/无监督 |
| A Comprehensive Survey and Taxonomy on Point Cloud Registration Based on Deep Learning | IJCAI 2024 | 深度点云配准的数据集/指标/监督与无监督分类 | 强调统一评测与开放挑战；资源库 github.com/yxzhang15/PCR |
| Rigid pairwise 3D point cloud registration: A survey | Pattern Recognition 2024 | 刚性成对 3D 点云配准 | 综述型；本文未取得摘要，不引具体结论 |
| Image Matching from Handcrafted to Deep Features: A Survey | IJCV 2020 | 图像匹配从手工到深度：检测、描述、匹配、应用 | 经典 pipeline 综述；提出“哪种方法适合哪种场景”的开放问题 |
| Deep Learning Reforms Image Matching: A Survey and Outlook | arXiv 2506.04619（2025，v2 2026） | 深度学习如何改造图像匹配：替换单步 vs 合并成端到端模块；相对位姿/单应/匹配精度/视觉定位/3D 重建统一评测 | 开放问题包括：跨模态匹配的精度—效率平衡、描述子无关的离群过滤、可适应简单/困难场景的过滤器 |
| Deep Learning for Visual Localization and Mapping: A Survey | TNNLS 2023 | 学习式视觉定位与建图：VO、全局重定位、建图、SLAM | 讨论“深度学习是否适合定位建图、应该如何用” |
| Cross-source point cloud registration: Challenges, progress and prospects | Neurocomputing 2023 | 跨源点云配准的挑战、进展与展望 | 跨源（不同传感器/视角/密度）是独立难点；本文未取得摘要，不引具体结论 |

**综述层面的共识**：

1. **数据/监督是主瓶颈之一**。IJCV 2026 综述把“更真实的数据生成、半监督/无监督”列为未来方向；这与 I2P 领域“训练式方法跨域掉点”的现象一致。
2. **多模态/结构信息是下一个增量**。拓扑、语义、视觉语言模型被反复提到；Top-I2P/Hg-I2P 正是这条线的具体实现。
3. **图像匹配综述的“替换单步 vs 合并模块”框架**，可以直接用来理解 I2P：DeepI2P/P2-Net 是替换单步；2D3D-MATR/CoFiI2P/FreeReg 是合并/重组合；RayI2P/ZIL 是把整个 pipeline 换成一个前馈模块。
4. **视觉定位综述提醒**：I2P 不是孤立任务，它和全局重定位、位姿检索、SLAM 的重定位前端共享很多问题；只盯 I2P 论文会漏掉定位社区的成熟方法（如位姿验证、不确定性、召回）。

---

## 7. 经典论文（8 篇）

| 论文 | 年份/venue | 为什么经典 | 对 I2P 的影响 |
|---|---|---|---|
| 3DMatch | CVPR 2017 | 定义室内 RGB-D 局部几何描述子与 3DMatch 基准 | I2P 最常用的室内评测集；FCGF 的前身 |
| FCGF | ICCV 2019 | 全卷积几何特征，稀疏卷积提 3D 描述子 | FreeReg 的几何分支；点云配准的强 baseline |
| SuperGlue | CVPR 2020 | 图神经网络 + 注意力做稀疏特征匹配 | 把“匹配”变成可学习的分配问题；影响后续跨模态匹配 |
| LoFTR | CVPR 2021 | 检测无关的稠密匹配 Transformer | 2D3D-MATR 等检测无关 I2P 的思想来源 |
| TEASER | T-RO 2020 | 快速、可认证的鲁棒 3D 配准（截断最小二乘 + 半定规划/graduated non-convexity） | 位姿求解的鲁棒性基准；I2P 的 PnP/RANSAC 替代思路 |
| EPnP | IJCV 2009 | O(n) 的 PnP 闭式解 | 所有“对应 + PnP”I2P 方法的求解器基础 |
| Go-ICP | TPAMI 2016 | 分支定界全局最优 ICP | 全局配准的经典对照；说明“局部迭代 + 初始化”的局限 |
| GeoTransformer | TPAMI 2023 | 几何 Transformer 做点云配准，超点匹配 + 局部到全局 | 3D-3D 配准的强 baseline；BUFFER-X/ZeroReg 等零样本方法常与之对比 |

**经典论文给 I2P 的三条底层约束**：

1. **对应质量决定位姿上限**。EPnP/TEASER 再强，也救不回错误对应；RANSAC 只能处理一定比例的外点。
2. **局部迭代需要好的初始化**。Go-ICP 的全局最优有代价；I2P 的位姿空间方法本质上是在用学习/搜索替代初始化。
3. **描述子/特征的域泛化是长期问题**。3DMatch/FCGF 在室内强，换室外/换传感器就掉；这就是 Buffer-X/ZeroReg 这条线存在的原因。

---

## 8. 近年科研基金项目（8 项，2021–2024）

> 来源：MedSci 国自然查询库（二级库）。项目名称、负责人、单位、金额、类型、年度为库中记录；批准号在静态页面未显示，不编。检索日期 2026-12-06。

| 年度 | 项目名称 | 负责人 | 单位 | 金额 | 类型 | 与本方向的关系 |
|---|---|---|---|---|---|---|
| 2024 | 面向移动重定位的可见光图像到 LiDAR 点云跨域配准关键技术研究 | 李渭 | 南昌大学 | 32 万 | 地区科学基金（信息科学部） | **最直接**：图像→LiDAR 跨域配准 |
| 2024 | 降质点云三维配准重建方法研究 | 杨佳琪 | 西北工业大学 | 50 万 | 面上项目（信息科学部） | 点云配准/重建，轻量化 |
| 2024 | 点云影像耦合的城市场景稀疏深度感知及其可靠性分析 | 张蕊 | 华北水利水电大学 | 46 万 | 面上项目（地球科学部） | 点云—影像耦合、深度可靠性 |
| 2023 | 面向点云配准的特征学习模型与方法 | 武越 | 西安电子科技大学 | 53 万 | 面上/一般（信息科学部） | 点云配准特征学习 |
| 2023 | 手术导航系统中术前与术中低重叠率点云配准研究 | 武博 | 首都医科大学 | 18 万 | 北京市自然科学基金面上项目 | 低重叠点云配准（医学场景） |
| 2022 | 基于场景感知的车载全景图像序列与激光点云融合方法 | 朱宁宁 | 武汉大学 | 30 万 | 国自然（信息科学部） | 图像序列—激光点云融合 |
| 2022 | 面向无人系统的基于带地理标签的图像和激光点云数据的全局定位技术研究 | 柳景斌 | 武汉大学 | 10 万 | 国自然 | 图像—点云全局定位 |
| 2021 | 基于空间变换分解的快速、全局优化点云配准方法的研究 | 王满宁 | 复旦大学 | 59 万 | 国自然 | 快速全局点云配准 |

**解读**：

- 国内近年的资助重心在“**跨域/跨模态配准**”“**低重叠/鲁棒配准**”“**点云—影像融合/定位**”，和文献前沿一致。
- 直接以“图像到点云配准”为题的 2024 年项目只有李渭一项（32 万，地区基金），说明这个题目在国内还不是“大项目红海”，但也说明它偏小众。
- 医学影像配准（2D/3D 配准、手术导航）是另一条大资金线，但任务设定（X 光/CT、可变形配准）与 I2P 差别大，不能直接把方法搬过来。

---

## 9. 学位论文（4 篇）

> 只依据公开摘要；没有读全文的“总结与展望”章节，不替作者补未来工作。

| 论文 | 作者/单位/年份 | 摘要里的核心贡献 | 摘要里点出的问题/边界 |
|---|---|---|---|
| Point cloud registration under low overlap and structural ambiguity | Sheldon Feng，UWA 博士论文，2026，DOI 10.26182/ee7m-rv18 | 用局部几何之外的结构约束提升对应判别力：拓扑几何推理、语义一致性、表示解耦、隐式神经描述子、子点云锚点挖掘、概率重叠建模 | 低重叠、结构歧义、有限监督；方法是一个统一框架，但摘要没有给跨数据集/实时性结论 |
| Rigid and Non-Rigid Point Cloud Registration with Applications | Somnath Dutta，TU Dresden 博士论文，2026（2025-12-15 提交，2026-05-22 答辩） | 用连续表面表示 + 层次化表面描述子做任意精细采样的全局配准，降低计算开销；扩展到非刚性/动态物体 | 传统全局对齐 + 局部精修计算贵；非刚性拓扑/运动变化难；摘要强调效率，未给 I2P 场景结论 |
| Methods for large-scale image-based localization using structure-from-motion point clouds | Wentao Cheng，NTU 博士论文，2020，DOI 10.32657/10356/137803 | 大规模 SfM 点云上的图像定位：2D-3D 匹配 + 6-DoF 位姿；讨论鲁棒性/可扩展性 | 大规模 SfM 点云的存储、匹配、鲁棒性；比 I2P 更接近“图像到稀疏点云定位” |
| Deep learning methods for 3D pose estimation and point cloud registration | Karim Slimani，theses.fr 2025，DOI 10.70675/91d254ebz800az4131zad7dz4ad32d5fb9a5 | 深度学习做 3D 位姿估计与点云配准；应用背景是骨科手术导航（MARSurg/ANR-21-CE19-0026） | 医学场景、可变形/遮挡、临床精度；与自然场景 I2P 的域差异大 |

**从学位论文能看出的两件事**：

1. **低重叠 + 结构歧义**是博士论文级别的核心难题，不是一篇会议论文能解决的。Sheldon Feng 的论文把“拓扑、语义、表示解耦、隐式描述子、概率重叠”全用上，说明这个问题的解法是“多种结构约束的组合”，不是单一模块。
2. **大规模图像定位**（Wentao Cheng）和 I2P 共享“2D-3D 匹配 + 位姿”的骨架，但前者通常有 SfM 稀疏点云和已知内参，后者点云更密、场景更大、跨模态更强。两边的方法可以互相借，但不能假设等价。

**未覆盖**：CNKI/万方的中文博士论文本轮无法系统检索；如果要补，需要在有权限的机构网内按“图像点云配准/跨模态配准/低重叠配准”检索，并只收录能拿到全文的。

---

## 10. 研究问题、方法、结论、局限的知识矩阵

> 行是研究问题，列是“代表方法 / 研究结论 / 研究局限 / 证据”。这是本文最该被后续引用的部分。

| 研究问题 | 代表方法 | 研究结论 | 研究局限 | 证据 |
|---|---|---|---|---|
| RQ1 如何在没有任务专用训练的情况下缩小模态差？ | FreeReg（冻结扩散+深度）、GraphI2P（虚拟点云）、Diff2I2P（扩散先验）、DepthI2P（深度分布） | 把跨模态转成同模态/域差是可行的；冻结大模型能提供可用语义/几何先验 | 误差直接继承自冻结模型；单目深度尺度/偏移；生成模型可能编结构；推理慢 | FreeReg 摘要；GraphI2P 摘要；DepthI2P 摘要/笔记；项目伪 RGB 阴性 |
| RQ2 如何提高低重叠/跨域下的候选召回？ | CoFiI2P（全局约束）、GraphI2P（虚拟点云+图）、Top-I2P（拓扑）、Hg-I2P（异构图）、ZIL（内参/高度归一化） | 结构/区域/拓扑约束能提升开放域；显式归一化能消掉跨数据集几何约定差 | 都需要训练；图/区域构建会引入新错误；低重叠仍无通用解 | 各论文摘要；项目候选池缺失 ~490 对、AUC 0.55/0.66 |
| RQ3 如何从噪声对应中稳健估位姿？ | VP2P（可微 PnP）、Diff2I2P（可微对应）、RayI2P（射线+可微头）、ICL（位姿回归）、TEASER/EPnP（经典求解器） | 可微/概率求解能让位姿误差反传；射线参数化绕开投影歧义 | 可微近似与真实 PnP 有差距；训练不稳；异常值仍敏感；射线监督需真值 | 各论文摘要；RayI2P 笔记；TEASER/EPnP 经典 |
| RQ4 如何知道什么时候不该配（弃配/不确定性）？ | 重叠置信（CEGC）、RANSAC 评分校正、项目支持度置信头 | 支持度/重叠度是有信息的置信信号，可做第二置信头/弃配 | 不能当排名项用（项目阴性）；跨域校准未验证；指标不统一 | 项目支持度诊断（AUC 0.89–0.93，但改排名无效）；CEGC/ RANSAC scoring 笔记 |
| RQ5 如何跨数据集/跨传感器泛化？ | Buffer-X（几何自举）、ZeroReg（基础模型）、ZIL（归一化+大规模训练）、Top-I2P/Hg-I2P（结构） | 输入条件归一化（体素/半径/尺度/内参/高度）+ 大规模预训练是当前最有效手段 | 训练成本高；“零样本”常仍是大规模训练；评测协议不统一 | Buffer-X 摘要/笔记；ZIL 摘要/笔记；Top-I2P/Hg-I2P 摘要 |
| RQ6 如何把推理控制在 FreeReg 3 倍以内？ | FreeReg（冻结链）、DepthI2P（位姿检索）、RayI2P（单次前馈 0.11 s）、轻量匹配器 | 单次前馈/轻量检索可以满足速度；重型生成/扩散/大模型通常超预算 | 速度报告不统一；3D 基础模型显存/延迟高；检索预算与精度 trade-off | RayI2P 笔记；项目 3× 约束；DepthI2P 笔记 |

### 10.1 矩阵背后的三条“硬结论”

1. **RQ1 和 RQ2 是同一个问题的两面**：模态差越小，候选越容易召回；候选召回越高，模态差越不致命。2025–2026 年的论文基本都在同时动这两件事（GraphI2P 的虚拟点云、Hg-I2P 的异构图、ZIL 的归一化）。
2. **RQ3 的进步不能弥补 RQ2 的缺失**。如果真值对应根本不在候选池里，再好的可微 PnP/射线回归也解不出正确位姿。本项目 Anchor v2/v3 的 0/36 就是这条结论的直接证据。
3. **RQ4 是“可发表但难做主 claim”的方向**。弃配/不确定性有明确应用价值，但单独做一篇 I2P 主论文的增量不够；更适合作为主方法的第二个头/安全机制。

---

## 11. 当前热点与尚未解决的问题

按“对免训练路线的相关性”排序：

### 11.1 热点

1. **开放域/零样本 I2P**：Top-I2P（IJCAI 2025）、Hg-I2P（CVPR 2026）、DepthI2P（TMM 2026）、ZIL（arXiv 2026）。这是 2025–2026 年最明确的主线。
2. **结构/图/拓扑推理**：GraphI2P、Top-I2P、Hg-I2P、CA-I2P。共同假设是“对应关系有结构，结构可以降模态差”。
3. **位姿参数化/直接回归**：RayI2P（射线）、MaFreeI2P（位姿检索）、ZIL（位姿头）、PGCR（位姿—几何耦合）。
4. **扩散/生成先验**：Diff2I2P、C-GenReg、FreeReg（扩散特征）。生成模型从“提特征”走到“做先验/做蒸馏”。
5. **3D 基础模型/通用匹配**：DUSt3R、MASt3R、VGGT、PointVGGT、UniCorrn、RoMa、MatchAnything。它们不是 I2P 专用，但正在改变 I2P 的底座。
6. **不确定性/弃配/可靠性**：CEGC、RANSAC 评分校正、LDF-I2P 的高置信内点、项目的支持度置信头。

### 11.2 未解决问题（按重要性）

1. **低重叠 + 结构歧义下的候选召回**（证据强）。项目候选池缺失 ~490 对；Sheldon Feng 博士论文整篇在解决这个问题；GraphI2P/Top-I2P/Hg-I2P 都在结构上做文章，但没有通用解。
   - **必须先分开的两种失败**：(a) 真值对应根本没进候选池；(b) 真值对应在池里，但现有评分找不出来。只有 (b) 值得做“选择器”，(a) 只能改观测/假设空间。项目现有汇总数字（池缺失 ~490 对、AUC 0.55/0.66）支持“优先查这一层”，但不足以把两者的占比完全拆开——这是下一步诊断该补的。
2. **单目深度/伪点云的尺度与可靠性**（证据强）。FreeReg/DepthI2P/GraphI2P 都依赖深度；室外 KITTI 的深度比值从 1.06@0–5 m 掉到 0.62@40–80 m（项目诊断）；尺度误差直接传进位姿。
   - **要区分整体尺度误差和局部形状误差**。整体尺度/偏移可以用一次相似变换或标量校准吸收；局部形状误差（遮挡边缘、薄结构、远处分辨率不足）不能被全局校正修掉，会直接让位姿解偏。项目只做了“逐对二次深度标定”（属于整体校正），没有单独测局部形状误差——这是归因上的空缺。
3. **跨数据集/跨传感器泛化**（证据强）。ZIL 明确说同数据集训练的方法零样本 RR <20%；Buffer-X 用输入归一化跨 11 个数据集；但“零样本”仍需要大规模训练。
4. **对应/位姿的可信度与弃配**（证据中）。支持度/重叠度有信息，但怎么校准、怎么跨域、怎么和 RR 指标配合，没有统一答案。
5. **粗语义相似 ≠ 精确空间定位**（证据强）。FreeReg 自己就说扩散对应“粗但稳健”；LDF-I2P 指出弱纹理/低几何变化区域在特征空间里几乎不可分；RoMa 的邻域证据也说明通用匹配特征偏“语义”，不保证像素级位置准。把“语义相似度更高”当成“对应更准”，是这条线最常见的测量错位。
6. **推理效率**（证据中）。重型生成/扩散/3D 基础模型很难进 3 倍预算；RayI2P 的 0.11 s 是少数正面数据点。
7. **评测协议统一**（证据中）。不同论文的 RR 阈值、训练/测试划分、是否用目标 RGB、是否同帧，都不完全一致；跨论文比较要谨慎。
8. **动态/非刚性场景**（证据弱）。大多数 I2P 假设静态场景；Dutta 的博士论文处理非刚性，但和自然场景 I2P 还有距离。
9. **“零样本/免训练”的定义混乱**（证据强，但属于社区规范问题）。ZIL/Buffer-X 是“零样本但有训练”，FreeReg/DepthI2P 是“免任务训练”；论文标题容易让读者误解。

---

## 12. 判断：前馈式/免训练 I2P 还能不能做？

### 12.1 先把三个词分开

- **前馈（feedforward）**：推理时一次前向，不做迭代优化/优化器内循环。大多数 I2P 方法（包括训练式的）推理都是前馈；RayI2P/ZIL 是典型。
- **免任务训练（no task-specific training）**：不针对 I2P 训练网络，但可以用冻结的预训练模型。FreeReg 是典型。
- **零样本（zero-shot）**：在别的数据上训练，目标域不微调。ZIL/Buffer-X 是典型。

本项目说的“不允许训练”，最严格，等于“免任务训练 + 不新增任何训练”。这比“零样本”窄得多。**很多 2026 年号称零样本的 I2P 工作，不能直接拿来支持“免训练”路线。**

### 12.2 仍然成立的子问题

#### （1）换观测：用更强的冻结模型改变候选生成

**机制**：I2P 的误差首先来自“真值对应不在候选池里”。要改变候选质量，最直接的是换观测源——更强的单目深度、更强的 2D 语义特征、更强的 3D 几何描述子。

**文献支持**：DepthI2P 用深度分布做检索；FreeReg 用扩散语义 + FCGF 几何；Buffer-X 用尺度/密度归一化 + 冻结局部描述子；PointVGGT 用 VGGT 先验。

**项目证据**：Utonia 替换 FCGF 阴性，说明“通用 3D 编码器”不是充分条件；但这不等于“换观测”整体无效——项目试的是“换一个通用 3D 编码器”，没有试“换一个与跨模态对齐目标更匹配的冻结表示”（例如深度条件特征、法向/几何注入、跨模态蒸馏的冻结特征）。

**可行性**：中—高。风险是又一个“换编码器”阴性；需要在 smoke 阶段先做候选覆盖率诊断，而不是直接跑全量。

#### （2）换假设空间：位姿空间 + 物理验证

**机制**：不在对应空间里挑边，而是在位姿空间里生成多假设，用深度/重投影/渲染一致性验证。这样即使候选对应有假边，只要有一个假设接近真值，就能被验证器选中。

**文献支持**：MaFreeI2P（候选位姿 + 代价体）、DepthI2P（深度分布位姿检索）、RARE（用初始变换做小视差深度图再提特征）、Diff2I2P（扩散 score 直接优化变换）。

**项目证据**：渲染验证/位姿假设线已阴性（独立数据无增益；粗搜索 1/16）。这是一个强反证，说明“在项目的候选/渲染条件下”这条线不 work；但不等于“位姿空间 + 更强验证器”整体不 work。差别在验证器的判别力：如果验证器本身分不清真假，位姿空间也会失败。

**可行性**：中。必须先证明验证器在“真/假位姿”上的 AUC 足够高，再谈搜索；否则就是重复项目已做的阴性。

#### （3）换评价目标：泛化 + 弃配

**机制**：不追室内 RR 的零点几个点，而是把“跨数据集/跨传感器泛化”和“知道什么时候不该配”作为主 claim。这是免训练方法相对训练式方法最有可能赢的维度。

**文献支持**：Top-I2P/Hg-I2P/DepthI2P/ZIL 都在做开放域；CEGC/RANSAC 评分校正做不确定性估计；Buffer-X 跨 11 个数据集。

**项目证据**：项目已有 KITTI-Odometry 自建 324 对、三库 + 室外复核；支持度置信 AUC 0.89–0.93，但作为排名项无效。把支持度做成“第二置信头/弃配”，是项目证据支持的方向。

**可行性**：高。但要注意：弃配/不确定性单独做一篇顶会不够，最好和主方法绑定；泛化评测需要额外的跨数据集实验，成本不低。

#### （4）用冻结的 3D 基础模型做新主干

**机制**：DUSt3R/MASt3R/VGGT/PointVGGT/UniCorrn 提供通用几何先验；冻结它们，接一个几何求解/验证器，不做任务训练。

**文献支持**：PointVGGT（多视图 RGB-D 零样本）、UniCorrn（2D/3D 统一对应）、DUSt3R/MASt3R/VGGT（前馈点图/匹配）。

**项目证据**：UniCorrn 描述子替换阴性；Utonia 阴性。项目已经试过“冻结基础模型替换特征”，但还没有试“冻结基础模型 + 位姿求解/验证”的完整链路（UniCorrn 原生路径后来解决了非确定性，但尚未跑六指标）。

**可行性**：中—高，但风险是“又一个换主干阴性”。必须先做小样本的候选覆盖/位姿精度诊断，再决定是否全量。

#### （5）深度/尺度的测试时校准

**机制**：单目深度的尺度/偏移是 I2P 的一阶误差；用稀疏锚点/跨视图一致性做测试时校准，不需要训练。

**文献支持**：FounRef（冻结单目先验 + 稀疏锚点度量精修）、DepthI2P（尺度不变深度一致性）、项目的深度比值诊断。

**项目证据**：项目做过逐对二次深度标定，top-1 全面下降；说明“无约束的逐对校准”会过拟合。需要的是“低自由度 + 有几何锚点”的校准，而不是自由拟合。

**可行性**：中。关键是把校准参数限制在 1–2 个自由度，并有可验证的锚点。

#### （6）失败检测/弃配作为安全机制

**机制**：不改变主配准，只加一个“是否可信”的判断；在低重叠/重复结构/深度故障时拒绝输出。

**文献支持**：CEGC（重叠置信）、RANSAC 评分现实检验、LDF-I2P 的高置信内点。

**项目证据**：支持度 top-1 AUC 0.926/0.890/0.926；弃最低 20% 后 80% 覆盖率准确率 0.981/0.996/0.960。这是项目里少有的“正信号”，但作为排名项无效。

**可行性**：高，适合作为主方法的附加贡献，而不是单独主线。

### 12.3 已经拥挤/不适合的子问题

1. **再设计一个训练式 I2P 主干模块**。2025–2026 年已经有通道自适应、图学习、拓扑、异构图、Agent 选择、射线、ODE 注意力等；没有训练资源/数据优势的团队很难在这条线上赢。
2. **在固定候选池上再做一次选择器**。SC²、极大团、OT、谱匹配、动态权重、三专家，项目已经多条阴性；文献里的增益通常来自训练式特征，不是选择器本身。
3. **用通用 3D 基础模型直接替换 FCGF**。Utonia 阴性；通用编码器的训练目标不是“跨模态 I2P 对应”，替换后不一定更好。
4. **先生成伪 RGB 再匹配**。项目伪 RGB 线关闭；C-GenReg 仍依赖重型生成 + MASt3R，推理代价高，且生成可能编结构。
5. **只追室内 RR 的模块级创新**。3DMatch/ScanNet 已经比较饱和；审稿人更想看开放域/跨传感器/低重叠的硬场景。

### 12.4 一句话建议

如果继续在 FreeReg 这条线上做，**最值得做的不是“再加一个模块”，而是“换一个能被物理验证的假设空间”或“换一个能改变候选生成的观测源”**；并且先用小样本诊断证明“候选覆盖率/验证器 AUC”有提升，再谈全量。否则很容易重复项目已经跑过的阴性。

---

## 13. 对本项目的直接影响

### 13.1 项目现状（来自仓库内部证据）

- 基线：FreeReg 免训练链路（ZoeDepth 伪深度 + 冻结扩散特征 + 冻结 FCGF + 互选 + 尺度剪枝 + RANSAC）。
- 数据：3DMatch 1,210 对、ScanNet 4,660 对、KITTI-DC 342 对；另有 KITTI-Odometry 00/05/07 自建 324 对。
- 已有文献：149 篇论文笔记、12 条 idea、多个专题（零样本局部几何、位姿评分、结构匹配、跨域最优传输）。
- Anchor v2/v3：三库各 12 对新场景，各 0/36 成功位姿；v3 移动 13 条对应，救回 0、改坏 0；44/514 条准确对应。
- 候选池诊断：失败对里“池缺失”约 490 对（ScanNet 347 + 3DMatch 143），是“选择错误”约 170 对的 2.9 倍；真假边代价 AUC 3DMatch 0.546、ScanNet 0.660；top-1 精度 9.5%/20.2%。
- 已判死：评分/融合、三态可见性、截尾评分、τ 剪枝、种子扩张、免对应搜索、部分 OT、结构选边、伪 RGB 生成、Utonia 替换、渲染验证/位姿假设。
- 仍有正信号：支持度置信（top-1 AUC 0.926/0.890/0.926；弃最低 20% 后 80% 覆盖率准确率 0.981/0.996/0.960），但作为排名项无效。

### 13.2 文献与本项目证据的交汇

| 文献结论 | 本项目对应证据 | 交汇判断 |
|---|---|---|
| 低重叠/结构歧义是核心难题 | 池缺失 ~490 对；0/36 | 一致；项目瓶颈是领域瓶颈的本地版本 |
| 事后剪枝/选择有天花板 | OT/SC²/谱匹配/动态权重/三专家阴性 | 一致；固定候选池上的选择器不值得再投入 |
| 换通用 3D 编码器不一定有用 | Utonia 24 对 0/24、60 对 1/60 | 一致；但只否定“通用编码器直接替换”，不否定“对齐目标匹配的冻结表示” |
| 位姿空间/渲染验证是活方向 | 项目渲染验证阴性（独立数据无增益；粗搜索 1/16） | 部分矛盾；项目条件下的验证器判别力不足，不能推出领域整体无效 |
| 深度尺度是室外主误差 | KITTI 深度比值 1.06@0–5 m → 0.62@40–80 m；逐对二次标定掉点 | 一致；但“低自由度 + 锚点”的校准还没试 |
| 置信/弃配是有信息的 | 支持度 AUC 0.89–0.93；排名无效 | 一致；应做第二置信头，不做排名项 |
| 开放域是 2025–2026 主线 | 项目目前以三库同域为主 | 项目需要补跨数据集/跨传感器评测，才能讲“免训练”的优势 |

### 13.3 三条与证据不冲突的下一步（不是研究方案，只是方向筛选）

> 用户本轮明确说不需要生成研究方案；这里只给“哪些方向与文献+项目证据不冲突”，供后续单独立项时参考。

1. **观测侧：换一个与跨模态对齐目标更匹配的冻结表示，并先做候选覆盖率诊断。**
   - 不直接换通用 3D 编码器（Utonia 已阴性），而是换“深度条件/法向/跨模态蒸馏”的冻结表示；先看候选池真值覆盖率，不先跑全量。
   - 需要的证据：在固定 24/36 对上，候选池真值覆盖率相对 FreeReg 提升；速度 ≤3×。

2. **假设侧：位姿空间 + 判别力足够的物理验证器。**
   - 不重复“粗搜索 + 渲染一致性”的阴性；先单独测量验证器在“真位姿/假位姿”上的 AUC，AUC 不够就不做搜索。
   - 需要的证据：验证器 AUC 显著高于现有代价（0.55/0.66）；在 36 对上能救回至少若干对；速度可控。

3. **评价侧：把“弃配/不确定性”做成第二置信头，并用跨数据集评测讲泛化。**
   - 支持度置信已有正信号；把它从“排名项”改成“独立置信头/弃配”，不改变 top-1。
   - 需要的证据：置信 AUC、弃配后的覆盖率/准确率、跨库方向一致；不牺牲原 RR。

### 13.4 不建议再投入的方向

- 在固定候选池上再加一个剪枝/选边/重排模块（项目已多条阴性）。
- 再训练一个 I2P 主干（违反项目“不训练”约束，且领域已拥挤）。
- 用通用 3D 基础模型直接替换 FCGF（Utonia 阴性）。
- 伪 RGB 生成 + 通用匹配（项目已关闭；C-GenReg 的重型链路也不符合 3× 预算）。
- 只追室内 RR 的模块级增量（审稿人已经看过太多）。

---

## 14. 参考文献

> 只列本文实际使用的文献；DOI/arXiv 来自 OpenAlex/arXiv/出版社页面。未取得摘要的文献在正文中已标注。

### 近三年 I2P 主线

1. Li, J.; Lee, G. H. **DeepI2P: Image-to-Point Cloud Registration via Deep Classification.** CVPR 2021. DOI: 10.1109/CVPR46437.2021.01570; arXiv:2104.03501.
2. Wang, B.; Chen, C.; Cui, Z.; et al. **P2-Net: Joint Description and Detection of Local Features for Pixel and Point Matching.** ICCV 2021. DOI: 10.1109/ICCV48922.2021.01570; arXiv:2103.01055.
3. Ren, S.; et al. **CorrI2P: Deep Image-to-Point Cloud Registration via Dense Correspondence.** IEEE TCSVT 2022. DOI: 10.1109/TCSVT.2022.3208859; arXiv:2207.05483.
4. Li, M.; Qin, Z.; Gao, Z.; et al. **2D3D-MATR: 2D-3D Matching Transformer for Detection-free Registration between Images and Point Clouds.** ICCV 2023. DOI: 10.1109/ICCV51070.2023.01299; arXiv:2308.05667.
5. Zhou, J.; Ma, B.; Zhang, W.; et al. **Differentiable Registration of Images and LiDAR Point Clouds with VoxelPoint-to-Pixel Matching.** NeurIPS 2023. arXiv:2312.04060.
6. Wang, H.; Liu, Y.; Wang, B.; et al. **FreeReg: Image-to-Point Cloud Registration Leveraging Pretrained Diffusion Models and Monocular Depth Estimators.** ICLR 2024. arXiv:2310.03420.
7. Kang, S.; Liao, Y.; Li, J.; et al. **CoFiI2P: Coarse-to-Fine Correspondences-Based Image to Point Cloud Registration.** IEEE RA-L 2024. DOI: 10.1109/LRA.2024.3466068.
8. **MaFreeI2P: A Matching-Free Image-to-Point Cloud Registration Paradigm with Active Camera Pose Retrieval.** ICME 2024. DOI: 10.1109/ICME57554.2024.10687475; arXiv:2408.02392.
9. Bie, L.; Pan, S.; Li, S.; et al. **GraphI2P: Image-to-Point Cloud Registration with Exploring Pattern of Correspondence via Graph Learning.** CVPR 2025. DOI: 10.1109/CVPR52734.2025.02064.
10. Li, X.; Yang, W.; Deng, J.; et al. **Implicit Correspondence Learning for Image-to-Point Cloud Registration.** CVPR 2025. DOI: 10.1109/CVPR52734.2025.01577.
11. Cheng, Z.; Deng, J.; Li, X.; et al. **CA-I2P: Channel-Adaptive Registration Network with Global Optimal Selection.** ICCV 2025. DOI: 10.1109/ICCV51701.2025.02575.
12. Mu, J.; Ren, C.; Zhang, W.; et al. **Diff2I2P: Differentiable Image-to-Point Cloud Registration with Diffusion Prior.** ICCV 2025. DOI: 10.1109/ICCV51701.2025.02391.
13. An, P.; Yang, J.; Peng, M.; et al. **Top-I2P: Explore Open-Domain Image-to-Point Cloud Registration Using Topology Relationship.** IJCAI 2025. DOI: 10.24963/ijcai.2025/76.
14. Peng, M.; An, P.; Yang, Y.; Liu, Q. **LDF-I2P: Learning Discriminative Cross-Modality Features for Image-to-Point Cloud Registration.** IEEE TIM 2025. DOI: 10.1109/TIM.2025.3600725.
15. Li, X.; Yang, W.; Cheng, Z.; et al. **RayI2P: Learning Rays for Image-to-Point Cloud Registration.** ICLR 2026. OpenAlex record; 项目笔记 `research-wiki/papers/al2026_rayi2p_learning_rays.md`.
16. An, P.; Ding, J.; Yang, J.; et al. **Hg-I2P: Bridging Modalities for Generalizable Image-to-Point-Cloud Registration via Heterogeneous Graphs.** CVPR 2026. arXiv:2603.27969.
17. Huang, S.; Lin, C.; Zhao, Y. **DepthI2P: Towards Generalized Image-to-Point Cloud Registration Leveraging Depth Estimation.** IEEE TMM 2026. DOI: 10.1109/TMM.2026.3733556.
18. Li, Z.; Sun, X.; Shen, X.; et al. **ZIL: Zero-shot Image-to-LiDAR Registration.** arXiv:2609.22716 (2026).
19. **Adaptive Agent Selection and Interaction Network for Image-to-Point Cloud Registration.** AAAI 2026. DOI: 10.1609/aaai.v40i5.37329.
20. **PGCR: Pose-Geometry Coupled Reasoning for Image-to-Point Cloud Registration.** LNCS 2026. DOI: 10.1007/978-3-032-37032-7_36. （摘要未取得）
21. **CylindFormer: Image-to-Point Cloud Registration with Cylindrical Transformer.** IJCV 2026. DOI: 10.1007/s11263-026-02747-w. （摘要未取得）

### 零样本/基础模型/点云配准

22. Wang, S.; Lerer, A.; Torralba, A.; et al. **DUSt3R: Geometric 3D Vision Made Easy.** CVPR 2024. DOI: 10.1109/CVPR52733.2024.01956; arXiv:2312.14132.
23. Leroy, V.; Cabon, Y.; Revaud, J. **Grounding Image Matching in 3D with MASt3R.** ECCV 2024. DOI: 10.1007/978-3-031-73220-1_5; arXiv:2406.09756.
24. Wang, J.; Chen, M.; Karaev, N.; et al. **VGGT: Visual Geometry Grounded Transformer.** CVPR 2025. DOI: 10.1109/CVPR52734.2025.00499; arXiv:2503.11651.
25. Edstedt, J.; Sun, Q.; Bökman, G.; et al. **RoMa: Robust Dense Feature Matching.** CVPR 2024. DOI: 10.1109/CVPR52733.2024.01871; arXiv:2305.15404.
26. He, X.; Yu, H.; Peng, S.; et al. **MatchAnything: Universal Cross-Modality Image Matching with Large-Scale Pre-Training.** arXiv:2501.07556 (2025).
27. **PointVGGT: Zero-Shot Multiview RGB-D Point Cloud Registration with Visual Geometry Foundation Priors.** arXiv:2610.11612 (2026).
28. **UniCorrn: Unified Correspondence Transformer Across 2D and 3D.** CVPR 2026. arXiv:2605.04044.
29. Seo, M.; Lim, H.; Lee, K.; et al. **BUFFER-X: Towards Zero-Shot Point Cloud Registration in Diverse Scenes.** ICCV 2025. arXiv:2503.07940.
30. **ZeroReg: Zero-Shot Point Cloud Registration with Foundation Models.** arXiv:2312.03032 (2023).
31. **RARE: Refine Any Registration of Pairwise Point Clouds via Zero-Shot Learning.** ICCV 2025. DOI: 10.1109/ICCV51701.2025.02464.
32. **Zero-Shot RGB-D Point Cloud Registration with Pre-Trained Large Vision Model.** CVPR 2025. DOI: 10.1109/CVPR52734.2025.01579.
33. **Register Any Point: Scaling 3D Point Cloud Registration by Flow Matching.** LNCS 2026. DOI: 10.1007/978-3-032-37369-4_2; arXiv:2512.01850.
34. **XoFTR: Cross-modal Feature Matching Transformer.** CVPRW 2024. DOI: 10.1109/CVPRW63382.2024.00431.
35. **MINIMA: Modality Invariant Image Matching.** CVPR 2025. DOI: 10.1109/CVPR52734.2025.02147.

### 经典

36. Zeng, A.; Song, S.; Nießner, M.; et al. **3DMatch: Learning Local Geometric Descriptors from RGB-D Reconstructions.** CVPR 2017. DOI: 10.1109/CVPR.2017.29.
37. Choy, C.; Park, J.; Koltun, V. **Fully Convolutional Geometric Features.** ICCV 2019. DOI: 10.1109/ICCV.2019.00905.
38. Sarlin, P.-E.; DeTone, D.; Malisiewicz, T.; Rabinovich, A. **SuperGlue: Learning Feature Matching with Graph Neural Networks.** CVPR 2020. DOI: 10.1109/CVPR42600.2020.00499.
39. Sun, J.; Shen, Z.; Wang, Y.; et al. **LoFTR: Detector-Free Local Feature Matching with Transformers.** CVPR 2021. DOI: 10.1109/CVPR46437.2021.00881.
40. Yang, H.; Shi, J.; Carlone, L. **TEASER: Fast and Certifiable Point Cloud Registration.** IEEE T-RO 2020. DOI: 10.1109/TRO.2020.3033695.
41. Lepetit, V.; Moreno-Noguer, F.; Fua, P. **EPnP: An Accurate O(n) Solution to the PnP Problem.** IJCV 2009. DOI: 10.1007/s11263-008-0152-6.
42. Yang, J.; Li, H.; Campbell, D.; Jia, Y. **Go-ICP: A Globally Optimal Solution to 3D ICP Point-Set Registration.** IEEE TPAMI 2016. DOI: 10.1109/TPAMI.2015.2513405.
43. Qin, Z.; Yu, H.; Wang, C.; et al. **GeoTransformer: Fast and Robust Point Cloud Registration with Geometric Transformer.** IEEE TPAMI 2023. DOI: 10.1109/TPAMI.2023.3259038.

### 综述

44. Zhang, Y.-X.; Gui, J.; Yu, B.; et al. **Deep Learning-Based Point Cloud Registration: A Comprehensive Survey and Taxonomy.** IJCV 2026. DOI: 10.1007/s11263-025-02723-w; arXiv:2404.13830.
45. **A Comprehensive Survey and Taxonomy on Point Cloud Registration Based on Deep Learning.** IJCAI 2024. DOI: 10.24963/ijcai.2024/922.
46. **Rigid pairwise 3D point cloud registration: A survey.** Pattern Recognition 2024. DOI: 10.1016/j.patcog.2024.110408. （摘要未取得）
47. Ma, J.; Jiang, X.; Fan, A.; et al. **Image Matching from Handcrafted to Deep Features: A Survey.** IJCV 2020. DOI: 10.1007/s11263-020-01359-2.
48. Zhang, S.; Li, Z.; Zhang, K.; et al. **Deep Learning Reforms Image Matching: A Survey and Outlook.** arXiv:2506.04619 (2025; v2 2026).
49. **Deep Learning for Visual Localization and Mapping: A Survey.** IEEE TNNLS 2023. DOI: 10.1109/TNNLS.2023.3309809.
50. **Cross-source point cloud registration: Challenges, progress and prospects.** Neurocomputing 2023. DOI: 10.1016/j.neucom.2023.126383. （摘要未取得）

### 基金项目（MedSci 检索页）

51. 李渭，南昌大学，**面向移动重定位的可见光图像到 LiDAR 点云跨域配准关键技术研究**，2024，32 万元，地区科学基金（信息科学部）。https://www.medsci.cn/sci/nsfc_show.do?id=07a8141182992
52. 杨佳琪，西北工业大学，**降质点云三维配准重建方法研究**，2024，50 万元，面上项目（信息科学部）。https://www.medsci.cn/sci/nsfc_show.do?id=bd32140366871
53. 张蕊，华北水利水电大学，**点云影像耦合的城市场景稀疏深度感知及其可靠性分析**，2024，46 万元，面上项目（地球科学部）。https://www.medsci.cn/sci/nsfc_show.do?id=b2ef140644650
54. 武越，西安电子科技大学，**面向点云配准的特征学习模型与方法**，2023，53 万元。https://www.medsci.cn/sci/nsfc_show.do?id=bf9010e528676
55. 武博，首都医科大学，**手术导航系统中术前与术中低重叠率点云配准研究**，2023，18 万元，北京市自然科学基金面上项目。MedSci 查询页（关键词“点云配准”）。
56. 朱宁宁，武汉大学，**基于场景感知的车载全景图像序列与激光点云融合方法**，2022，30 万元。https://www.medsci.cn/sci/nsfc_show.do?id=00d410453e2f4
57. 柳景斌，武汉大学，**面向无人系统的基于带地理标签的图像和激光点云数据的全局定位技术研究**，2022，10 万元。https://www.medsci.cn/sci/nsfc_show.do?id=f512101e12152
58. 王满宁，复旦大学，**基于空间变换分解的快速、全局优化点云配准方法的研究**，2021，59 万元。MedSci 查询页（关键词“点云配准”）。

### 学位论文

59. Feng, S. **Point cloud registration under low overlap and structural ambiguity.** Doctoral Thesis, University of Western Australia, 2026. DOI: 10.26182/ee7m-rv18.
60. Dutta, S. **Rigid and Non-Rigid Point Cloud Registration with Applications.** Doctoral Thesis, TU Dresden, 2026. https://tud.qucosa.de/id/qucosa%3A106621
61. Cheng, W. **Methods for large-scale image-based localization using structure-from-motion point clouds.** Doctoral Thesis, Nanyang Technological University, 2020. DOI: 10.32657/10356/137803.
62. Slimani, K. **Deep learning methods for 3D pose estimation and point cloud registration.** Doctoral Thesis, 2025. DOI: 10.70675/91d254ebz800az4131zad7dz4ad32d5fb9a5.

---

## 15. 这份材料不能支持的结论

1. **不能支持“某方法全面优于某方法”**。没有统一复现；不同论文的数据集/训练量/评测协议不同。
2. **不能支持“免训练方法已经达到训练式 SOTA”**。FreeReg 的 +20.6% IR 是对 2024 年之前的基线自报；2025–2026 年的训练式方法（Top-I2P/Hg-I2P/CA-I2P 等）没有在同一协议下与 FreeReg 比较。
3. **不能支持“位姿空间/渲染验证一定有效”**。项目自己的渲染验证是阴性；文献里的 MaFreeI2P/RARE/Diff2I2P 都需要训练或初始位姿。
4. **不能支持“通用 3D 基础模型可以直接替换 FreeReg 的几何分支”**。Utonia 阴性；UniCorrn 只做到描述子替换和原生路径可复现，尚未跑六指标。
5. **不能支持“零样本 = 免训练”**。ZIL/Buffer-X 都是大规模训练后零样本评测；和 FreeReg 的“免任务训练”不是一回事。
6. **不能支持“中国基金项目全景”**。MedSci 是二级库，检索只覆盖标题关键词，可能漏掉未收录/未公开项目；批准号未显示。
7. **不能支持“中文博士论文已系统覆盖”**。CNKI/万方本轮不可用；只收录了 4 篇能拿到公开摘要的英文/国际博士论文。
8. **不能支持“2026 年论文的最终结论”**。部分论文是预印本/刚录用，最终版可能修改数字或结论。
9. **不能把“固定候选池上的选择失败”扩大成“图/结构方法无效”**。Hg-I2P、Top-I2P、CA-I2P 在选择之前就改了特征或跨模态交互，和本项目测过的“在固定池上再加选择器”不是同一件事；本项目的阴性只否定后者。
10. **不能断言“候选池是唯一瓶颈”**。现有汇总（池缺失 ~490 对、AUC 0.55/0.66）支持调整优先级，但不足以排除预测几何、候选空间分布、求解环节的独立贡献。
11. **不能把机制分析当成作者做过的实验**。本文第 4、11 节里凡是没有引用具体实验数字的“共同弱点”，都是机制推断；不能写成“论文证明了该模块无效”。

---

## 16. 待补

- ~~精读 Top-I2P~~（已完成，2026-12-06）；继续精读 Hg-I2P、DepthI2P、ZIL、RayI2P、Diff2I2P、UniCorrn、PointVGGT 的全文，补方法模块和实验表格。
- LDF-I2P 需机构权限或作者提供全文；在此之前保持“仅摘要”标注，不作为模块级结论依据。
- 取 3–5 篇综述的 “Challenges/Future Perspectives” 原文段落，逐条对照本文第 11 节。
- 在统一协议下复跑 FreeReg 与 1–2 个 2025–2026 训练式 I2P 方法（如果权重/代码可得），否则不要跨论文比较。
- 补 CNKI/万方中文博士论文（需要机构权限）。
- 补基金项目的批准号（需要 NSFC 共享服务网/MedSci 详情页动态数据）。
- 把本文第 10 节的知识矩阵同步到 `research-wiki/gap_map.md` 的稳定编号（G-xx）。

---

## 17. 外部复核记录

- 复核渠道：Codex MCP → `gpt-6-astra`，推理强度 `max`，只读沙箱。
- 输入：`.scratch_lit/landscape/corpus.md`（43 张已核验的论文卡片 + 项目内部证据），不含本 README 正文，避免“复核自己写的结论”。
- 线程：`01a24acf-3dfe-7f93-a58b-be4229bb9d3f`。
- 复核方结论（原文要点）：“还有值得研究的子问题”；FreeReg 已证明“不做任务专用训练也能做 I2P”；下一步应查清“正确匹配在哪里丢失、预测几何是否满足配准条件、冻结模型在新场景缺什么信息”。

### 17.1 复核方指出的问题（已核对并采纳）

| 复核意见 | 处理 |
|---|---|
| 语料里“3DMatch”卡片被错误匹配成 2D3D-MATR（子串匹配 `3d-matching` 命中） | 已更换为正确的 3DMatch 记录（CVPR 2017，DOI 10.1109/CVPR.2017.29），并在语料末尾加更正说明；本文第 7 节引用的是独立核验过的 DOI，不受影响 |
| 前馈/免训练/零样本是三个不同口径；FreeReg 含几何求解与两轮精化，不能写成“一次网络前向直接输出位姿” | 已在第 0 节、12.1 节明确区分，并把 FreeReg 的“前馈”限定为“无迭代优化器、无任务训练” |
| MaFreeI2P 是迭代检索，DeepI2P 含逆投影优化，不能算严格单次前馈 | 已在第 4 节路线 D 增加“口径提醒” |
| 冻结现成权重 ≠ 原方法没训练；ZIL/UniCorrn 卡片里明确有训练 | 已在 12.1、15 节写明；ZIL 在表中标注“训练量巨大，不是免训练” |
| “池缺失”和“池内有但评分找不出”必须分开；(a) 只能改观测/假设，(b) 才值得做选择器 | 已写入 11.2 第 1 条 |
| 要区分整体尺度误差与局部形状误差；后者不能被全局校正吸收 | 已写入 11.2 第 2 条；同时指出项目只做过整体校正，局部形状误差未单独测 |
| 粗语义相似 ≠ 精确空间定位 | 已写入 11.2 第 5 条（原稿只在 13.2 隐含） |
| 不能把“固定候选池选择失败”扩大成“图方法无效” | 已写入 15 节第 9 条 |
| 不能断言候选池是唯一瓶颈 | 已写入 15 节第 10 条 |
| 机制推断不能包装成作者做过的实验 | 已写入 15 节第 11 条 |

### 17.2 复核方未覆盖、本文保留的内容

复核方只看到论文卡片，没有看到本机实验树、`refine-logs/` 里的逐阶段诊断和 `research-wiki/papers/` 的 149 篇笔记。因此本文第 13 节的项目证据（Anchor v2/v3 0/36、44/514、支持度 AUC、深度比值、Utonia 阴性等）属于复核输入之外的内部证据，复核方没有对这些数字做独立判断；引用时仍以仓库原始记录为准。

### 17.3 复核方的保留意见

复核方明确说：材料不足以证明某个新模块一定有效，也不能证明本文列出的问题“从未被别人研究”；本文第 12.3 节的“拥挤/不适合”判断是机制推断 + 项目阴性证据的组合，不是文献计量结论。
