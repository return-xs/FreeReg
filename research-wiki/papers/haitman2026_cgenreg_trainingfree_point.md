---
type: paper
node_id: paper:haitman2026_cgenreg_trainingfree_point
title: "C-GenReg: Training-Free 3D Point Cloud Registration by Multi-View-Consistent Geometry-to-Image Generation with Probabilistic Modalities Fusion"
authors: ["Yuval Haitman", "Amit Efraim", "Joseph M. Francos"]
year: 2026
venue: "CVPR 2026"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["点云配准", "生成式先验", "训练无关"]
added: 2026-12-04T00:00:00Z
---

# C-GenReg: Training-Free 3D Point Cloud Registration by Multi-View-Consistent Geometry-to-Image Generation with Probabilistic Modalities Fusion

## One-line thesis

3D 点云配准之所以难，是因为 3D 没有像图像那样的基础模型；那就把几何"翻译"成图像——用 World Foundation Model（Cosmos-Transfer）从深度序列生成多视角一致的 RGB，让任务型视觉基础模型（MASt3R）在图像域提对应，再把图像分支和几何分支的对应**后验概率**用 Noisy-AND 融合；全程零训练、即插即用。

## Problem / Gap

- 任务是**点云-点云**配准（注意：不是 image-to-point-cloud）：给源点云 `P ∈ R^{N×3}` 和目标点云 `Q ∈ R^{M×3}`，估计 `(R,t) ∈ SE(3)`。
- 论文指出的核心问题：**学习型 3D 特征提取器强域依赖**。在室内 RGB-D 场景训得好的 FCGF/Predator/GeoTransformer，换到不同传感器、不同点密度、室外 LiDAR 就明显退化。根源是 3D 领域**没有**像图像那样的"基础模型"（论文明确写 "An analogous foundation model for 3D point clouds is still absent"）。
- 图像域已经解决了这个问题：Vision Foundation Models（VFMs）在海量异构数据上训练，泛化强。所以自然的想法是把 3D 几何转到图像域，借 VFM 的先验。
- 但"几何→图像"要成立，生成出来的 RGB 必须同时满足两条：(i) **几何一致**——和输入深度对得上；(ii) **多视角一致**——从源视角和目标视角生成的图，外观要互相对得上。缺一条，生成图就会漂移或几何扭曲，对应全错。
- 现有生成式配准方法（GPCR 等）的两个缺陷：
  1. **单视角生成**，没有处理多视角几何关系的机制，通常要**微调**才能强制多视角一致；不微调就掉点。
  2. **融合方式粗糙**：直接把两种模态的特征 concat（feature concatenation），忽略了每种模态自己的归纳偏置和"对应本身是概率分布"这件事。

## Method

输入：源点云 `P`、目标点云 `Q`。

两条并行分支 + 一个融合：

- **生成 RGB 分支**：每片点云先渲染/取**时序深度帧** `{D}_l=1..L`（室内数据集本来就是多帧融合成 TSDF/voxel，直接把原始帧序列拿来用；LiDAR 则虚拟相机投影成深度图）。把源和目标的深度序列**按时间拼成一段 depth video**，送 Cosmos-Transfer-v1（Depth 条件）+ 文本 prompt，生成多视角一致的 RGB。每域选 `K=4` 帧，两两组合成 `K²` 个 view-pair，送 MASt3R（任务型 VFM，专门训来做稠密匹配）提像素特征；用已知内参把像素特征反投回 3D，再用最近邻赋给下采样后的点，得到每点特征。
- **几何分支**：直接用 GeoTransformer 的冻结权重提逐点几何特征。
- **融合**：两个分支各算源-目标特征相似度矩阵，行 softmax（温度 `τ=0.1`）得到对应后验 `p^img`、`p^geo`；用 Noisy-AND 融合成 `p^fuse`；互最近邻取对应；用 SC²-PCR 鲁棒估计 `(R,t)`。

全程所有模型冻结、不微调、不需要任何训练数据。

### 架构总览（模块清单）

| 模块 | 输入 | 输出 | 一句话作用 |
|---|---|---|---|
| 深度帧构造 | 点云 `P,Q`（或数据集原始深度帧） | 两段深度序列 | 给生成模型提供"几何条件"的时序输入 |
| Cosmos-Transfer WFM | 拼接后的 depth video + 文本 prompt | 多视角一致 RGB 序列 | 把几何翻译成图像，且保证跨视角外观一致 |
| 视角选择 + MASt3R VFM | 每域 `K=4` 帧，`K²` 个 pair | 像素级稠密特征（d_img=24） | 用任务型 VFM 在图像域找稠密对应 |
| 2D→3D 反投 + 最近邻 | 像素特征、深度、内参、点云 | 逐点图像特征 `F^img` | 把图像特征对齐到点云维度 |
| 几何分支（GeoTransformer） | 原始点云 | 逐点几何特征（d_geo=256） | 提供不受生成质量影响的几何证据 |
| Match-then-Fuse（Noisy-AND） | `p^img`、`p^geo` | 融合后验 `p^fuse` | 概率层面融合，保留各自归纳偏置，无需学习 |
| 位姿估计 | `p^fuse` + 互最近邻 | `(R,t)` | SC²-PCR 鲁棒求解 |

### 模块 1：World Foundation Model 多视角一致生成

- **解决什么问题**：把 3D 几何转到图像域，同时满足"几何一致 + 多视角一致"。这是整条路线能否成立的前提。
- **输入 / 输出**：源/目标各自的深度序列（拼接成一段 depth video）+ 固定结构的文本 prompt；输出多视角一致的 RGB 序列。
- **关键运算**：
  - 深度来源：室内数据集（3DMatch、ScanNet）的点云本来就是 `L` 帧深度融合成 TSDF/voxel 的，直接把**原始时序深度帧**拿来当条件。LiDAR 没有这个格式，就架一个虚拟相机把 3D 点投上去，模拟出深度帧。
  - 拼接：Cosmos-Transfer 期望"深度视频"输入，所以把源序列和目标序列**按时间维拼接**成一段，让模型在同一个生成过程里同时看到两个视角——这是强制跨视角一致的关键技巧。
  - Prompt：固定前缀（指示模型把输入当两段相关序列、保持真实感和多视角一致）+ 一句短场景描述（"a kitchen"之类）。
- **设计动机**：为什么不微调？因为 WFM 本身就在世界尺度数据上训过，具备多视角几何推理能力，开箱即用；微调会引入训练数据，破坏"零样本"。
- **消融证据**：论文没有直接"去掉 WFM"的消融（去掉就没输入了），但做了 **prompt 鲁棒性**实验（Fig. 4）：场景特定 prompt 与泛化 prompt 差别可忽略；极简 prompt（"indoor scene"）仍保持"reasonably strong"；但**语义错误的 prompt（"snowy forest"）显著掉点**。说明方法需要粗略的场景语义，但不需要精细描述。

### 模块 2：任务型 VFM（MASt3R）+ 视角选择

- **解决什么问题**：生成图有了，还需要一个"擅长找稠密对应"的特征提取器。通用视觉模型（DINOv2）的特征是为分类/检索训的，和匹配目标不对齐。
- **输入 / 输出**：RGB 图对 → 像素级特征 `F^img`（`d_img=24`）。
- **关键运算**：
  - MASt3R 用 cross-attention decoder，**同一张图配不同目标图会得到不同特征**。所以不能只取一帧：每域采样 `K` 个视角，两两组合评估 `K²` 个 pair，得到 `K²` 组条件特征。
  - 相似度取跨视角最大：`S^img = max_{k∈{1..K²}} F^img_src,k (F^img_tgt,k)^T`。即"只要有一对视角能对上，就算对上"。
  - 反投：用深度和内参把像素特征投回 3D；稠密图像特征（HW）远多于下采样后的点数，用最近邻查询把特征赋给每个点，使两模态维度一致。
- **设计动机**：`K` 越大视角覆盖越好，但成本按 `K²` 涨；原始 `L` 帧高度相关，所以 `K ≪ L` 就够。实测 `K=4`（`L=50`）。
- **消融证据**（Table 4 上半，只用 VFM 分支、无几何分支、无融合）：
  - DINOv2（通用）：5° 旋转准确率 57.6%、mean RRE 27.4°、mean RTE 73.3 cm。
  - RoMa（DINO 微调做配准）：82.6% / 9.0° / 34.5 cm。
  - MASt3R（任务型）：82.7% / 11.7° / 32.5 cm。
  - 作者结论：任务型 VFM 比通用 VFM 好约 2 倍（mean RTE）到 3 倍（mean RRE）。MASt3R 与 RoMa 精度接近，选 MASt3R 是因为特征更稠密、更好接融合。

### 模块 3：几何分支（GeoTransformer）

- **解决什么问题**：生成图再像，也可能丢几何细节或引入生成伪影；原始点云里的结构信息是"第一手证据"，不能丢。
- **输入 / 输出**：原始 `P, Q` → 逐点特征 `F^geo`（`d_geo=256`）。
- **关键运算**：冻结的 GeoTransformer 提特征，算 `S^geo = F^geo_src (F^geo_tgt)^T`。
- **设计动机**：双分支互补——图像分支强在语义/纹理泛化，几何分支强在精确结构。而且几何分支不依赖生成质量，相当于一个"保底"。
- **消融证据**（Table 4 下半，固定 MASt3R）：分别接 FCGF、Predator、GeoTransformer 三个几何骨干，**每一个**都比它自己的原始基线好（对比 Table 1），说明 C-GenReg 是"通用增强器"而不是只对某个骨干有效。其中 GeoTransformer 最好：Noisy-AND 下 5°/10°/45° = 94.2/97.5/98.3，mean RRE 3.8°、mean RTE 11.9 cm。

### 模块 4：Match-then-Fuse 概率融合（Noisy-AND）

- **解决什么问题**：两个分支给出两个相似度矩阵，怎么合成一个？直接 concat 特征（GPCR/ZeroMatch 的做法）忽略了两种模态的归纳偏置，也忽略了"对应是概率"这件事。
- **输入 / 输出**：`p^img_ij`、`p^geo_ij`（各自由 `Softmax_j(S_ij/τ_m)` 得到）；输出融合后验 `p^fuse_ij`。
- **关键运算**：
  - 条件独立假设：`S^img ⊥ S^geo | M_ij`，即在"是否真对应"已知时，两个分支的相似度条件独立（因为一个吃生成图、一个吃原始几何，处理的是不同域）。
  - Bayes 融合（Noisy-AND）：
    `p^fuse = p^img p^geo (1−π) / [ p^img p^geo (1−π) + (1−p^img)(1−p^geo) π ]`
    `π_ij = Pr(M_ij=1)` 是先验匹配概率；无先验时取均匀 `π = 1/(N_src N_tgt)`。
  - 另有一个 Noisy-OR 变体：`p^Noisy-OR = 1 − (1−p^img)(1−p^geo)`，语义是"任一分支支持就算支持"。
- **设计动机**：Noisy-AND 是"两个分支都说是，才更可信"——偏保守、精度高，适合"少量可靠对应就够解位姿"的配准；Noisy-OR 是"任一说是就信"，召回高但容易引离群点。作者最终选 Noisy-AND。
- **消融证据**（Table 4，GeoTransformer 骨干）：
  - Concat：79.4/83.4/86.1，mean RRE 21.9°、mean RTE 60.1 cm。
  - Noisy-OR：94.2/97.4/98.0，3.9°、12.1 cm。
  - **Noisy-AND：94.2/97.5/98.3，3.8°、11.9 cm**。
  - 相对 concat，mean RRE 降约 5.8 倍、mean RTE 降约 5.0 倍（论文说"up to 5×"）。

### 模块 5：位姿估计

- **解决什么问题**：从融合后验里取出对应并求刚体变换。
- **关键运算**：互最近邻取对应；`π` 取均匀先验；用 SC²-PCR 做鲁棒估计（与 GPCR 一致），而不是普通 RANSAC。
- **设计动机**：融合后验仍会有离群点，SC²-PCR 的空间一致性比 RANSAC 稳。
- **消融证据**：论文未单独消融 SC²-PCR。

## Key Results

**3DMatch（Table 1，室内 RGB-D，主评测集）**

| 方法 | 旋转 5°/10°/45° (%) | mean RRE (°) | 平移 5/10/25 cm (%) | mean RTE (cm) |
|---|---|---|---|---|
| GeoTransformer | 88.9 / 91.8 / 93.3 | 12.0 | 59.8 / 81.0 / 90.1 | 24.6 |
| FCGF | 90.4 / 93.7 / 94.8 | 9.4 | 53.4 / 79.3 / 91.0 | 19.2 |
| GPCR（生成式，需微调） | 94.3 / 96.7 / 98.1 | 4.5 | 54.3 / 81.5 / 93.1 | 12.5 |
| ZeroMatch（RGB-D） | 93.5 / 97.1 / 98.4 | 3.6 | 52.8 / 81.0 / 94.1 | 10.8 |
| **C-GenReg** | 94.2 / 97.5 / **98.3** | **3.8** | **57.5** / 82.0 / **95.7** | **11.9** |
| C-GenReg-Oracle（用真 RGB） | 95.1 / 99.6 / 99.8 | 2.1 | 62.2 / 84.1 / 98.3 | 7.3 |

- 相比 GeoTransformer，mean RTE 从 24.6 降到 11.9（接近腰斩），mean RRE 从 12.0 降到 3.8。
- 相比 GPCR：C-GenReg 在多数指标更好，但 GPCR 在 5° 旋转准确率上高 0.1 个百分点（94.3 vs 94.2）。
- Oracle 上下界说明：用真 RGB 能到 mean RTE 7.3，说明**生成图与真图之间还有约 4.6 cm 的差距**，这是生成质量的"天花板代价"。

**ScanNet（Table 2，跨数据集泛化，全部方法在 3DMatch 训练）**

| 设定 | 方法 | 5°/10°/45° (%) | mean RRE | mean RTE (cm) |
|---|---|---|---|---|
| Hard（帧间隔 50） | GPCR | 82.9 / 90.0 / 94.4 | 8.4 | 21.7 |
| Hard | **C-GenReg** | **88.7 / 92.9 / 94.9** | **7.8** | 23.0 |
| SuperGlue split | RoITr | 88.4 / 91.2 / 93.2 | 11.1 | 33.8 |
| SuperGlue split | **C-GenReg** | **89.5 / 92.0 / 94.6** | **8.4** | **32.2** |

- Hard split 上旋转全面更好，但 mean RTE 23.0 略差于 GPCR 的 21.7——作者没解释这个反差。SuperGlue split 上 GPCR 代码不可用，未参与比较。

**Waymo（Table 3，室外 LiDAR，1,500 对，帧间隔 ≥50，30 m 内）**

| 方法 | 1°/2°/5° (%) | mean RRE (°) | 0.6/1/2 m (%) | mean RTE (m) |
|---|---|---|---|---|
| GeoTransformer | 17.0 / 39.6 / 80.8 | 7.3 | 2.2 / 18.4 / 59.5 | 4.1 |
| FCGF | 14.7 / 27.7 / 55.5 | 15.4 | 2.2 / 5.1 / 26.6 | 7.4 |
| Predator | 21.0 / 49.0 / 65.1 | 10.0 | 1.4 / 13.3 / 61.9 | 4.9 |
| **C-GenReg** | **61.8 / 76.2 / 86.3** | **2.4** | **41.1 / 52.9 / 64.6** | **1.7** |

- 这是论文最醒目的结果：1° 旋转准确率从 21.0% 提到 61.8%，mean RTE 从 4.1 m 降到 1.7 m。作者称是"首个在真实室外 LiDAR 上成功运行的生成式配准框架"。
- 注意：这些对比方法都是在 KITTI 上训练的，跑 Waymo 属于跨数据集；C-GenReg 的"零样本"优势在跨传感器场景被放大。

**代价**：正文明确说 runtime 分析放在补充材料，**论文未报告主文中的推理时间、显存、参数量**。可推断的开销：Cosmos-Transfer 生成一段 `L=50` 帧的视频 + `K²=16` 次 MASt3R 前向 + GeoTransformer 一次前向，成本远高于单次前向的配准方法。

## Assumptions

1. **能拿到时序深度帧**（`L=50`）：室内数据集天然满足（点云本来就是多帧融合的）；LiDAR 需要虚拟相机投影来"伪造"深度帧，等于假设单视角投影足以代表 360° 几何。
2. **相机内参已知**（反投 2D→3D、虚拟相机投影都要）。
3. **需要一段粗略的场景语义**：prompt 里要有"室内/室外/街道"级别的描述；语义错误会显著掉点。
4. 场景静态：源和目标深度序列拼成一段视频，隐含"两个视角看的是同一个不动的世界"。
5. WFM 生成的多视角一致 RGB **与真实外观可以不同**，只要几何一致；这是论文明确允许的（"colors and textures may differ"）。
6. 两个分支条件独立：`S^img ⊥ S^geo | M_ij`。这是 Noisy-AND 推导的前提，实际上两个分支都从同一份几何来，独立性是近似。
7. 先验 `π` 均匀：`1/(N_src N_tgt)`，即没有任何"哪些点更可能匹配"的先验。
8. 点云有真实尺度（室内 TSDF / LiDAR 都是），不需要单目尺度估计。
9. 评测数据与预训练模型的数据分布不能差太远：MASt3R/GeoTransformer/Cosmos 都是在自然图像/室内外场景上训的。

## Limitations / Failure Modes

1. **论文没解决的问题**：论文没有局限性章节，结论全是正面。唯一接近"承认"的是与 RGB-D 方法的比较"not strictly fair"（因为 C-GenReg 只用点云输入）。
2. **论文回避/没讨论的问题**：
   - **计算成本完全不提**：正文把 runtime 推给补充材料。Cosmos-Transfer 生成 50 帧视频 + 16 次 MASt3R 前向，这个量级对"即插即用"的说法是巨大反差；论文只强调"无需训练"，没强调"推理很贵"。
   - **"training-free"的边界**：所有模块确实冻结，但 GeoTransformer、MASt3R、Cosmos 都是**在海量数据上训练过的**。这跟 FreeReg 的"免训练"是同一个含义（不针对任务训练），但不能理解成"不需要任何训练数据"。
   - **prompt 依赖**：需要一句场景描述；虽然极简 prompt 可用，但语义错误会显著掉点。论文说"场景上下文通常能从元数据推断"，这是把一个工程依赖轻描淡写了。
   - **LiDAR 只用一个前向虚拟相机**：360° 点云只用了前方视锥，侧后方几何被丢弃；论文没讨论这对 RR 的影响。
   - **ScanNet Hard 的 mean RTE 反而比 GPCR 差**（23.0 vs 21.7），正文没有解释，只说"best overall"。
   - **K² 视角组合的成本**：`K=4` 是折中，论文没给 `K` 的消融曲线，也没说 `K` 增大后精度还涨不涨。
   - **条件独立假设**：两个分支都从同一份几何派生，`S^img ⊥ S^geo | M` 只是近似；论文没有验证这个假设的偏离程度。
3. **什么场景会失效**：
   - **语义 prompt 错误**（把室内说成雪林）：生成图会跑偏，几何一致性崩，对应全错（Fig. 4 明确）。
   - **没有时序深度帧**：单帧点云（例如单次 LiDAR 扫描、单视角深度）无法构造 `L=50` 的视频，Cosmos 的多视角一致性优势消失。
   - **360° 场景**：只用一个前向相机，侧后方没有图像证据；如果重叠区主要在侧面，方法会失效。
   - **大视角差/低重叠**：ScanNet Hard（帧间隔 50）mean RTE 23.0 cm，已经明显差于 3DMatch 的 11.9 cm。
   - **动态场景**：两个视角的深度序列拼成一段视频，如果有运动物体，生成模型会试图"解释"它，产生不一致。
   - **极稀疏 LiDAR**：Waymo 的 1° 准确率 61.8%，虽然相对基线大涨，但绝对精度仍不高；更低线束（32/16 线）会更差。
   - **生成伪影**：WFM 生成的结构性错误（例如把平面生成成曲面）会直接变成错误的图像对应。
   - **尺度不一致**：点云尺度错（单目虚拟点云）时，深度条件与生成几何不匹配。
4. **什么条件下会失败（可检验）**：
   - prompt 语义错误 → Fig. 4 显示显著退化（正文未给具体数字，只给了曲线）。
   - 若可用的深度帧数远少于 `L=50`（例如只有 1 帧），多视角一致性机制退化，性能应向"单视角生成 + VFM"靠拢（未测）。
   - 若重叠区落在虚拟相机视场外（LiDAR 侧后方），图像分支没有证据，只能靠几何分支，性能应回落到 GeoTransformer 水平（Table 1 的 24.6 cm mean RTE）。
   - 若两个分支高度相关（例如生成图完全由几何分支的特征决定），条件独立假设失效，Noisy-AND 会过度自信；论文未给诊断指标。
   - 计算预算：若单次推理超过应用容忍（论文未报），"即插即用"在实际部署中不成立。

## Reusable Ingredients

- **Noisy-AND / Noisy-OR 概率融合**：**完全无训练、无参数**（除温度 `τ` 和先验 `π`），只需要两个分支各自的相似度矩阵。这是本文对 FreeReg 最直接可用的部件：FreeReg 有 RGB 扩散特征、深度扩散特征、（可选的）几何特征，可以把它们各自的 row-softmax 后验做 Noisy-AND，替代简单的特征 concat 或加权和。
- **"生成多视角一致 RGB 再匹配"的范式**：FreeReg 用的是"深度图直接提扩散特征"，C-GenReg 用的是"先生成 RGB 再用 VFM 匹配"。后者在跨域上更强（Waymo 结果），但成本高得多。可以作为 FreeReg 的"高精度模式"备选。
- **时序深度拼接**：把源/目标深度序列按时间拼成一段视频，是强制跨视角一致的一个零成本技巧；如果 FreeReg 换成视频生成模型，可直接用。
- **2D→3D 反投 + 最近邻对齐维度**：零参数，解决"图像特征 HW 个 vs 点云 N 个"的维度不匹配。
- **任务型 VFM 优于通用 VFM**：这是一条重要的选型经验（DINOv2 vs MASt3R 差 2-3 倍），对 FreeReg 选特征提取器有直接参考价值。
- **不能直接搬的**：
  - Cosmos-Transfer 是重量级 WFM，推理成本极高；FreeReg 的速度预算（3×，约 29 s）很可能装不下"生成 50 帧 + 16 次 MASt3R"。
  - 需要时序深度帧（`L=50`），FreeReg 的评测数据（3DMatch 点云、KITTI LiDAR）不一定能提供同样格式。
  - 方法是点云-点云；FreeReg 是 image-to-point-cloud，图像分支的输入逻辑要改（FreeReg 已经有真图，不需要生成）。

## Open Questions

1. 把 Noisy-AND 融合单独接到 FreeReg 上（RGB 扩散特征分支 + 深度扩散特征分支），3DMatch 的 IR/RR 会变吗？这是零训练、几乎零成本的实验。
2. FreeReg 已经有真 RGB，是否还需要"生成 RGB"？如果只用"真图 + 生成深度图"的双分支，能不能拿到 C-GenReg 在 Waymo 上那种跨域收益？
3. `K=4` 是最优还是成本折中？`K` 从 1 到 8，精度和成本怎么权衡？
4. 条件独立假设在两个分支同源（都来自同一份几何）时偏离多大？有没有 data-driven 的方法估计 `π_ij` 而不是用均匀先验？
5. Waymo 上 1° 旋转准确率 61.8%，剩下 38.2% 失败的原因是什么——生成质量、虚拟相机覆盖、还是 LiDAR 稀疏？论文没有做失败分析。

## Claims

- 主张 1：把几何转到图像域、借 VFM 的泛化能力，可以显著改善跨域点云配准（Waymo 1° 准确率 21.0→61.8）。（证据强度：强；依据：Table 3，但对比方法都在 KITTI 训练，跨域设定对 C-GenReg 有利）
- 主张 2：概率后验融合（Noisy-AND）远好于特征 concat，mean RRE/RTE 改善约 5 倍。（证据强度：强；依据：Table 4）
- 主张 3：任务型 VFM（MASt3R/RoMa）远好于通用 VFM（DINOv2），约 2-3 倍。（证据强度：强；依据：Table 4 上半）
- 主张 4：可以零样本、即插即用地增强任意几何骨干（FCGF/Predator/GeoTransformer 都涨）。（证据强度：强；依据：Table 4 下半）
- 主张 5：首个在真实室外 LiDAR 上成功运行的生成式配准框架。（证据强度：中；依据：Table 3，但"成功"的标准是 1° 61.8%，绝对精度仍有限）
- 主张 6：在 3DMatch 上达到 SOTA。（证据强度：中；依据：Table 1，与 GPCR/ZeroMatch 互有胜负，差距很小）
- 主张 7：多视角一致生成是关键。（证据强度：中；依据：Fig. 4 的 prompt 消融间接支持，但没有"单视角 vs 多视角"的直接对照）

## Connections

_Auto-generated from graph/edges.jsonl._

同批相关（人工补充）：
- RARE（Zheng et al., ICCV 2025）：同样用冻结 ControlNet 的深度扩散特征做点云配准，但 RARE 是"精修"、C-GenReg 是"生成 RGB + VFM"；两文都强调大视差/多视角一致性。
- FreeReg：本文在 related work 里明确讨论，指出 FreeReg 依赖真实 RGB 且任务是 RGB-to-depth，与本文的 geometry-only 不同。
- Diff2I2P（Mu et al., ICCV 2025）：同样用 depth-ControlNet，但用于训练期位姿评分，本文用于推理期生成。
- GraphI2P（Bie et al., CVPR 2025）：同样用虚拟点云桥接，但面向室外 LiDAR 且需要训练。

## Relevance to This Project

FreeReg 是免训练 image-to-point-cloud 配准，冻结扩散特征 + 单目深度，评测 3DMatch/KITTI/ScanNet，速度上限 FreeReg 的 3 倍（约 29 s）。

- **能直接借鉴**：
  1. **Noisy-AND 概率融合**：这是最贴合的一件。FreeReg 可以把自己的多路证据（RGB 扩散特征相似度、深度扩散特征相似度、可选的几何特征相似度）各自 row-softmax 成后验，再 Noisy-AND 融合。零训练、零参数（只有温度 `τ`），实现成本极低。预期收益：减少"单路证据偶然高分"造成的错配。
  2. **"任务型 VFM 优于通用 VFM"的选型经验**：如果 FreeReg 考虑换特征提取器，优先选为匹配训练的模型（MASt3R/RoMa），而不是 DINOv2 这类通用特征。
  3. **2D→3D 反投的最近邻对齐**：FreeReg 已经在做类似的事（深度图特征投到点云），可以对照它的维度对齐方式。
  4. **时序深度拼接**：如果 FreeReg 未来接视频生成模型，这是零成本的跨视角一致技巧。
- **不能直接用**：
  - **Cosmos-Transfer 太重**：生成 50 帧视频 + 16 次 MASt3R 前向，几乎肯定超过 FreeReg 3× 的速度预算；而且 FreeReg 本身已经有真 RGB，不需要"生成 RGB"。
  - **需要时序深度帧 `L=50`**：3DMatch 点云能拆出原始深度帧，但 KITTI LiDAR 只能虚拟相机投影，侧后方信息丢失；FreeReg 的评测流程未必有这一步。
  - **方法是点云-点云**：FreeReg 是 image-to-point-cloud，图像分支的输入是真实图像，不是生成的，整个 pipeline 要重排。
- **如果要用，最小改造**：
  1. **只借融合模块**：FreeReg 输出多路相似度 → 各自 softmax → Noisy-AND → 取对应 → 原有位姿求解。改动量最小，速度不变，先在 3DMatch 上验证。
  2. **借"任务型 VFM 替换"**：如果 FreeReg 的扩散特征在某些场景不够，可以试 MASt3R 特征作为补充分支，再 Noisy-AND 融合；但 MASt3R 需要图像对，FreeReg 有真图，可行。
  3. **不借生成**：Cosmos 的成本与本项目"3× FreeReg"的硬约束冲突，除非只用于离线分析/上限估计（类似 Oracle 实验）。
