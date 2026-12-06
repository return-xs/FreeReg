---
type: paper
node_id: paper:assel2026_generate_reconstruction_space
title: "Generate in Reconstruction Space, Match in Semantic Space: Transport Geometry for One-Step Generation"
authors: ["Hugues Van Assel", "Edward De Brouwer", "Saeed Saremi", "Gabriele Scalia", "Aviv Regev"]
year: 2026
venue: "NeurIPS 2026"
external_ids:
  arxiv: "2606.00514"
  doi: null
  s2: null
tags: ["一步生成", "语义最优传输", "自监督特征"]
added: 2026-12-04T00:00:00Z
---

# Generate in Reconstruction Space, Match in Semantic Space: Transport Geometry for One-Step Generation

## One-line thesis

一步生成模型训练时要在某个空间里比较“生成分布”和“真实分布”；SemOT 的做法是**在 VAE 的重建潜空间里生成，但在一个冻结的自监督（SSL）语义特征空间里做匹配**，用 Sinkhorn divergence 当训练损失。语义特征丢掉了重建细节、内在维度更低，有限 mini-batch 下的最优传输估计更稳，于是 ImageNet 256 的 FID-Inception 从 134.56 降到 3.46（约 39 倍），同时也揭示了“用评测特征器训练”会刷高 FID 但样本更差的 metric hacking。

## Problem / Gap

- 具体问题：一步生成模型（one-step generation）通过分布匹配训练，生成器把噪声直接映射到数据。匹配可以在像素空间、潜空间或特征空间做；这篇论文问的是：**在哪个空间做匹配，以及为什么**。
- 现有方法缺什么：
  1. 早期在环境数据空间做匹配的方法很难 scale，效果不如多步扩散/流匹配。
  2. 把 SSL 特征当正则项（REPA 等）或对齐目标的工作很多，但 SSL 为什么有帮助、哪个特征器最好，机制不清楚。
  3. 直接把 SSL 特征当生成基底（在特征空间生成）需要额外学一个 decoder，增加任务。
  4. 一步 Sinkhorn 生成在**没有语义特征器**时效果很差（论文报告 FID 134.56），但没人解释是优化问题、容量问题还是匹配估计问题。
- 为什么难：分布匹配的population目标（Wasserstein）在有限 mini-batch 下只能用 Sinkhorn 近似；近似质量取决于特征分布的**内在维度 d**。高维、重建导向的特征（比如原始 VAE latent）让传输计划估计方差大，训练信号噪声大；语义特征降低 d，但可能和评测特征器不对齐。两个目标（匹配稳定 vs 评测对齐）不一定一致。

## Method

整体流程：真实图像 x 过冻结的 VAE encoder 得到潜变量 u_r=Enc(x)；生成器 g_θ 把噪声 u_0 一步映射到 u_1=g_θ(u_0)；两者都过同一个冻结的 SSL 特征器 φ，得到 h=φ(u_1) 和 h_r=φ(u_r)；训练损失是特征空间里的 Sinkhorn divergence S_ε(q̂_φ,θ, r̂_φ)。生成在潜空间 M 做，匹配在语义空间 F 做，decoder 只在推理时把 u_1 解码回像素。

训练是 class-conditional 的，用 Sinkhorn CFG：min_θ (1+w)S_ε(q̂(·|c,w), r̂^c) − w S_ε(q̂(·|c,w), r̂^u)，其中 r̂^c 是类条件真实特征分布，r̂^u 是类边缘真实特征分布，w 是引导权重。梯度可以用 Sinkhorn 耦合的最优值算，不需要对 solver 反传；每个生成特征 h_i 的更新方向是 (1+w)T̂^{q,c}(h_i) − wT̂^{q,u}(h_i) − T̂^{q,q}(h_i)，即条件 cross barycenter 加上引导项，再减去 self-transport 修正。

论文还定义了两个诊断：几何错配 Δ_geom（训练特征器 φ 和评测特征器 φ* 的线性可预测性，用 R² 衡量）和匹配估计误差 Δ_est（用两个独立 mini-batch 的 Sinkhorn barycenter 差异 D̃_N 衡量）。理论上，barycenter 估计误差按 N^{-(s+2)/(2(d+s+2))} log N 衰减，d 是特征分布的内在维度；所以低有效秩、语义组织的特征，匹配估计更稳。

### 架构总览（模块清单）

| 模块 | 输入 | 输出 | 一句话作用 |
|---|---|---|---|
| VAE 生成空间（Enc/Dec） | 图像 / 潜变量 | 潜变量 u / 重建图像 | 把生成问题压到低维、紧凑的潜空间 |
| 生成器 g_θ（DiT-B/2） | 噪声 u_0、类标签、引导权重 | 生成潜变量 u_1 | 一步把噪声映射到数据潜变量 |
| 冻结 SSL 特征器 φ | 潜变量 u | 语义特征 h | 定义匹配几何，降低内在维度 |
| Sinkhorn divergence | 生成/真实特征 mini-batch | 传输损失、耦合 π | 可微、去偏的分布匹配目标 |
| Sinkhorn CFG 训练目标 | 类条件/类边缘真实特征 | 带引导的训练梯度 | 在训练中实现 classifier-free guidance |
| 匹配估计诊断（D̃_N、有效秩） | 特征、两个独立 target 采样 | 稳定性分数、内在维度代理 | 不训练生成器就能筛选特征器 |
| 评测协议（FID/FD-DINOv3/FD-VAE/FD-CLIP） | 生成样本、真实样本 | Fréchet 距离 | 从多个几何视角衡量生成质量 |

### 模块 1：VAE 生成空间（Enc/Dec）

- **解决什么问题**：在像素空间做一步生成太难，先把数据压到紧凑的潜空间，降低生成问题的维度。
- **输入 / 输出**：输入是 ImageNet 256×256 图像；输出是 4×32×32 的 SD-VAE 潜变量（缩放因子 0.18215），以及从潜变量解码回像素的 decoder。
- **关键运算**：用冻结的 Stable Diffusion VAE（stabilityai/sd-vae-ft-mse）；真实图像编码成 u_r=Enc(x)，生成器输出 u_1 后用 Dec 解码成 x̂。生成器是 DriftDiT-B/2，一个 patch size 2 的 DiT-Base transformer，在 32×32 latent 上操作。
- **设计动机**：潜空间比像素空间低维、更紧凑，一步生成更容易；冻结 VAE 是为了把“生成空间”和“匹配空间”解耦：生成空间负责重建，匹配空间负责语义。这样可以在不改 VAE 的情况下换特征器做实验。
- **消融证据**：论文没有单独消融 VAE（所有实验都用同一个 SD-VAE）；但 Table 1 的 “No featurizer (M=F)” 就是在 VAE latent 空间直接匹配，FID 134.56，说明光有紧凑潜空间还不够，匹配几何才是关键。

### 模块 2：冻结 SSL 特征器 φ

- **解决什么问题**：定义一个比 VAE latent 更适合分布匹配的几何：丢掉重建细节，保留语义结构，降低内在维度。
- **输入 / 输出**：输入是潜变量 u（4×32×32）；输出是特征向量 h（ViT backbone：32 层、hidden 1280、16 头、patch 2，取 attention-key facet）。
- **关键运算**：三种特征器家族：
  1. MAE（mask 50%/60%/75%）：在 SD-VAE latent 上做 token 级 MSE 重建预训练。
  2. DINOv3 蒸馏：ViT student 在 latent 上匹配冻结 DINOv3 ViT-7B teacher 的 CLS 和 patch token，余弦相似度损失。
  3. Inception 蒸馏：ViT student 匹配冻结 InceptionV3（FID 用的同一个模型）的特征。
- **设计动机**：MAE 学的是重建，但 mask 比例高时被迫学语义；DINOv3 是强语义编码器；Inception 是 FID 的评测特征器，用来测试“训练特征器 = 评测特征器”会发生什么。三者代表不同的“语义 vs 重建”取舍。
- **消融证据**：Table 1 是最直接的证据。No featurizer FID 134.56；MAE 50% 3.46、MAE 60% 3.84、MAE 75% 6.66；DINOv3 蒸馏 3.60；Inception 蒸馏 4.88。所有 SSL 特征器都把 FID 降到 3.46–6.66（20–39 倍），说明特征器是主要杠杆。MAE 的 mask 比例一个超参就能让 FID 从 3.46 变到 6.66（1.9 倍差距）。

### 模块 3：Sinkhorn divergence

- **解决什么问题**：在特征空间里可微、可并行地近似 Wasserstein 距离，作为训练损失。
- **输入 / 输出**：输入是生成特征 mini-batch {h_i} 和真实特征 mini-batch {h'_j}；输出是标量损失、最优耦合 π、以及每个生成点的 barycenter 目标。
- **关键运算**：先解 entropic OT：OT_ε(α,β)=min_{π∈Π(α,β)} Σ_{ij} π_{ij}C_{ij} + εΣ_{ij}π_{ij}logπ_{ij}，其中 C_{ij}=||h_i−h'_j||²；再用 Sinkhorn divergence 去偏：S_ε(α,β)=OT_ε(α,β) − ½OT_ε(α,α) − ½OT_ε(β,β)。这样 S_ε(α,α)=0，避免 entropic bias 导致的收缩。
- **设计动机**：直接用 OT_ε 当损失会有偏（自己和自己的距离不为 0），训练会把分布压扁；Sinkhorn divergence 去偏后既是弱收敛的度量，又插值于 OT 和 MMD 之间，适合当训练目标。用 entropic 正则是因为可以用 Sinkhorn 迭代在 GPU 上并行求解。
- **消融证据**：论文没有单独去掉去偏项做消融；但整个方法的核心就是 Sinkhorn divergence，Table 1 的所有行都用它。理论部分给出 barycenter 估计误差随内在维度 d 的衰减率，这是“为什么低维特征更好”的统计桥梁。

### 模块 4：Sinkhorn CFG 训练目标

- **解决什么问题**：在 class-conditional 生成里实现 classifier-free guidance，同时不破坏 Sinkhorn 的传输结构。
- **输入 / 输出**：输入是类条件真实特征 r̂^c、类边缘真实特征 r̂^u、生成特征 q̂(·|c,w)；输出是带引导的训练梯度。
- **关键运算**：目标 min_θ (1+w)S_ε(q̂(·|c,w), r̂^c) − wS_ε(q̂(·|c,w), r̂^u)。梯度对生成特征 h_i 是 −(2/N)T̂_ε^cfg(h_i)，其中 T̂_ε^cfg = (1+w)T̂^{q,c} − wT̂^{q,u} − T̂^{q,q}。每个训练步需要三次 Sinkhorn：条件 cross、类边缘 cross、self-transport；两个 divergence 共享生成分布，所以 self-transport 只算一次。
- **设计动机**：标准 diffusion CFG 是在推理时混合条件/无条件预测；这里是在训练时把生成分布固定，插值两个 Sinkhorn 目标。w=0 退化成普通条件 Sinkhorn；w>0 增加对类边缘数据的排斥，推动样本更像类条件。用 barycenter 而不是对 solver 反传，是因为 envelope theorem 允许在最优耦合处取梯度，省掉展开 Sinkhorn 迭代的计算。
- **消融证据**：论文没有给 w 的完整 sweep；只说 w 按模型离线选择，太大时会 overshoot。Table 1 的所有模型都在选定的 w 下报告。没有“w=0 vs w>0”的消融表。

### 模块 5：匹配估计诊断（D̃_N 与有效秩）

- **解决什么问题**：不训练生成器，就能预测哪个特征器会带来好的生成效果；解释为什么 MAE 比 Inception 好。
- **输入 / 输出**：输入是特征、两个独立的 size-N target 采样 A、B；输出是归一化 barycentric disagreement D̃_N，以及特征协方差的有效秩。
- **关键运算**：D̃_N = (1/(C_φN)) Σ_i ||T̂_{ε,A}^{q,r}(h_i) − T̂_{ε,B}^{q,r}(h_i)||²，其中 T̂_{ε,A}^{q,r}(h_i)=Σ_{j∈A}π_{ij}^ε h_j 是 Sinkhorn cross-transport barycenter，C_φ 是 target 特征的 empirical variance，用来做尺度归一化。有效秩 = exp(−Σ_i λ̄_i log λ̄_i)，λ̄_i 是协方差特征值的归一化，等价于线性核下的 Vendi score。
- **设计动机**：如果两个独立 mini-batch 得到的传输目标差很多，说明训练梯度噪声大、匹配估计不可靠；D̃_N 小就是稳定。有效秩是内在维度 d 的代理；理论说 d 越小，barycenter 估计越快。两个诊断都不需要训练生成器，可以在选特征器时省掉完整训练。
- **消融证据**：Table 1 给出很清楚的相关性：MAE 50% 有效秩 52.1、D̃_128=0.164、FID 3.46；DINOv3 68.0、0.191、3.60；Inception 87.0、0.240、4.88；No featurizer 79.0、0.194、134.56。MAE 的低秩 + 低 D̃ 对应最好的 FID。但论文也指出，低秩本身不够：用 PCA 把 VAE latent 压到有效秩降 40 倍，D̃ 并没有变好，语义对齐也是零（附录 B.3）。所以“紧凑”必须通过语义组织来实现。

### 模块 6：评测协议（多特征器 Fréchet 距离）

- **解决什么问题**：从多个几何视角衡量生成质量，避免只用一个 FID 被“ metric hacking ”。
- **输入 / 输出**：输入是 50k 生成样本和真实样本；输出是 FID-Inception、FD-DINOv3、FD-VAE、FD-CLIP 四个 Fréchet 距离。
- **关键运算**：FD_φ* = ||μ_r−μ_f||² + tr(Σ_r+Σ_f−2(Σ_r^{1/2}Σ_fΣ_r^{1/2})^{1/2})，即两个高斯近似之间的 W2²。FID-Inception 用 InceptionV3 pool3（2048 维）；FD-DINOv3 用 DINO 家族 ViT 的 CLS（4096 维）；FD-VAE 用 SD-VAE latent（4096 维）；FD-CLIP 用 CLIP ViT-L/14 image embedding（768 维），这个特征器既没参与训练也没参与蒸馏，是独立评测。
- **设计动机**：FID 只反映 Inception 特征空间的差异；如果训练特征器就是 Inception，FID 会被“对齐”刷高。用多个评测特征器（尤其 FD-CLIP）可以检测这种 metric hacking。FD-VAE 测的是生成空间本身的分布匹配；FD-DINOv3 测语义；FD-CLIP 是独立第三方。
- **消融证据**：Table 1 里 Inception 蒸馏 FID 4.88（比 MAE 75% 的 6.66 好），但 FD-CLIP 78.19（比 MAE 75% 的 25.87 差很多），FD-DINOv3 68.84（比 MAE 的 40.87 差）。这说明 FID 的提升没有转移到独立特征器，是 metric hacking 的直接证据。

### 模块 7：特征器选择与 metric hacking 分析

- **解决什么问题**：回答“哪个特征器最好”以及“为什么和评测特征器对齐不一定好”。
- **输入 / 输出**：输入是六个特征器的几何对齐 R²、有效秩、D̃_N、四个 Fréchet 分数；输出是特征器排序和选择准则。
- **关键运算**：用 2048 个 ImageNet-256 latent 拟合线性映射 φ(x)→φ*(x)，算 held-out R² 作为几何对齐；把 R²、有效秩、D̃_N 和生成质量做对比。结论是：对齐最好的特征器（Inception 对 FID，R²=0.46）并不是生成最好的；MAE 的 R² 只有 0.12，但 FID 最好。匹配稳定性（D̃_N）比几何对齐更能预测生成质量。
- **设计动机**：如果只看“训练特征器和评测特征器是否对齐”，会选 Inception，结果样本更差；论文要证明训练和评测是两个不同的几何目标，选择特征器应该看匹配估计稳定性，而不是只看对齐。
- **消融证据**：Table 1 和图 3。Inception 蒸馏的 R²_inc=0.46（最高），但 FID 4.88 不如 MAE 50% 的 3.46；DINOv3 的 R²_dino=0.20，FD-CLIP 17.07 最好；No featurizer 的 R²_vae=0.74（最高），但 FID 134.56 最差。这三个例子说明“对齐高”不等于“生成好”。

## Key Results

**ImageNet 256 class-conditional（Table 1）**

| 特征器 φ | FID-Inception ↓ | FD-DINOv3 ↓ | FD-VAE ↓ | FD-CLIP ↓ | 有效秩 | D̃_128 ↓ |
|---|---|---|---|---|---|---|
| No featurizer (M=F) | 134.56 | 90.45 | 179.80 | 195.85 | 79.0 | 0.194 |
| Inception 蒸馏 | 4.88 | 68.84 | 510.26 | 78.19 | 87.0 | 0.240 |
| DINOv3 蒸馏 | 3.60 | 43.87 | 129.31 | **17.07** | 68.0 | 0.191 |
| MAE (mask 75%) | 6.66 | 40.87 | 161.38 | 25.87 | 57.3 | 0.170 |
| MAE (mask 60%) | 3.84 | 59.05 | 149.60 | 40.84 | 50.0 | 0.168 |
| **MAE (mask 50%)** | **3.46** | 57.48 | **127.34** | 31.02 | 52.1 | **0.164** |

- 没有特征器时 FID 134.56；最好的 MAE 50% 是 3.46，约 39 倍提升（134.56/3.46≈38.9）。
- MAE 家族内部，mask 比例从 75% 降到 50%，FID 从 6.66 降到 3.46，一个超参就有 1.9 倍差距。
- FD-CLIP（独立评测）最好的是 DINOv3 蒸馏 17.07，MAE 75% 25.87，MAE 50% 31.02；Inception 蒸馏最差 78.19。
- 有效秩和 D̃_N 与 FID 的排序大体一致：MAE 最低秩/最低 D̃，FID 最好；Inception 最高秩/最高 D̃，FID 不如 MAE。
- No featurizer 的 FD-VAE 179.80，MAE 50% 127.34，说明在生成空间本身的分布匹配也变好了，不只是评测特征器的事。

**训练设置**

- 生成器 DriftDiT-B/2，SD-VAE latent 4×32×32，AdamW lr=4×10⁻⁴，cosine schedule，400k steps，8 GPUs；每类 (N_pos,N_neg,N_unc)=(128,64,32)。论文没有报告总 GPU 小时/能耗。

**单细胞 RNA-seq（附录 C）**

- 论文说在同一 generation space 内，D̃_128 能一致地预测跨评测空间的平均 Fréchet 排名，支持“匹配稳定性是特征器选择的重要准则”。具体数字在附录，正文未展开。

## Assumptions

1. 数据是 ImageNet 256 的 class-conditional 图像；类别标签在训练和推理时可用。方法没有做无标签/开放类别生成。
2. VAE 的潜空间是紧凑的、可解码的；生成在潜空间做，解码质量由冻结 VAE 决定，论文不优化 VAE。
3. SSL 特征器 φ 在**生成空间**（VAE latent）上定义，而不是在像素空间；论文通过从零训练或蒸馏得到 φ。这个特征器是冻结的，不参与生成器训练。
4. 特征分布的支撑满足正则性假设（Hölder 光滑、Brenier 定理适用），barycenter 估计误差按理论率衰减；实际特征是否满足这些假设，论文没有验证。
5. mini-batch 足够大（N=128 positive），Sinkhorn 的有限样本近似能代表 population 传输；如果 N 太小，D̃_N 会大，训练不稳。
6. 语义特征空间比重建空间更适合匹配：丢掉 nuisance 细节、降低内在维度，能让传输估计更稳；这个假设在 ImageNet 上成立，但是否适用于所有模态/分辨率，论文只在单细胞附录做了初步验证。
7. 评测 Fréchet 距离是生成质量的可信代理；论文自己用多个评测器来缓解单一 FID 的偏差，但仍假设这些特征器能反映感知质量。
8. 训练特征器和评测特征器可以不同；最优训练特征器不必是评测特征器。这个假设是论文的核心论点之一，但它的反面（metric hacking）也说明评测本身有问题。

## Limitations / Failure Modes

1. **论文没解决的问题**：作者在结论里明确承认：
   - **规模有限**：只训练了一个 DiT-B/2、一个 autoencoder、在 class-conditional ImageNet-256 上；没有探索更大的生成器、更长的训练 schedule。Drifting 等工作表明更大模型/更长训练能显著提升一步生成，这个 regime 没覆盖。
   - **特征空间是单独学的**：SemOT 依赖一个为表示学习（而不是为生成）训练的特征空间；作者说最终目标是让特征空间和生成器联合学习，但没做。
   - **特征空间可能塌缩**：如果只按匹配损失训练特征空间，可能塌缩；需要自监督目标保持信息量。这个 trade-off 没有解决。
2. **论文回避/没讨论的问题**：
   - **计算成本被藏起来**：400k steps、8 GPUs、每步三次 Sinkhorn；论文没有报告总 GPU 小时、能耗、相比多步扩散的推理/训练成本。它说“closes much of the gap to multi-step diffusion”，但没有在同等计算下比较。
   - **特征器预训练成本**：MAE/DINOv3/Inception 蒸馏都需要额外训练一个 ViT；这部分成本没有计入“一步生成”的总成本。
   - **单一数据集/分辨率**：只有 ImageNet-256；没有 COCO、LAION、视频、3D、文本条件生成。单细胞 RNA-seq 只在附录。
   - **主表只报 Fréchet**：虽然附录有 KID、precision/recall、density/coverage，但主表只用 Fréchet，而 Fréchet 本身是高斯近似，可能掩盖多样性/模式崩塌。
   - **metric hacking 没有通用修复**：论文展示了 Inception 训练会刷高 FID 但样本差，但没有给出“如何选训练特征器”的通用算法，只说“用匹配稳定性 D̃_N”。D̃_N 需要 target 采样和 Sinkhorn 计算，仍是一个诊断而不是训练目标。
   - **w 的选择**：CFG 权重按模型离线选，没有给选择准则或敏感性曲线；w 太大会 overshoot，但“太大”是多少没有量化。
   - **Sinkhorn 的 ε**：论文没有给 ε 的敏感性；ε 影响传输计划的平滑度和训练信号。
   - **类别不平衡/细粒度**：ImageNet 类别相对均衡；如果类别极度不平衡，Sinkhorn 的类条件匹配会怎样，没有讨论。
3. **什么场景会失效**：
   - **特征空间塌缩**：如果 SSL 特征只保留少量维度且语义无组织，匹配会退化成“把所有样本映射到少数点”，生成多样性崩。
   - **低秩但非语义**：附录 B.3 的 PCA 实验证明，单纯降秩（有效秩降 40 倍）不会改善 D̃，语义对齐也是零；所以“低维”必须伴随语义组织。
   - **训练特征器 = 评测特征器**：Inception 蒸馏就是反例，FID 好看但样本差；如果只看单一指标，会被 metric hacking 骗。
   - **小 batch**：Sinkhorn 的有限样本估计误差随 N 增大而减小；N 太小时 D̃_N 大，训练信号噪声大。
   - **高分辨率/细粒度**：ImageNet-256 的语义特征可能不保留细粒度纹理；更高分辨率或细粒度类别（鸟、花）需要更细的特征，低维语义空间可能不够。
   - **跨模态/非图像**：单细胞 RNA-seq 附录只是初步；文本、3D、音频的“语义特征空间”需要重新设计。
   - **VAE 重建瓶颈**：生成空间是冻结 VAE 的潜空间；如果 VAE 丢失了重要细节，生成再好也解码不出来。
   - **OOD 类别**：class-conditional 生成假设类别在训练集内；开放类别/组合生成没有验证。
4. **什么条件下会失败（可检验）**：
   - 没有特征器时 FID 134.56；有特征器降到 3.46–6.66。如果特征器的有效秩高于某个阈值（比如 >80）且 D̃_N>0.2，FID 会明显变差；这是可检验的经验门槛，但论文没有给硬阈值。
   - MAE mask 比例从 50% 到 75%，FID 从 3.46 到 6.66；如果 mask 比例继续升高（比如 90%），特征可能只剩全局语义，FID 会怎样，论文没有扫。
   - Inception 蒸馏的 FD-CLIP 78.19，是独立评测里最差；如果用 FD-CLIP 当唯一指标，Inception 会被判失败。这说明“用哪个评测器”会改变结论。
   - w 太大时 CFG overshoot；论文没有给 w 的上界，只说按模型选。
   - N=128 positive；如果 N 降到 32/64，D̃_N 会上升，训练可能不稳，但论文没有给 N 的敏感性。
   - 400k steps、8 GPUs；如果训练预算减半，FID 会退化多少，论文没有给 compute-FID 曲线。

## Reusable Ingredients

- **“生成空间”和“匹配空间”分离的思想**：生成可以在一个空间（潜空间/低维表示），匹配可以在另一个语义空间。这个解耦可以迁移到任何“分布匹配”问题：选择匹配空间时，不一定要和生成/输出空间相同。
- **Sinkhorn divergence 作为可微匹配损失**：去偏的 Sinkhorn divergence 可以用于任何需要“比较两个点集/分布”的任务，包括特征匹配、对应学习、域适应。迁移条件是有两个等大小的 mini-batch、能算特征距离、能接受 Sinkhorn 的迭代成本。
- **匹配估计稳定性 D̃_N**：用两个独立 target 采样的 barycenter 差异来衡量训练信号稳定性。这个诊断可以用于选择特征层/特征器，不需要完整训练。
- **有效秩作为内在维度代理**：用特征协方差的有效秩（Vendi score）来预测传输估计质量；可以用于特征选择/层选择。
- **Sinkhorn CFG**：在训练目标里插值条件/边缘分布，实现 classifier-free guidance；可以迁移到其他基于分布匹配的条件生成。
- **多评测器协议**：用独立特征器（FD-CLIP）检测 metric hacking；这个协议可以用于任何生成/匹配任务的评测。
- **不能直接搬的**：
  - 需要训练生成器（400k steps、8 GPUs），FreeReg 是 training-free。
  - 任务是 ImageNet 类条件图像生成，不是 3D-2D 配准；特征空间是 VAE latent 上的 SSL 特征，和 FreeReg 的扩散特征/点云特征不同。
  - Sinkhorn 假设两个分布等大小、balanced；FreeReg 的图像-点云对应是部分重叠、非平衡的，需要 unbalanced OT 或其他变体。
  - 需要大量生成样本算 Fréchet；FreeReg 的评测是配准指标，不需要生成。

## Open Questions

1. 如果把 SemOT 的“匹配空间”换成点云/图像特征空间，Sinkhorn divergence 能不能直接用于 image-to-point-cloud 的对应？部分重叠需要 unbalanced OT，传输计划的稀疏性/鲁棒性会怎样？
2. D̃_N 能不能用来选 FreeReg 的扩散特征层？低有效秩 + 低 D̃ 的层，是否在配准上对应更好的 IR/FMR？这可以在不训练的情况下做层选择。
3. 论文说“低秩本身不够，必须语义组织”；怎么在不训练生成器的情况下判断一个低秩特征空间是否“语义组织”？有没有比 D̃_N 更便宜、更直接的指标？
4. Inception metric hacking 的通用修复是什么？如果评测必须用 FID，能不能在训练时加一个独立特征器的约束，避免过拟合单一评测器？
5. 特征空间和生成器联合学习时，如何避免塌缩？论文提到需要自监督目标，但没有给具体方案；这可能是下一步的核心问题。

## Claims

- 主张 1：在语义 SSL 特征空间做分布匹配，能大幅提升一步生成质量（FID 134.56→3.46，约 39 倍）。（证据强度：强；依据：Table 1，多个特征器家族一致）
- 主张 2：提升的主要机制是匹配估计更稳，而不是单纯的特征对齐；低内在维度让 Sinkhorn 的有限样本估计更可靠。（证据强度：中到强；依据：D̃_N/有效秩与 FID 的排序一致，PCA 实验证明低秩本身不够；但这是相关性 + 理论，缺少直接干预 d 的因果实验）
- 主张 3：训练特征器不必等于评测特征器；用 Inception 训练会刷高 FID 但样本更差（metric hacking）。（证据强度：强；依据：Inception 蒸馏 FID 4.88 但 FD-CLIP 78.19，MAE 75% FID 6.66 但 FD-CLIP 25.87）
- 主张 4：匹配稳定性 D̃_N 可以作为特征器选择的计算轻量准则，不需要完整训练。（证据强度：中；依据：Table 1 的排序和单细胞附录；但只在有限特征器家族上验证）
- 主张 5：Sinkhorn CFG 能在训练中实现 classifier-free guidance，且梯度不需要对 solver 反传。（证据强度：中；依据：方法推导和 Table 1 结果；没有 w 的消融曲线）
- 主张 6：一步生成可以接近多步扩散/流匹配的质量。（证据强度：弱到中；依据：FID 3.46 在 ImageNet-256 上很有竞争力，但论文没有在同等计算/同等评测下和多步扩散做完整对比，也没有大模型/长训练的结果）

## Connections

_Auto-generated from graph/edges.jsonl._

同批相关（人工补充）：
- REPA：把 SSL 特征当正则项对齐生成器中间表示；SemOT 把 SSL 特征当匹配几何，角色不同。
- Drifting：同样做一步生成 + SSL 特征，但用 one-round double-softmax 近似传输，SemOT 用真正的 Sinkhorn divergence。
- FD-loss：用特征空间 Fréchet 距离后训练生成器；SemOT 是从零训练 + Sinkhorn，比较的是完整分布而不是高斯近似。

## Relevance to This Project

FreeReg 是免训练 image-to-point-cloud 配准，冻结扩散特征 + 单目深度，评测 3DMatch/KITTI/ScanNet，指标 IR/IN/FMR/RR/RRE/RTE。

- **能直接借鉴什么**：
  1. **“在语义特征空间做匹配，而不是在原始空间”**：FreeReg 的匹配也是在特征空间做，但这篇给出了一个选择准则：低有效秩 + 低匹配估计方差（D̃_N）的特征空间更适合匹配。可以用这两个指标来选扩散层/特征层，不需要训练。
  2. **Sinkhorn / 最优传输做对应**：FreeReg 现在用最近邻/互近邻 + RANSAC；Sinkhorn 可以给出软对应和全局一致性约束，可能对重复结构/低重叠有帮助。迁移时要用 unbalanced OT（因为图像和点云不是等大小、部分重叠）。
  3. **匹配稳定性诊断**：用两个独立采样的 barycenter 差异来衡量某个特征层的匹配信号是否稳定；这可以作为一个免训练的特征层选择工具。
  4. **metric hacking 警告**：不要只用单一指标选特征/模块；FreeReg 的 IR/FMR/RR/RRE/RTE 多指标已经比单一 FID 好，但仍要注意“某个指标涨了但整体配准变差”。可以加一个独立诊断（比如重投影一致性）来交叉验证。
- **不能直接用的原因**：
  - 需要训练生成器；FreeReg 不允许训练。
  - 任务是图像生成，不是 3D-2D 配准；Sinkhorn 的 balanced 假设和 FreeReg 的部分重叠不匹配。
  - 特征空间是 VAE latent 上的 SSL 特征，不是 FreeReg 的扩散特征/点云特征；需要重新定义 φ。
  - 计算成本：每步三次 Sinkhorn，400k steps；FreeReg 的 3 倍预算下，推理时加 Sinkhorn 也要算成本。
- **如果要用，最小改造**：
  1. **免训练的 Sinkhorn 对应**：在 FreeReg 出特征后，用 unbalanced Sinkhorn 在图像特征和点云特征之间求软对应，再用软对应估位姿；不训练，只加一个推理模块。先在小规模上比较 IR/FMR。
  2. **特征层选择**：对 FreeReg 的扩散特征层算有效秩和 D̃_N（用两个独立的目标子采样），看哪个层的匹配信号最稳；这和 FreeReg 已有的层选择实验可以对照。
  3. **多指标交叉验证**：在 FreeReg 的评测里加一个独立于主指标的诊断（如重投影一致性/深度一致性），检测“某个指标涨了但配准整体变差”的 metric hacking。
