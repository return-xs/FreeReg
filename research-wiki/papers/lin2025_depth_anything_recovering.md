---
type: paper
node_id: paper:lin2025_depth_anything_recovering
title: "Depth Anything 3: Recovering the Visual Space from Any Views"
authors: ["Haotong Lin", "Sili Chen", "Jun Hao Liew", "Donny Y. Chen", "Zhenyu Li", "Guang Shi", "Jiashi Feng", "Bingyi Kang"]
year: 2025
venue: "arXiv preprint"
external_ids:
  arxiv: "2511.10647"
  doi: null
  s2: null
tags: ["单目深度", "多视图几何", "深度-射线表示"]
added: 2026-12-04T00:00:00Z
---

# Depth Anything 3: Recovering the Visual Space from Any Views

## One-line thesis

Depth Anything 3 用**一个普通的 DINOv2 Transformer**（不做架构改造）加一个**双 DPT 头**，从任意数量、有无相机位姿的图像里联合预测每像素深度和射线（depth-ray），再用教师-学生蒸馏把合成数据上学到的细几何迁移到真实噪声数据；它在自建视觉几何 benchmark 上位姿和几何都超过 VGGT，单目深度也总体超过 DA2，但主模型输出的是相对深度，且训练要 128×H100 十天。

## Problem / Gap

- 任务是“从任意视觉输入恢复 3D 视觉空间”：单图、多视图、视频都行，相机位姿可有可无。现有 3D 视觉被拆成单目深度、SfM、MVS、SLAM 等专用模型，每个任务一套架构。
- 论文指出的现有统一模型问题：
  1. 依赖复杂、定制的架构；
  2. 多任务联合从零训练，无法有效利用大规模预训练 backbone；
  3. 预测目标冗余/纠缠（point map、local/global point map、depth、pose 混在一起），位姿精度被拖累。
- 为什么难：要同时满足（a）任意视图数量，（b）有无位姿都能跑，（c）深度和位姿一致，（d）能继承预训练模型的 scaling。多数方法只能满足其中两三项。

## Method

整体流程：输入 `N_v` 张图像 `I={I_i}`，每张图可选地带相机参数 `(K_i,R_i,t_i)`。图像切成 patch token，每张图前加一个 camera token：有位姿时用 MLP 编码 `(f,q,t)`，没有位姿时用共享可学习 token。所有 token 过一个 DINOv2 ViT，前 `L_s` 层做图内自注意力，后 `L_g` 层交替做跨视图/图内注意力（`L_s:L_g=2:1`），通过重排 token 实现，不改架构。输出特征进 Dual-DPT 头：共享 reassembly 模块，然后分两条 fusion 分支，分别输出深度 `D̂` 和射线图 `M̂`（每像素 6 维：射线原点 3 + 方向 3）。可选 camera head `D_C` 从 camera token 直接回归 FOV `f`、四元数 `q`、平移 `t`。推理时可以用射线图 + 深度反投影出点云，也可以从射线图用 DLT+RQ 分解恢复 `K,R`。

训练用教师-学生：教师是一个只在合成数据上训练的单目相对深度模型（DA3-Teacher），给真实数据生成高质量伪深度；伪深度用 RANSAC 最小二乘对齐到原始稀疏/噪声深度，保持几何尺度。学生 DA3 的损失包括深度 L1、射线 L1、点图 L1、相机参数 L1、深度梯度 L1。

### 架构总览（模块清单）

| 模块 | 输入 | 输出 | 一句话作用 |
|---|---|---|---|
| 单 Transformer backbone | 图像 patch token + camera token | 跨视图视觉 token | 用 DINOv2 ViT + 输入自适应跨视图注意力统一任意视图 |
| Camera token 编码 | 可选 `(K,R,t)` 或占位 token | camera token | 让模型在有无位姿时都能跑 |
| Dual-DPT 头 | backbone 特征 | 深度图 `D̂`、射线图 `M̂` | 共享 reassembly、分支 fusion，联合预测深度和射线 |
| Camera head `D_C` | camera token | `f, q, t` | 轻量回归相机参数，避免推理时从射线图反解 |
| Depth-ray 表示 | `D̂, M̂` | 3D 点云 / `K,R` | 用 `P = t + D·d` 反投影，DLT+RQ 恢复相机 |
| 教师模型 | 合成数据 | 相对深度伪标签 | 给真实数据提供细几何监督 |
| 教师-学生训练 | 多源数据 | 600M/1.1B 模型 | 伪标签对齐 + 多任务损失 |
| GS-DPT 头（应用） | backbone 特征 | 3D Gaussian 参数 | 微调做前馈 3DGS/NVS |

### 模块 1：单 Transformer backbone 与输入自适应跨视图注意力

- **解决什么问题**：任意视图数量、任意模态组合，不能为每个视图数/任务改架构；同时要继承大规模预训练特征。
- **输入 / 输出**：`N_v` 张图像的 patch token；输出所有视图的视觉 token。
- **关键运算**：
  - 用 DINOv2 ViT（`L` 层）作为唯一 backbone，不做架构修改。
  - 前 `L_s` 层每张图内部做自注意力；后 `L_g` 层把 token 重排成“所有视图联合”的序列，交替做跨视图注意力和图内注意力。`L_s:L_g=2:1`。
  - 单图输入时，跨视图注意力自然退化为单目深度，不需要额外分支。
- **设计动机**：跨视图信息交换不需要新模块，只需要在选定的层重排 token；这样能直接吃 DINOv2 预训练权重，享受 scaling。`2:1` 是精度/效率的折中（Table 7 的 Full Alt. 变体更差）。
- **消融证据**：Table 7 比较 VGGT 式双 Transformer 堆叠：在参数量相近时，VGGT 式模型掉到 baseline 的 79.8%；Full Alt.（所有层都跨视图）在多数指标上下降。论文据此说“单普通 Transformer 足够”，但这是相对小模型 ViT-L 的消融，不是 Giant 上的。

### 模块 2：Camera token 编码（位姿条件注入）

- **解决什么问题**：实际场景有时有相机位姿、有时没有；模型要无缝支持两种。
- **输入 / 输出**：每张图的 `(K_i,R_i,t_i)` 或空；输出一个 camera token，和 patch token 拼接。
- **关键运算**：有位姿时 `c_i = E_c(f_i,q_i,t_i)`，`E_c` 是轻量 MLP；没位姿时用共享可学习 token `c_l`。camera token 参与所有注意力层。
- **设计动机**：把位姿作为 token 而不是额外输入通道，能让模型在统一序列里融合几何条件；没有位姿时用占位 token，保持接口一致。
- **消融证据**：Table 7 的 f/g 对比（有/无 pose conditioning，均用真值位姿融合）显示有位姿条件时指标更好；论文说 pose conditioning 在多数数据集有增益，7Scenes 因为视频设置已经饱和，增益较小。

### 模块 3：Dual-DPT 头（深度 + 射线联合预测）

- **解决什么问题**：深度和射线是两种输出，但又高度相关；分开两个头会重复计算，联合一个头又怕互相干扰。
- **输入 / 输出**：backbone 特征；输出深度 `D̂ ∈ R^{H×W}` 和射线图 `M̂ ∈ R^{H×W×6}`。
- **关键运算**：先过共享的 reassembly 模块（多尺度特征重组），然后两条独立的 fusion 分支（深度分支、射线分支），最后两个输出层。两条分支只在最后 fusion 阶段不同，前面共享。
- **设计动机**：共享 reassembly 让两种预测对齐到同一组特征，减少冗余中间表示；分支 fusion 保留任务特异性。Table 6 显示 `depth+ray` 比 `depth+pcd+cam` 和 `depth+cam` 都好，说明这个最小目标集足够。
- **消融证据**：Table 6 在 ViT-L 上比较预测目标组合：`depth+ray` 在 HiRoom Auc3 48.7、F1 60.3；`depth+pcd+cam` 只有 9.1/12.8；`depth+cam` 10.8/16.5。DTU CD：`depth+ray` 3.919，`depth+pcd+cam` 4.918，`depth+cam` 5.316。`depth+ray+cam` 在 DTU 更好（CD 3.066），但在 HiRoom/ETH3D/ScanNet++ 上比 `depth+ray` 差；论文仍采用 `depth+ray+cam`，因为 camera head 计算量只有 backbone 的约 0.1%。

### 模块 4：Depth-ray 表示与相机参数恢复

- **解决什么问题**：直接回归旋转矩阵有正交约束，难优化；point map 又不足以表达相机运动。
- **输入 / 输出**：每像素深度 `D(u,v)`、射线 `r=(t,d)`；输出 3D 点 `P = t + D(u,v)·d`，以及可选的 `K,R`。
- **关键运算**：
  - 射线方向 `d = R K^{-1} p`，不归一化，保留投影尺度；射线图 `M ∈ R^{H×W×6}` 前 3 通道是原点、后 3 通道是方向。
  - 相机中心 `t_c` 取所有像素射线原点的平均。
  - 用 homography `H = K R` 把 canonical ray `d_I = p` 映射到目标射线 `d_cam`；最小化 `Σ ||H p × M(h,w,3:)||`，用 DLT 求 `H`，再 RQ 分解得到 `K,R`。
- **设计动机**：射线图是稠密的、像素对齐的，避开了旋转矩阵正交约束；深度和射线组合可以反投影出点云，也能恢复相机。相比 point map，射线图显式编码了相机中心/方向，位姿精度更高。
- **消融证据**：Table 6 的 `depth+ray` 大幅优于 `depth+pcd+cam`（HiRoom Auc3 48.7 vs 9.1），这是 depth-ray 表示最直接的证据。

### 模块 5：Camera head `D_C`

- **解决什么问题**：推理时从射线图做 DLT+RQ 恢复相机参数计算量大，而且对噪声敏感；需要一个轻量替代。
- **输入 / 输出**：camera token；输出 FOV `f∈R^2`、四元数 `q∈R^4`、平移 `t∈R^3`。
- **关键运算**：一个 Transformer，只处理每视图一个 camera token，所以计算量可忽略（约 backbone 的 0.1%）。
- **设计动机**：把相机参数回归和密集深度/射线预测解耦；camera head 只做“方便输出”，不是精度必需。Table 6 显示加 cam 头没有进一步提升（甚至部分指标下降），但保留它是为了实用。
- **消融证据**：Table 6 的 `depth+ray+cam` vs `depth+ray`：DTU CD 从 3.919 降到 3.066，7Scenes Auc3 从 24.0 升到 25.7，但 HiRoom Auc3 从 48.7 降到 37.2、ETH3D 从 25.5 降到 22.3、ScanNet++ 从 35.5 降到 34.1。论文说“没有额外收益”，但表里并非所有指标都一致；采用它主要是因为开销小。

### 模块 6：教师模型（DA3-Teacher）

- **解决什么问题**：真实世界深度数据噪声大、缺失多（LiDAR、COLMAP、RGB-D），直接监督会限制细节；合成数据干净但域差距大。
- **输入 / 输出**：单张图像；输出相对深度（scale-shift invariant）。
- **关键运算**：
  - backbone 和 DA3 一样是 DINOv2 + DPT，没有特殊架构。
  - 只在合成数据上训练，数据规模比 DA2 扩大很多（Hypersim、TartanAir、IRS、vKITTI2、BlendedMVS、SPRING、MVSSynth、UnrealStereo4K、GTA-SfM、TauAgent、KenBurns、MatrixCity、EDEN、ReplicaGSO、UrbanSyn、PointOdyssey、Structured3D、Objaverse、Trellis、OmniObject 等）。
  - 预测**指数深度**而不是线性深度/视差：深度对下游更直接，指数深度增强近处区分度。
  - 损失：深度梯度、ROE 全局-局部对齐、距离加权表面法向损失、天空/物体 mask 损失。
- **设计动机**：合成数据能提供细几何，真实数据提供泛化；教师只学相对深度，推理时用真实深度的 scale/shift 对齐。指数深度是为了兼顾近处精度和下游 3D 任务。
- **消融证据**：Table 9 教师消融：数据从 V2 到 V3、加多分辨率训练，δ1 从 0.919 到 0.938，AbsRel 从 0.087 到 0.072；几何目标从 disparity/pointmap 换成 depth 最好（δ1 0.919 vs 0.912/0.918）；完整损失优于 MAE-loss 和无距离归一化。Table 4 教师 δ1：KITTI 97.2、NYU 97.9、SINTEL 81.4、ETH3D 99.8、DIODE 96.6，全面超过 DA2。

### 模块 7：教师-学生训练（伪标签对齐 + 多任务损失）

- **解决什么问题**：真实数据的深度不能直接当监督，但完全不用又缺泛化；需要把教师的相对深度对齐到真实尺度。
- **输入 / 输出**：教师相对深度 `D̃`、真实稀疏/噪声深度 `D`、mask `m_p`；输出对齐后的 `D_{T→M}` 和学生模型。
- **关键运算**：
  - 用 RANSAC 最小二乘估 scale/shift：`(ŝ,t̂) = argmin_{s>0,t} Σ m_p (s D̃_p + t − D_p)^2`，`D_{T→M}=ŝD̃+t̂`；内点阈值取残差中位数的平均绝对偏差。
  - 学生损失：`L = L_D + L_M + L_P + β L_C + α L_grad`，`α=β=1`；`L_D` 是置信度感知的深度 L1（带 `−λ_c log D_c,p`），`L_M` 是射线 L1，`L_P` 是点图 L1，`L_C` 是相机参数 L1，`L_grad` 是深度梯度 L1。
  - 所有真值先按“有效重投影点图的平均 L2 范数”做全局尺度归一化。
  - 训练 128×H100、200k 步、8k warm-up、峰值学习率 2e-4、base 504×504、视图数 2–18、batch 动态调整；120k 步后监督从真值深度切换到教师标签；pose conditioning 以 0.2 概率随机开启。
- **设计动机**：伪标签对齐保留真实几何的尺度/位姿，同时补上教师的高频细节；多任务损失让深度、射线、点图、相机互相约束。
- **消融证据**：Table 7 的 e（w/o Teacher）在 HiRoom 掉点最明显（Auc3 从 39.2 降到 11.2? 表里数字排版较乱，但正文说 HiRoom 退化显著），7Scenes/ScanNet++ 也下降；Fig. 8 显示有教师监督的深度细节更丰富。DTU 上去掉教师反而略好，说明教师不是所有数据集都赢。
- **训练成本**：Giant 128×H100 约 10 天；消融用 ViT-L、32×H100 约 4 天。

### 模块 8：GS-DPT 头（前馈 3DGS，应用）

- **解决什么问题**：验证 DA3 的几何能力能否直接服务下游 3D 任务（新视图合成）。
- **输入 / 输出**：backbone 特征；输出每像素 3D Gaussian 参数 `{σ_i,q_i,s_i,c_i}`（不透明度、旋转四元数、尺度、RGB）。
- **关键运算**：在 DA3 backbone 后加一个 DPT 头，微调时冻结 backbone，只训 GS-DPT；用光度损失（MSE+LPIPS）和 scale-shift-invariant 深度损失训练；3D Gaussian 由深度反投影到世界坐标，再 rasterize。
- **设计动机**：如果几何 backbone 足够好，简单的 DPT 头就能超过专用 NVS 模型；这验证“几何 foundation model + 简单头”的路线。
- **消融证据**：Table 5：DA3 在 DL3DV PSNR 21.33/SSIM 0.711/LPIPS 0.241，VGGT 20.96/0.697/0.253，MVSplat 18.13/0.559/0.393；Tanks and Temples 18.10/0.578/0.311；MegaDepth 17.89/0.561/0.351。DA3 在三套数据上都最好，说明几何 backbone 的增益能传到 NVS。

## Key Results

**位姿精度（Table 2，AUC@3 / AUC@30）**

| 方法 | 参数 | HiRoom | ETH3D | DTU | 7Scenes | ScanNet++ |
|---|---:|---:|---:|---:|---:|---:|
| VGGT | 1.19B | 49.1 / 88.0 | 26.3 / 80.8 | 79.2 / 99.8 | 23.9 / 85.0 | 62.6 / 95.1 |
| Pi3 | 0.96B | 67.0 / 94.8 | 35.2 / 87.3 | 62.5 / 94.9 | 25.5 / 86.3 | 50.7 / 92.1 |
| DA3-Large | 0.36B | 58.7 / 94.2 | 32.2 / 86.9 | 70.2 / 96.7 | 29.2 / 86.6 | 60.2 / 94.7 |
| DA3-Giant | 1.10B | **80.3 / 95.9** | **48.4 / 91.2** | **94.1 / 99.4** | **28.5 / 86.8** | **85.0 / 98.1** |

- DA3-Giant 在几乎所有指标最好，唯一例外是 DTU 的 Auc30（VGGT 99.8 vs 94.1? 表里 DA3 99.4，VGGT 99.8，所以确实输一点）。
- Auc3 上至少比所有对手高 8% 相对；ScanNet++ 比第二名高 33% 相对。
- DA3-Large 0.30–0.36B 在 10 个设置里 5 个超过 VGGT（1.19B），说明小模型也有竞争力。

**几何重建（Table 3，F1↑；DTU 是 CD↓ mm）**

| 方法 | HiRoom w/o p. | ETH3D w/o p. | DTU w/o p. | 7Scenes w/o p. | ScanNet++ w/o p. |
|---|---:|---:|---:|---:|---:|
| VGGT | 56.7 | 57.2 | 2.05 | 47.9 | 66.4 |
| Pi3 | 75.8 | 72.7 | 3.28 | 44.2 | 63.1 |
| DA3-Giant | **85.1** | **79.0** | **1.85** | **53.5** | **77.0** |

- 平均相对 VGGT 提升 25.1%，相对 Pi3 提升 21.5%；有位姿时也大多更好（HiRoom 95.6、ETH3D 87.1、DTU 1.85、7Scenes 56.5、ScanNet++ 79.3）。
- 7Scenes 有位姿增益较小（53.5→56.5），论文说视频设置已经饱和。

**单目深度（Table 4，δ1↑）**

| 方法 | KITTI | NYU | SINTEL | ETH3D | DIODE | Rank |
|---|---:|---:|---:|---:|---:|---:|
| DA2 | 94.6 | **97.9** | **77.2** | 86.5 | 95.2 | 2.60 |
| VGGT | 91.7 | 97.9 | 67.9 | 97.5 | 95.3 | 3.75 |
| DA3 | **95.3** | 97.4 | 75.5 | **98.6** | **95.4** | **2.20** |
| DA3-Teacher | 97.2 | 97.9 | 81.4 | 99.8 | 96.6 | 1.00 |

- DA3 总体排名 2.20，好于 DA2 的 2.60；但 NYU（97.4 vs 97.9）和 SINTEL（75.5 vs 77.2）其实低于 DA2。论文说“outperforms DA2”是总体/多数数据集，不是每个数据集。
- 教师模型全面更强，但教师只在合成数据上训练，是蒸馏用的，不是最终通用模型。

**效率（Table 8，A100，32 张图，504×336）**

| 模型 | 最大图像数 | 参数 | 速度 |
|---|---:|---:|---:|
| VGGT | 400–500 | 0.91B | 34.1 FPS |
| DA3-Giant | 900–1000 | 1.130B | 37.6 FPS |
| DA3-Large | 1500–1600 | 0.300B | 78.37 FPS |
| DA3-Base | 2100–2200 | 0.086B | 126.5 FPS |
| DA3-Small | 4000–4100 | 0.022B | 160.5 FPS |

- 最大图像数是在 80GB A100 上测的；如果存中间 token 到 CPU 内存，还能更多。速度是 32 张图的平均每图速度，不是单图延迟。
- Giant 1.13B、37.6 FPS；Large 0.30B、78 FPS；Small 0.022B、160 FPS。

**消融（Table 6/7）**

- 预测目标：`depth+ray` 远好于 `depth+pcd+cam` 和 `depth+cam`；HiRoom Auc3 48.7 vs 9.1/10.8；DTU CD 3.919 vs 4.918/5.316。
- 架构：VGGT 式双 Transformer 在参数量相近时只有 baseline 的 79.8%；Full Alt. 在多数指标下降；Dual-DPT 去掉会掉点；教师监督去掉在 HiRoom/7Scenes/ScanNet++ 掉点，但 DTU 略好；pose conditioning 有位姿时更好。
- Table 6 的 `depth+ray+cam` 并非全面最好：HiRoom Auc3 37.2 < 48.7，ETH3D 22.3 < 25.5，ScanNet++ 34.1 < 35.5；论文仍采用它，理由是 camera head 只占约 0.1% 计算量，且 DTU/7Scenes 更好。

## Assumptions

- **场景静态**：训练/评测都是静态场景；动态物体会破坏多视图一致性和深度-射线一致性。论文把动态场景列为未来工作。
- **透视相机、无强畸变**：depth-ray 表示假设针孔投影 `d=RK^{-1}p`；鱼眼/强畸变不适用。
- **相对深度可对齐**：主模型输出 scale-shift invariant 深度；下游要用米制深度，必须用稀疏深度/点云做 scale-shift 对齐，或使用单独的 DA3-Metric 变体。
- **相机位姿可从射线图恢复**：DLT 解 homography 需要足够的非退化射线；纯旋转、平面场景、极低纹理可能让 `H` 不稳定。
- **多视图有重叠**：跨视图注意力需要视图间有对应区域；完全无重叠的视图之间，跨视图注意力没有信息可交换。
- **训练/测试同分布**：benchmark 的五个数据集与训练数据有重叠（ScanNet++ 训练/测试按场景分离）；跨数据集泛化没有系统验证。
- **教师合成数据覆盖真实分布**：教师只在合成数据上训练，伪标签在真实域可能漏掉某些材质/光照；RANSAC 对齐只能修尺度/平移，不能修系统性偏差。
- **分辨率 504 基准**：训练 base 504×504；高分辨率/极端长宽比没有充分验证。
- **GPU 内存足够**：Giant 在 80GB A100 上最多 900–1000 张图；更多视图需要 CPU offload。

## Limitations / Failure Modes

1. **论文没解决的问题**：
   - 没有独立的 Limitations 章节；结论只列了未来方向：动态场景、语言/交互线索、更大规模预训练。
   - 主模型是**相对深度**，不是米制深度；要做 2D-3D 配准/反投影，必须额外对齐 scale/shift，或用 DA3-Metric（另一个模型）。论文没有讨论“相对深度直接用于配准”的误差。
   - 7Scenes 位姿 Auc3 只有 28.5，远低于 HiRoom 80.3；低分辨率、运动模糊的室内视频仍然是弱项，论文没有专门分析。
   - 单目深度在 NYU（97.4 vs DA2 97.9）和 SINTEL（75.5 vs 77.2）低于 DA2；论文的“超过 DA2”是总体排名，不是全面超越。
   - 训练成本极高：Giant 128×H100 约 10 天；没有蒸馏到小模型的完整方案（Small 0.022B 有，但精度差距大）。

2. **论文回避/没讨论的问题**：
   - **相对深度的尺度问题**：主模型输出相对深度，评估几何时用真值位姿/尺度对齐；实际部署没有真值尺度时，深度-射线点云的绝对尺度不可用。论文把 metric 模型单独拿出来，但没有把它作为主模型。
   - **位姿恢复的退化**：从射线图 DLT+RQ 恢复 `K,R` 在纯旋转、平面、低纹理场景可能退化；论文没有给退化分析，也没有和 camera head 的位姿做误差对比。
   - **动态物体**：训练数据以静态为主，动态物体会被当成静态重建；论文只说未来工作。
   - **评测的“真值位姿融合”**：几何重建有位姿/无位姿两种设置；有位姿时用真值位姿融合，等于给了一个强先验，不能完全代表无位姿部署。
   - **NVS 的轨迹偏置**：Table 5 说所有模型在 DL3DV 上明显更好，作者自己指出 3DGS NVS 对轨迹/位姿分布敏感，而不是场景内容；这意味着 NVS 结果不能简单外推到任意轨迹。
   - **训练数据重叠**：ScanNet++ 用于训练，也在 benchmark 里；虽然按场景分离，但同数据集分布仍然偏乐观。2D-2D 的 ScanNet-1500 也有类似问题（UniCorrn 论文里用灰色标出）。
   - **最大视图数**：900–1000 张是 80GB A100 的上限；更多视图需要 CPU offload，论文没有给 offload 后的速度/精度。

3. **什么场景会失效**：
   - **动态场景**：行人、车辆、非刚性物体会产生多视图不一致；模型没有动态建模。
   - **透明/反射/弱纹理**：深度和射线都会出错；天空区域虽然可以用 mask 处理，但反射面会给出错误深度。
   - **纯旋转/低视差**：从射线图恢复位姿的 homography 退化；深度也无法从视差获得。
   - **无重叠多视图**：跨视图注意力没有对应信息；模型会退化成单目深度拼接，尺度不一致。
   - **强畸变/鱼眼**：针孔假设失效，射线方向 `RK^{-1}p` 不成立。
   - **高分辨率/大图像**：base 504；高分辨率需要切块/降采样，细节和视场可能损失。
   - **内存受限**：Giant 1.13B；视图数多时显存爆；Small 精度下降。
   - **米制深度需求**：主模型相对深度，没有尺度对齐就不能直接反投影到米制点云。

4. **什么条件下会失败（可定量）**：
   - 7Scenes 位姿 Auc3 28.5，而 HiRoom 80.3；低分辨率/运动模糊场景的位姿精度只有室内的约 1/3。
   - 单目 SINTEL δ1 75.5，低于 DA2 77.2；在动态/复杂场景，DA3 不一定比专用单目模型好。
   - 最大视图数 900–1000（Giant，80GB A100）；超过这个数需要 offload，否则 OOM。
   - Giant 1.13B、37.6 FPS（32 图平均）；如果单图延迟要求 <30 ms，Small 0.022B/160 FPS 更合适，但精度未知。
   - 训练 128×H100 10 天；没有这个算力就无法复现。
   - 相对深度需要 scale/shift 对齐；如果点云与图像尺度差异大、或深度缺失严重，对齐会失败。
   - NVS 在 Tanks and Temples PSNR 18.10 vs DL3DV 21.33；跨域轨迹/场景掉 3.2 dB，说明对分布敏感。

## Reusable Ingredients

- **DA3 作为冻结深度后端**：FreeReg 可以直接用 DA3 的单图模式替代 ZoeDepth/MiDaS，输出深度图；不需要训练。优先用 DA3-Large（0.30B、78 FPS）或 Small（0.022B、160 FPS）做速度/精度权衡。
- **射线图/相机头**：DA3 可以输出每像素射线和相机参数；FreeReg 的 PnP 需要内参 `K`，可以用 DA3 camera head 或从射线图 DLT 恢复 `K`。但要注意射线/位姿是相对的，尺度要与点云对齐。
- **尺度/平移对齐流程**：教师-学生的 RANSAC scale-shift 对齐（`sD̃+t`）可以直接用于 FreeReg：用点云/稀疏深度对齐 DA3 相对深度，得到米制深度。
- **多视图一致性**：如果 FreeReg 有多帧图像，DA3 的多视图模式可以提供一致深度和相对位姿，用来初始化/验证单帧配准；但 FreeReg 目前是 image-to-point cloud，多视图是扩展。
- **深度梯度/法向损失**：教师模型的距离加权表面法向损失可以借鉴到深度后处理/法向估计；不需要训练。
- **评测协议**：位姿 AUC（RRA/RTA）、重建 F1/CD、TSDF 融合参数、NVS PSNR/SSIM/LPIPS 可以作为 FreeReg 扩展评测的参考。
- **不能直接搬的**：
  - 主模型是相对深度，不是米制；FreeReg 的反投影需要米制/尺度对齐。
  - Giant 1.13B、128×H100 训练，不能训练；只能用现成权重。
  - 多视图跨视图注意力假设有重叠和静态场景；单图 image-to-point cloud 用不到多视图部分。
  - GS-DPT/3DGS 是下游应用，和配准无关。
  - 输出像素网格/分辨率、focal ratio 需要核对；不同版本的预处理可能不一致。

## Open Questions

1. 把 FreeReg 当前的深度后端换成 DA3-Large（0.30B），在 3DMatch/ScanNet 上 IR/FMR/RR 会变好还是变差？DA3 是相对深度，需要先做 scale-shift 对齐，这个对齐误差对 5 cm IR 阈值有多大影响？
2. DA3 的 camera head 输出的内参与 FreeReg 数据集给的内参差多少？如果用 DA3 内参替代真值内参，PnP 的 RTE/RRE 会掉多少？
3. DA3 单图模式的真实延迟是多少？论文的 37.6/78/160 FPS 是 32 张图的平均，不是单图；FreeReg 的 3 倍预算需要单图延迟，必须实测。
4. 多视图 DA3 能否改善 FreeReg 在低重叠/弱纹理场景的深度？如果能，代价是多大（视图数、显存、时间）？
5. DA3 的 depth-ray 表示能否直接给出像素-点云的对应？射线图 + 深度反投影得到点云，但和外部点云的尺度/坐标系对齐仍是问题；能否用射线图做 2D-3D 对应的几何验证？

## Claims

- 主张 1：一个普通 DINOv2 Transformer + depth-ray 目标足以统一任意视图几何，不需要复杂多任务架构。证据强度：**强**；依据：Table 2/3 的 SOTA，Table 6 的 depth+ray 消融，Table 7 的 VGGT 式对比。
- 主张 2：DA3 的位姿和几何精度超过 VGGT/Pi3。证据强度：**强**；依据：Table 2/3 在 5 个数据集、多数设置领先；平均几何 +25.1% vs VGGT。
- 主张 3：教师-学生伪标签能提升真实数据上的细节和泛化。证据强度：**中**；依据：Table 7 的 w/o Teacher 掉点、Fig. 8 的定性细节；但 DTU 上去掉教师略好，说明不是全面收益。
- 主张 4：DA3 的单目深度总体超过 DA2。证据强度：**中**；依据：Table 4 排名 2.20 vs 2.60，KITTI/ETH3D/DIODE 更好；但 NYU/SINTEL 低于 DA2。
- 主张 5：DA3 可以作为前馈 3DGS 的强 backbone。证据强度：**中**；依据：Table 5 在三套数据上 PSNR/SSIM/LPIPS 最好，但 NVS 对轨迹分布敏感，跨域掉点明显。

## Connections

_Auto-generated from graph/edges.jsonl._

## Relevance to This Project

本项目是免训练 image-to-point-cloud 配准：冻结扩散特征 + 单目深度，评测 3DMatch/KITTI/ScanNet，指标 IR/IN/FMR/RR/RRE/RTE，速度要在 FreeReg 的 3 倍以内。

- **能直接借鉴什么**：
  - **替换深度后端**：DA3 单图模式可以作为冻结深度模型，替代 FreeReg 现在的 ZoeDepth/MiDaS；不需要训练。优先试 DA3-Large（0.30B、78 FPS）和 Small（0.022B、160 FPS），Giant 1.13B 可能太重。
  - **尺度对齐**：DA3 输出相对深度；用点云/稀疏深度做 RANSAC scale-shift 对齐（`sD+t`），这是论文教师-学生流程里现成的步骤，可以搬到 FreeReg 的预处理。
  - **相机内参**：DA3 的 camera head 或射线图 DLT 可以提供 `K`；如果 FreeReg 数据集的内参与 DA3 估计不一致，可以用 DA3 的 `K` 做 sanity check，但最终仍建议用数据集真值内参做 PnP。
  - **多视图扩展**：如果未来把 FreeReg 扩展到多帧 image-to-point cloud，DA3 的多视图一致深度/位姿可以作为初始化或验证；单帧场景用不到。
  - **法向/梯度后处理**：DA3 教师模型的表面法向损失思想可以用于从深度算法向，辅助匹配过滤；不需要训练。
- **不能直接用的原因**：
  - 主模型是相对深度，不是米制；FreeReg 的反投影需要米制点云，必须先对齐尺度。
  - Giant 1.13B、128×H100 训练 10 天；只能推理，不能训练/微调。
  - 多视图跨视图注意力假设有重叠、静态场景；FreeReg 是单图配准，主要用单图模式。
  - 论文的 37.6/78/160 FPS 是 32 张图的平均，不是单图延迟；需要在自己的 GPU 上实测。
  - 输出像素网格/分辨率、focal ratio 与 FreeReg 的预处理可能不一致，必须核对；否则深度和像素对应会错位。
- **如果要用，最小改造是什么**：
  1. 在 FreeReg 的深度分支接入 DA3 单图推理，输出深度图；先用 DA3-Metric（如果可用）或对相对深度做 scale-shift 对齐到点云/稀疏深度。
  2. 对比 DA3-Small/Large/Giant 的 IR/FMR/RR 和单图延迟；选满足 3 倍预算的最大模型。
  3. 用 DA3 的射线图/相机头估 `K`，和数据集内参对比；如果差异大，仍用数据集内参，DA3 只提供深度。
  4. 如果深度尺度对齐误差大，先用点云做一次全局尺度搜索/ICP 粗对齐，再跑 FreeReg 的匹配。
  5. 不要直接拿 DA3 的相对深度做米制反投影；也不要在 FreeReg 里训练 DA3。
