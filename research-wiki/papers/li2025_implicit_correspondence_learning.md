---
type: paper
node_id: paper:li2025_implicit_correspondence_learning
title: "Implicit Correspondence Learning for Image-to-Point Cloud Registration"
authors: ["Xinjun Li", "Wenfei Yang", "Jiacheng Deng", "Zhixin Cheng", "Xu Zhou", "Tianzhu Zhang"]
year: 2025
venue: "CVPR 2025"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["图像到点云配准", "隐式对应", "端到端位姿回归"]
added: 2026-12-04T00:00:00Z
---

# Implicit Correspondence Learning for Image-to-Point Cloud Registration

## One-line thesis

不做"把图像特征和点云特征强行对齐再比相似度"的显式匹配，而是用一组可学习的 correspondence query 分别到图像和点云里各检测一个关键点、天然配成 2D-3D 对，再用一个位姿回归网络端到端出相机位姿；同时把"重叠区检测"从逐点二分类改成"回归相机视锥的位姿"。

## Problem / Gap

任务是室外 image-to-point-cloud 配准（KITTI、nuScenes）：给一张图和一片场景点云，估计相机在点云坐标系下的位姿 `T_gt = [R_gt|t_gt]`。

论文指出主流 matching-based 方法（先检测重叠区 → 匹配点/像素特征 → PnP-RANSAC）有三个具体毛病：

1. **重叠区检测不可靠**：现有方法（DeepI2P、CorrI2P 一类）对每个点做二分类，判断"在不在重叠区"，这是逐点的、局部的，**忽略了图像天然对应点云里一个视锥（frustum）这个全局投影关系**。结果是边界检测不准：要么漏掉重叠区内的点，要么把区外的点放进来。
2. **显式匹配不准**：靠 metric learning（contrastive / triplet / circle loss）把 2D 和 3D 特征"强行"拉到一起，但两种数据本身差异太大，直接对齐会产生大量错配（Fig. 1(a) 的红线）。
3. **优化目标间接**：PnP-RANSAC 是后处理，训练时只监督"对应对不对"，不监督"位姿对不对"，所以位姿误差不能反传到网络，收敛不稳。

这三点对应的正是三个模块：GPDM 修第 1 点，ICLM 修第 2 点，PRM 修第 3 点。

## Method

输入点云 `P ∈ R^{N×3}` 与图像 `I ∈ R^{H×W×3}`。

流程：**提特征 → GPDM 回归视锥位姿并生成点云 mask → ICLM 用 query 隐式产对应 → PRM 回归位姿残差**。

- 特征：图像用 4 阶段 ResNet+FPN，输出 `F_I ∈ R^{H×W×C}`（C=128）；点云用 4 阶段 KPFCNN，输出 `F_P ∈ R^{N×C}`。
- GPDM：把 `F_I` 全局平均后拼到每个点特征上，MLP 出"点在视锥内"的概率 `O_P ∈ R^{N×1}`；再用 `[O_P, P]` 回归视锥位姿 `T_f`；用 `T_f` 和 `K` 投影得到点云 mask `M_P`。
- ICLM：`N_q=128` 个可学习 query，交替做 Attention-Pixel / Attention-Point，共 `L=3` 轮，得到 2D/3D keypoint detector；用 detector 与特征的相似度生成 heatmap，加权坐标得到 2D/3D keypoint。
- PRM：把 detector 与 keypoint 融合，回归相对 `T_f` 的残差 `ΔR, Δt`。
- 训练：先单独训 GPDM 20 epoch（分类损失 + 视锥位姿损失），再整网训 20 epoch（总损失），Adam，lr 1e-4，weight decay 1e-6，单张 RTX 3090。

### 架构总览（模块清单）

| 模块 | 输入 | 输出 | 一句话作用 |
|---|---|---|---|
| 特征提取 | `I`、`P` | `F_I` (H×W×C)、`F_P` (N×C) | 两模态各自的稠密特征，C=128 |
| GPDM（几何先验引导的重叠区检测） | `F_I` 全局均值 + `F_P` + `P` | 视锥位姿 `T_f`、点云 mask `M_P` | 用"图像=点云中的一个视锥"这个先验，把重叠区变成可回归的几何体 |
| ICLM（隐式对应学习） | `F_I`、`F_P`、`M_P`、`N_q` 个 query | 2D/3D detector `D_I,D_P`、keypoint `K_I,K_P` | 用共享 query 在两种模态里各检一个点，绕开显式特征对齐 |
| PRM（位姿回归） | `D_I,D_P,K_I,K_P` | `ΔR, Δt`（相对 `T_f`） | 端到端出位姿，替掉 PnP-RANSAC 后处理 |
| 损失组合 | — | `L_cam + L_fru + α1L_cls + α2L_corr + α3L_div` | 分类/视锥/对应/多样性/位姿五路监督 |

### 模块 1：GPDM（Geometric Prior-guided Overlapping Region Detection Module）

- **解决什么问题**：逐点分类检测重叠区，忽略"图像对应一个连续视锥"的全局几何；边界不准会直接污染后续对应。
- **输入 / 输出**：`F_I`（H×W×C）、`F_P`（N×C）、点坐标 `P`；输出 in-frustum 概率 `O_P ∈ R^{N×1}`、视锥位姿 `T_f = [R_f|t_f] ∈ SE(3)`、mask `M_P ∈ {0,1}^{N×1}`。
- **关键运算**：
  1. `F_I` 做全局平均池化得到 1×C 向量，复制 `N` 份与 `F_P` 拼接，MLP 输出 `O_P`。
  2. 用 `[O_P, P]` 再过两个并行 MLP，分别回归 `R_f`、`t_f`。旋转用 **6D 表示**（Zhou et al. 的连续性表示），再映射回 `SO(3)`，避免四元数/欧拉角的奇异。
  3. 投影：`[x_i,y_i,z_i]^T = K·(R_f p_i + t_f)`，`u_i = [x_i/z_i, y_i/z_i]^T`。
  4. mask：`M_P^i = 1` 当且仅当 `0 ≤ u_xi < W`、`0 ≤ u_yi < H`、`z_i ≥ 0`，否则 0。
- **设计动机**：视锥是一个**连续、规整、由 6 个自由度完全确定**的几何体。把"逐点分类"换成"回归视锥位姿再投影"，等于给检测器加了一个强形状先验：噪声点不可能单独把视锥边界搞歪，因为它们要一起投票决定 6 个参数。这比逐点分类鲁棒得多。
- **消融证据**：
  - 位姿层面（Table 2）：w/o GPDM（把 `O_P > 0.5` 当重叠区，不回归视锥）→ RTE 0.45 / RRE 2.48 / Acc 91.89；Full → 0.20 / 1.24 / 97.49。作者报告 Acc +6%（相对）、RTE −56%、RRE −50%。
  - 检测层面（Table 3）：KITTI F1 94.66 → 95.03，nuScenes F1 **84.20 → 91.79**（提升巨大，说明视锥先验在更稀疏的 32 线 LiDAR 上收益更大）。

### 模块 2：ICLM（Implicit Correspondence Learning Module）

- **解决什么问题**：显式跨模态特征对齐会大量错配；而且"先算全图相似度矩阵再 argmax"的匹配方式把 2D 和 3D 当成两个独立集合，没有"这一对本来就是一伙的"约束。
- **输入 / 输出**：`N_q=128` 个可学习 query `F_q ∈ R^{N_q×C}`，图像特征 `F_I`，点云特征 `F_P`，mask `M_P`；输出 `D_I ∈ R^{N_q×C}`、`D_P ∈ R^{N_q×C}`（2D/3D keypoint detector），`K_I ∈ R^{N_q×2}`、`K_P ∈ R^{N_q×3}`（keypoint 坐标）。
- **关键运算**：
  1. 迭代交互（`k=0..L−1`）：
     `F_q^{2k+1} = Attention-Pixel(F_q^{2k}, F_I)`
     `F_q^{2k+2} = Attention-Point(F_q^{2k+1}, F_P, M_P)`
     Attention-Pixel 里 `Q = F_q W_Q`、`K = F_I W_K`、`V = F_I W_V`，标准多头注意力 + 浅 MLP。Attention-Point 唯一区别是**用 `M_P` 屏蔽非重叠区的 key**，让 query 只看重叠区。
  2. 生成 detector：最后再各做一次 Attention-Point / Attention-Pixel，得到 `D_P`、`D_I`。
  3. heatmap：`H_I = Softmax(D_I · Flatten(F_I)^T) ∈ R^{N_q×HW}`；`H_P` 同理，并用 `M_P` 抑制无关点。
  4. keypoint：`K_P = H_P P`、`K_I = H_I E_I`（`E_I` 是像素坐标矩阵），即"按 heatmap 加权平均坐标"。
- **设计动机**：这是全文最核心的思想。传统方法是"先把 2D 和 3D 特征映射到同一空间，再比距离"；本文改成"**让同一个 query 去两种模态里各找一个点**"。query 是共享的，所以第 i 个 query 在图像里找到的像素和第 i 个 query 在点云里找到的点**天然就是第 i 对对应**，根本不需要跨模态特征可比。这把"对齐特征空间"这个难题换成了"query 在各自模态里定位"这个更容易的任务。`N_q` 就是对应数量上限。
- **消融证据**（Table 2）：w/o ICLM（同时去掉 PRM，因为没 ICLM 就没法用 PRM，此时直接用视锥位姿当结果）→ RTE 1.05 / RRE 3.70 / Acc 72.64；Full → 0.20 / 1.24 / 97.49。作者报告 Acc +34%（相对）、RTE −81%、RRE −66%。**这是贡献最大的模块**。
- 参数消融：`N_q` 从 16 到 256（Table 4），Acc 95.52 / 95.70 / 96.63 / **97.49** / 97.42，128 最好；即便 16 个 query 也已超过 VP2P-match 的 83.04。
- 迭代次数（Table 5）：`L=0` → 90.01 Acc；`L=1` → 97.44；`L=3` → 97.49；`L=4` → 97.46。说明"至少交互一次"是关键，再多收益递减。
- 顺序（Table 6）：Pixel-then-Point 97.49 vs Point-then-Pixel 97.05，差别不大，选了前者。

### 模块 3：PRM（Pose Regression Module）

- **解决什么问题**：PnP-RANSAC 是训练之外的后处理，位姿不被直接监督；而且 RANSAC 对错配敏感。
- **输入 / 输出**：`D_P, D_I, K_P, K_I`；输出 `ΔR, Δt`（相对视锥位姿 `T_f` 的残差）。
- **关键运算**：
  1. `F_f = MLP([D_P, MLP(K_P), D_I, MLP(K_I)])`，把 detector 和 keypoint 拼起来，得到每对对应的融合特征。
  2. 注入全局信息：`F_f` 平均池化后拼回，得到 `F_s`；再 `f_pose = Avgpool(MLP(F_s))`，得到一个 1×C_pose（512）的"位姿敏感特征"。
  3. 两个并行 MLP 回归 `ΔR`、`Δt`。
  4. 残差定义：`ΔR_gt = R_gt·(R_f)^{-1}`，`Δt_gt = t_gt − ΔR_gt·t_f`。即先把 `T_f` 当成粗位姿，网络只学"还差多少"。
- **设计动机**：用 GPDM 的视锥位姿当初值，PRM 只回归残差，搜索空间小、稳定；同时整条链可微，位姿损失能反传到 ICLM 和 GPDM。这解决了"优化目标间接"。
- **消融证据**（Table 2）：w/o PRM（用 PnP-RANSAC 替）→ RTE 1.05 / RRE 4.96 / Acc 82.00；Full → 0.20 / 1.24 / 97.49。作者报告 Acc +19%（相对）、RTE −81%、RRE −75%。

### 模块 4：损失函数

- **解决什么问题**：五路监督各管一件事。
- **关键运算**：
  - `L_cls`：加权二元交叉熵，监督 `O_P` 与 GT 的 in-frustum 标签（标签由 `R_gt,t_gt,K` 投影得到）。
  - `L_fru`：`||R_gt − R_f||₂ + ||t_gt − t_f||₂`，监督视锥位姿（GT 相机位姿就是视锥位姿）。
  - `L_corr`：`||f(K_P; K, R_gt, t_gt) − K_I||₂`，把 3D keypoint 按 GT 位姿投影，和 2D keypoint 对齐。
  - `L_div`：`L_2d + L_3d`，`L_3d = (1/N_q) ΣΣ max(0, Δ_3d − ||K_P^j − K_P^k||₂)`（同理 2D），`Δ_3d=1 m`、`Δ_2d=5 px`。作用是**把 keypoint 推开**，防止所有 query 收敛到同一个高响应点。
  - `L_cam`：`||ΔR_gt − ΔR||₂ + ||Δt_gt − Δt||₂`。
  - 总：`L_total = L_cam + L_fru + α1L_cls + α2L_corr + α3L_div`，`α1=1, α2=0.1, α3=0.1`。
- **设计动机**：没有 `L_div` 时，128 个 query 会塌缩到少数显著点（类似 attention 的 mode collapse），对应数量骤减；有了 margin 约束，keypoint 被迫分散，覆盖更大区域，PnP/回归更稳。
- **消融证据**：论文未单独去掉 `L_div` 做消融（只做了模块级），所以 `L_div` 的具体贡献数字未报告。

## Key Results

**KITTI（Table 1，0-8 训练 / 9-10 测试，图像 160×512，点云 40960）**

| 方法 | RTE (m) ↓ | RRE (°) ↓ | Acc (%) ↑ |
|---|---|---|---|
| Grid Cls. + PnP | 3.64 | 19.19 | 11.22 |
| DeepI2P(3D) | 4.06 | 24.73 | 3.77 |
| DeepI2P(2D) | 3.59 | 11.66 | 25.95 |
| CorrI2P | 3.78 | 5.89 | 72.42 |
| VP2P-match | 0.75 | 3.29 | 83.04 |
| **Ours** | **0.20** | **1.24** | **97.49** |

- 比 VP2P-match：RTE 降 0.55 m、RRE 降 2.05°、Acc 升 14.45 个百分点。这两个数就是摘要里的"reduction of 0.55m in RTE and 2.05° in RRE"。

**nuScenes（Table 1，850 场景训练 / 150 测试，图像 160×320，点云 40960）**

| 方法 | RTE (m) ↓ | RRE (°) ↓ | Acc (%) ↑ |
|---|---|---|---|
| DeepI2P(2D) | 2.78 | 4.80 | 38.10 |
| CorrI2P | 3.04 | 3.73 | 49.00 |
| VP2P-match | 0.89 | 2.15 | 88.33 |
| **Ours** | **0.63** | **2.13** | **90.94** |

- Acc +2.61 个百分点、RTE −0.26 m、RRE −0.02°，提升幅度远小于 KITTI。作者归因于 nuScenes 的 32 线 LiDAR 更稀疏、点云由多帧累积（论文说"point cloud is accumulated from the nearby frames"），跨模态更难。

**代价**：论文未报告推理时间、参数量、显存。只报告训练用单张 RTX 3090，两个数据集分别训练（KITTI 一个模型、nuScenes 一个模型），每个 20+20 epoch。

**定性（Fig. 3）**：在 VP2P-match 失败的难场景（初始 RTE 7.14 m / RRE 108.94°），Ours 能到 0.22 m / 0.14°，说明对大初始错位有一定鲁棒性。

## Assumptions

1. 相机内参 `K` 已知且固定（视锥投影、mask、`L_corr` 全靠它）。
2. 单针孔相机、无畸变；鱼眼/畸变模型未讨论。
3. 场景静态，且图像与点云来自**同一场景**（nuScenes 的点云是从附近帧累积的，图像是当前帧——已经隐含"短时间窗口内场景不变"）。
4. 视锥是一个完整的凸体：忽略遮挡——被前景挡住的背景点仍在视锥内，mask 仍标 1，但图像里看不到它们。这会让 `M_P` 包含"几何在视锥内但视觉不可见"的点。
5. 点云覆盖相机视场：若点云只覆盖图像视场的一小部分，视锥回归的 `t_f` 会不稳（`O_P` 几乎全 0/全 1，退化）。
6. 训练与测试同域（KITTI 序列 0-8 → 9-10；nuScenes 850 → 150 场景），未做跨数据集。
7. `N_q=128` 足以覆盖重叠区；对应数量上限就是 128。
8. GT 位姿与内参可得（训练 `L_cam`、`L_fru`、`L_corr` 都需要）。

## Limitations / Failure Modes

1. **论文没解决的问题**：论文没有局限性章节，结论只讲三个模块有效。可视为作者未主动承认任何局限。
2. **论文回避/没讨论的问题**：
   - **没有 runtime / 参数量 / 显存**：GPDM + ICLM + PRM 三级串联，还带 128 个 query 的 3 轮注意力，实际速度完全没报；对"能否部署"这个问题等于没回答。
   - **Acc 的定义偏宽**：Acc 是 RTE < 2 m 且 RRE < 5° 的比例，不是严格的 5 cm/5°；97.49% 听起来很高，但和 3DMatch 的 RR 口径不可比。
   - **两数据集分别训练**：没有跨数据集测试，也没报"KITTI 训练的模型直接跑 nuScenes"的零样本数字。
   - **遮挡被忽略**：视锥 mask 不区分"在视锥内但被遮挡"，这些点会进入 ICLM 的 key 集合，可能把 query 引到图像里看不见的区域。论文没讨论。
   - **对应数量上限 128**：Table 4 显示 256 个 query 并没有更好（97.42 vs 97.49），但也没解释为什么；大场景/高分辨率图是否需要更多对应未知。
   - **依赖 GT 位姿回归视锥**：`L_fru` 直接把 GT 相机位姿当视锥位姿的监督，等于假设"图像就是相机在点云里的视锥"，这个假设在点云有严重缺失（例如只扫描了半边）时会偏。
3. **什么场景会失效**：
   - **低重叠/点云只覆盖部分视场**：`O_P` 退化，视锥回归不稳，PRM 的残差回归失去初值；此时 Acc 会向 w/o GPDM 的 91.89 靠拢。
   - **强遮挡**：视锥 mask 包含不可见点，ICLM 的 Attention-Point 会聚合到这些点的特征，query 定位偏移。
   - **动态场景**：nuScenes 的多帧累积点云里如果有移动车辆，会与当前帧图像不一致；论文没处理。
   - **稀疏 LiDAR**：nuScenes 32 线的 Acc 只有 90.94（vs KITTI 97.49），说明稀疏度是硬约束；更稀（16 线）会更差。
   - **大 roll/pitch**：KITTI 的错位设定是"绕 up 轴旋转、范围不限 + 地面 2D 平移 ±10 m"，没有大 roll/pitch；6D 旋转表示本身支持，但没验证。
   - **弱纹理**：ICLM 的 Attention-Pixel 依赖图像特征，白墙/夜间图像会让 query 在像素维度上无法定位。
4. **什么条件下会失败（可检验）**：
   - 若 `O_P` 的预测几乎全为 0 或全为 1（视锥退化为"全部/没有"），`T_f` 不可信，PRM 残差会很大；可用 `O_P` 的熵做自检。
   - 若 `N_q` 个 keypoint 的多样性不足（`L_3d` 的 margin 1 m 内挤了太多点），有效对应数会远小于 128；可统计 keypoint 两两距离。
   - 重叠率低于某个值（论文未报告）时，`M_P` 内的点数不足，图/注意力都退化；没有定量曲线。
   - 点云密度低于 nuScenes 32 线时，Acc 预计继续下降（90.94 已是较低点），但论文没给下界。

## Reusable Ingredients

- **"重叠区 = 视锥"的几何先验**：这是零训练、零参数的思想。FreeReg 可以用当前估计的位姿 + 内参，把点云投到图像，得到"哪些点落在视场内"的 mask，作为对应筛选/深度投影的有效区。这比逐点分类稳，且不需要任何网络。
- **query-based 隐式对应**：思想可借，但 query、Attention 层、detector 都要训练，免训练框架不能直接用。可考虑的免训练替代是"用冻结 VFM 特征 + 匈牙利匹配"或"用扩散特征做双向最近邻"，本质仍是显式匹配。
- **位姿残差回归（`T_f` + `ΔT`）**：如果将来做需要训练的精修头，"先粗后残差"的两段式是稳定配方；对免训练框架，可换成"粗位姿 + 加权 SVD 残差"。
- **`L_div` 的多样性约束**：如果做任何"多假设/多对应"的模块，这个 margin 约束可以直接借（1 m / 5 px）。
- **6D 旋转表示**：避免回归旋转时的奇异，任何需要回归旋转的模块都适用。
- **不能直接搬的**：GPDM/ICLM/PRM 全部需要训练和 GT 位姿；`L_corr`、`L_fru` 都需要 GT。

## Open Questions

1. 如果把 GPDM 的"视锥 mask"单独拿去做 FreeReg 的对应筛选（不训练，只用当前位姿投影），能提升多少 IR？这是最便宜的可检验实验。
2. 视锥先验假设"图像=点云中的一个完整视锥"，但遮挡点仍在视锥内。加一个可见性判断（z-buffer）会不会让 nuScenes 的 90.94 更高？
3. `N_q=128` 是精度与速度的折中还是纯精度最优？Table 4 显示 256 没更好，是数据规模限制了对应数，还是 `L_div` 让 query 分散后没有更多可匹配点？
4. 两个数据集分别训练，跨数据集的零样本性能如何？如果 KITTI→nuScenes 掉很多，说明视锥先验也没解决域偏移。
5. 把 PRM 换成"可微 PnP + 位姿损失"（类似 Diff2I2P 的 BPnP），精度会不会更高？PRM 的 MLP 回归是否有精度上限？

## Claims

- 主张 1：用共享 query 在两种模态各检一个关键点，可以绕开显式跨模态特征对齐，KITTI Acc 从 83.04 提到 97.49。（证据强度：强；依据：Table 1 + Table 2 的 w/o ICLM）
- 主张 2："重叠区是视锥"的几何先验能显著改善重叠区检测，nuScenes F1 从 84.20 提到 91.79。（证据强度：强；依据：Table 3）
- 主张 3：位姿回归网络（PRM）比 PnP-RANSAC 后处理更好，Acc +19%（相对）。（证据强度：强；依据：Table 2 的 w/o PRM）
- 主张 4：在 KITTI 和 nuScenes 上都是 SOTA。（证据强度：中；依据：Table 1，但 Acc 阈值是 2 m/5°，且 nuScenes 只比 VP2P 高 2.61 个点）
- 主张 5：对大初始错位鲁棒。（证据强度：中；依据：Fig. 3 定性，初始 108.94° 仍能收敛，但只有 3 个样例，没有定量分布）
- 主张 6：端到端可优化、训练稳定。（证据强度：中；依据：两阶段训练 + 损失设计，但没有收敛曲线/方差报告）

## Connections

_Auto-generated from graph/edges.jsonl._

同批相关（人工补充）：
- GraphI2P（Bie et al., CVPR 2025）：同样做 KITTI/nuScenes 室外 I2P，但走"虚拟点云 + 图剪枝 + SVD"，与本文"视锥先验 + query + 位姿回归"是两条对立路线；两文都对比了 VP2P/CFI2P。
- Diff2I2P（Mu et al., ICCV 2025）：同样认为"PnP-RANSAC 不可微导致优化间接"，但用 BPnP 解决，本文用位姿回归网络解决。
- Flow-I2P（An et al., IJCV 2025）：同样关注跨模态交互，但面向室内、走流形对齐。

## Relevance to This Project

FreeReg 是免训练 I2P 配准，冻结扩散特征 + 单目深度，评测 3DMatch/KITTI/ScanNet，速度上限 FreeReg 的 3 倍。

- **能直接借鉴**：
  1. **视锥 mask 作为对应筛选/有效区**：零训练。FreeReg 可以用当前位姿把点云投到图像，落在视场外的点直接丢弃，避免它们参与特征匹配。这比"按深度阈值过滤"更有几何依据。
  2. **"位姿残差"思路**：FreeReg 现在是一次性出位姿；可以改成"粗位姿 + 加权 SVD 残差"的两段式，第二段只在小范围内优化，稳定且无需训练。
  3. **`L_div` 的多样性约束**：如果 FreeReg 要做多假设采样（例如从扩散特征里取多个候选对应集），可以用 1 m / 5 px 的 margin 防止候选塌缩。
- **不能直接用**：
  - GPDM/ICLM/PRM 全部需要训练（KITTI 0-8、nuScenes 850 场景）和 GT 位姿；与"不允许训练"冲突。
  - query、detector、位姿回归头都是学出来的，免训练无法复用权重。
  - 方法针对室外 LiDAR（点云 40960、图像 160×512），FreeReg 的主战场是室内 3DMatch/ScanNet，输入尺度不同。
- **如果要用，最小改造**：
  1. 在 FreeReg 的对应阶段前加一步"视锥筛选"：用 FreeReg 的粗位姿估计（或单位位姿 + 深度）把点云投影，只保留落在图像内的点，减少区外干扰。
  2. 在 FreeReg 的位姿求解后加一步"视锥一致性检查"：把最终点云投影回图像，统计落在视场内的点比例；比例过低说明位姿可能错了，可作为置信度。
  3. 速度：投影 + 筛选是毫秒级，完全在预算内。
  4. 如果未来允许训练一个轻量精修头，"粗位姿 + ΔT 回归"是现成配方，但那就偏离免训练路线了。
