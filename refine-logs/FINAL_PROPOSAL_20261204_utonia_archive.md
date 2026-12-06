# FINAL PROPOSAL：Utonia 共享 3D 编码器（2026-12-04）

**状态（2026-12-04）**：24 对小试 + 60 对独立确认均阴性，已停止正式实现与全量。24 对：C=Utonia AUC 0.587、0/24；A=FCGF 0.744、2/24；逐库三次重复 recover 0 / lose 1；C 低于随机初始化（0.620）。60 对：C_fuse 27/60 vs A_fuse 30/60，逐次 recover [3,4,4] / lose [8,6,7]。结果见 `refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md`。以下保留原提案作记录，不再是推荐方案。

## 研究动机

前几轮已经把选择器路线走完：三专家/混合权重、动态权重、cost-only OT、结构感知选边都阴性；结构选边 24 对 C=B=S=3/24，无增量。真正的瓶颈在表示层：室内候选池缺失约 490 对，真/假边代价 AUC 只有 3DMatch 0.546、ScanNet 0.660，top-1 精度 9.5%/20.2%；24 对同口径下 726 条互选真边剪枝后只剩 197 条。真值真边的优势经过原剪枝+尺度后仍在（B 18/24、C 19/24），说明“边存在，但描述子分不开/选不出”。

“生成伪 RGB 直接匹配”也已试过：ControlNet 生成图 + MatchAnything 单源 38/60、融合 52/60；不生成的深度条件图单源 46/60、融合 57/60；FreeReg 57/60。生成这一步有损，不能重复。现有最强目标表示是深度条件图 + RoMa，单源 59/60；后续必须超过它。

3D 基础模型路线还没试过，而且直接补几何描述子：用同一个冻结 Utonia/PTv3 编码源伪点云和目标实测点云，替换 FCGF 几何分支；图像扩散分支、PCA/拼接、剪枝、求解器不变。

## 缓存诊断（2026-12-04）

24 对池缺失，同一互选/剪枝/求解：IMG 2/24、GEO 2/24、FUSE 4/24、IGEO 19/24、IIMG 10/24。理想几何能穿过原后处理，说明限制在几何分支；IGEO 是 GT 诊断，不是可部署上界。这支持“换几何描述子”，但不证明 Utonia 一定行。

## Problem Anchor

- **问题**：源伪点云与目标点云的几何描述子（FCGF）在尺度/密度/噪声差异下真边召回低，候选池进不来；换匹配器/选边器无效。
- **不解决**：真正零重叠的对、源深度完全错误的对、需要训练新匹配器的场景。
- **成功定义**：24 对同管道 A/B/C 探索小试中，逐库救回/弄丢/重复稳定性优于 A；AUC ≥0.60 且比 A +0.05 只作辅助；加入少量原成功样本 + KITTI 回归；端到端 ≤3× 原版 FreeReg。不再用“每库 +20 对”的绝对门槛；59/60 的 RoMa 目标表示是另一条插入点，不作为 Utonia 直接门槛。

## Method Thesis

用**同一个冻结 3D 基础模型**编码两侧点云，让源/目标在同一特征空间、同一感受野下比较；不碰图像-点云跨模态对齐，也不训练匹配器。

## Method

1. 源侧：DA3 深度 + 源 RGB 颜色 + 法向 → 伪点云；目标侧：实测深度 + 常量颜色 + 估计法向。
2. 两侧过同一冻结 Utonia（先 `utonia_tiny`，再 `small`）；按官方 transform 做尺度/网格采样；源/目标同一套，不读目标 RGB。
3. 取逐点特征替换 `pipeline/gen_feat.py` 的 FCGF 分支；图像扩散特征、PCA 128、0.5/0.5 拼接、互选、τ=0.3、RANSAC/PnP 不变。
4. 若 Utonia 需要 color/normal，目标侧用常量色 + 深度法向；做“有/无 color/normal”消融。

## Three Arms

| 臂 | 几何分支 |
|---|---|
| A | 当前 FCGF（两侧） |
| B | Utonia 只换目标侧（隔离目标特征质量） |
| C | Utonia 两侧（共享 3D 空间） |

**必要对照**：
- C-random：同架构随机初始化 Utonia（同参数量、同维度），排除“只是参数更多/维度更高”；
- C-dim：FCGF 后接随机投影到 486 维，排除维度效应；
- C-color：两侧都用常量色（而不是源 RGB/目标常量），排除颜色域差；
- C-tiny vs C-small：检查 encoder 容量的影响。

同关键点、同图像特征、同剪枝/求解；先看 AUC/top-1、候选池上界，再看 RR/IR/IN/FMR/RRE/RTE 和速度。C 必须优于 C-random/C-dim，才能归因于预训练特征。

## Preconditions

- Utonia 权重：`utonia_tiny.pth` 已下载到 `/home/data/return/paper_exam/Utonia/ckpt/`（36MB）；small/base 未下。
- 环境：`return-unicorrn`（Py3.11 + torch 2.7 + flash_attn + spconv + torch_scatter）已跑通 Utonia tiny；真实点云前向 0.431 秒/28.3 万点。
- 速度：tiny 在 28.3 万点真实点云上前向 0.431 秒；两侧约 0.86 秒/对，需和 FreeReg 端到端一起实测；超 3× 则降采样/只换目标侧。
- 点云密度：源伪点云/目标稀疏深度可能需要补密或降采样；两侧同一预处理。
- 颜色/法向：无 color/normal 时特征可能退化；做消融。

## Gates

1. 24–32 对小试：AUC ≥0.7 或比 FCGF +0.05；池上界 +≥20 对；否则停。
2. 全量：RR 不下降 >5 对；IR/IN/FMR 不显著变差；端到端 ≤3× FreeReg。
3. C 必须 > B > A 的方向一致；若 C ≤ B，说明“共享空间”没有增量，停。
4. 环境/权重失败 → 用 `utonia_tiny` 或 LitePT/PTv3；仍失败则只做 FCGF+全局检索，不静默换模型。

## Novelty Boundary

- 不能主张“首次用 3D 基础模型做配准”：ZeroReg/DINOReg/PointVGGT 已用基础模型做 3D-3D 或多视角 RGB-D；Utonia 本身是点云编码器。
- 不能主张“首次生成图像做配准”：C-GenReg（CVPR 2026）已做 geometry-to-image + MASt3R；本项目内部也已试过并阴性。
- 可主张的窄边界：严格 I2P 下，用**同一个冻结 3D 基础模型编码源伪点云和目标点云**，替换 FCGF 几何分支，保持图像扩散分支和原求解器；用 AUC/池上界证明它补的是“几何描述子/候选质量”。工程适配 + 诊断贡献，不是新算法。

## Risks

- 环境装不上 / 权重下载失败 / 速度超 3× / 颜色法向缺失退化 / Utonia 期望稠密点云。
- 结果可能只是“换了一个更强的几何描述子”，novelty 薄；必须用 A/B/C 拆分“目标特征 vs 共享空间”，并报告速度。

## Next Step

先做 Phase 0 环境/权重冒烟，再跑 24–32 对 A/B/C；小试过门槛才建 `experiments/freereg_utonia/`。不直接全量。
