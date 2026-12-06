# Idea Discovery 报告：跨模态表示——深度条件伪 RGB 与 3D 基础模型特征

**方向**：从 baseline 的真实瓶颈倒推两条跨模态表示路线：(A) 目标点云深度生成伪 RGB，再用 2D 匹配器与源 RGB 匹配；(B) 用 3D 基础模型提目标点云特征，与图像特征对齐。
**日期**：2026-12-04
**Pipeline**：research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline
**当前状态**：文献与既有实验核对完成；方案与 3 臂设计完成；Utonia tiny 24 对小试已跑完并阴性（2026-12-04），停止正式实现；外部评审见文末。

## Executive Summary

先给结论，避免重复已经做过的事：

1. **“生成伪 RGB 直接匹配”已经试过，阴性。** ControlNet 生成目标图 + MatchAnything 单源 38/60，融合 52/60；同一设置下 FreeReg+剪枝 57/60。生成这一步本身有损：不生成、直接把 ControlNet 的深度条件图交给匹配器，单源 46/60、融合 57/60（打平）。
2. **RoMa 在深度条件图上单源 59/60 是历史小样本，不是“普遍最强”**。严格重调 28 对：FreeReg 27/28、RoMa 25/28、加权融合 28/27/27；严格确认 24 对：24/24、22/24、24/24；严格历史 44 对：41/44、35/44、41/44。结论是“没有稳定成功率提升，确认集更稳的是位姿误差降低”。因此 59/60 只能作强比较方法，不能当所有新方案的门槛；Utonia 换的是**几何分支**，直接对照是同管道 A=FCGF。
3. **缓存诊断把瓶颈收紧了**：图像-only 2/24、FCGF-only 2/24、融合 4/24、理想几何 19/24。下游能用好几何，当前卡在几何分支。因此真正该试的是 3D 基础模型：用同一个冻结 Utonia/PTv3 编码源伪点云和目标实测点云，替换 FCGF 几何分支；图像扩散分支不变。
4. **Utonia tiny 24 对小试 + 60 对独立确认均已跑完，阴性，已停止正式实现。** 24 对修正协议（两侧独立掩码、官方四级 486 维、全零无色）：A=FCGF AUC 0.744、2/24；C=Utonia 两侧 AUC 0.587、0/24；逐库三次重复 recover 0 / lose 1。C 低于随机初始化（0.620）和 FCGF 随机投影（0.741）。24 对 C_fuse 4/24 vs A_fuse 3/24 的 +1 对没有复现：60 对独立确认（每库 15 成功 + 15 失败）A_fuse 30/60、C_fuse 27/60，逐次 recover [3,4,4] / lose [8,6,7]；几何单独 C 仅 1/60，随机初始化 15/60。结论：冻结 Utonia tiny 没有补上几何描述子；不建 `experiments/freereg_utonia/` 正式实现，不跑全量。详见 `refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md`。

## 研究动机与 baseline 瓶颈

前几轮已经把“选谁”这条路走完：三专家/混合权重/动态权重、cost-only OT、结构感知选边都阴性；结构选边 24 对 C=B=S=3/24，无增量。真正的瓶颈在表示层：

- 室内候选池缺失约 490 对，是打分选错（170 对）的约 2.9 倍；
- 真/假边代价 AUC 只有 3DMatch 0.546、ScanNet 0.660；top-1 精度 9.5%/20.2%；
- 24 对同口径：21,619 个源点有真目标，726 条互选真边，τ=0.3 剪枝后只剩 197 条；
- 真值真边的优势经过原剪枝+尺度后仍在（B 18/24、C 19/24），说明“边存在、但描述子分不开/选不出”。

因此这轮只看两条能改变**候选质量**的表示路线，不再做选择器。

## 既有证据：伪 RGB 这条路已经走到哪

来自 `refine-logs/EXPERIMENT_RESULTS_20261201_strict_three_arm.md` 与 `EXPERIMENT_RESULTS_20261201_retune_strict.md`，严格设置（只有源 RGB + 目标点云，不读目标 RGB）：

| 目标表示 | 匹配器 | 单源 | 并集融合 | 平均 IR（3D/KITTI/ScanNet） | 备注 |
|---|---|---:|---:|---|---|
| 目标 RGB（非严格） | MatchAnything | 57/60 | 60/60 | .958/.896/.899 | 只在目标 RGB 可用时成立，不能混报 |
| 传感器深度灰度 | MatchAnything | 38/60 | 56/60 | .785/.669/.404 | 严格基线 |
| ControlNet 深度条件图（不生成） | MatchAnything | 46/60 | 57/60 | .852/.908/.519 | 打平 FreeReg |
| ControlNet 生成图 | MatchAnything | 38/60 | 52/60 | .648/.601/.476 | **最差；生成有损** |
| 深度条件图 | RoMa | **59/60** | — | — | 现有最强目标表示 |
| FreeReg+剪枝 | — | **57/60** | — | .944/.923/.751 | 原基线 |
| 严格重调 28 对 | FreeReg / RoMa / 加权融合 | 27/28 | 25/28 | 28、27、27（三种子） | 无稳定成功率提升 |
| 严格确认 24 对 | FreeReg / RoMa / 加权融合 | 24/24 | 22/24 | 24/24（三种子） | 位姿误差降低 |
| 严格历史 44 对 | FreeReg / RoMa / 加权融合 | 41/44 | 35/44 | 41/44（三种子） | 无稳定提升 |

读法：

- 生成图不是“目标 RGB 泄漏”：生成只用目标深度，不读目标 RGB；但 ControlNet 的 `control_v11f1p_sd15_depth_ft.pth` 与 ScanNet 训练场景有重叠风险，不能排除记忆。
- 生成图的布局大体对，但颜色/材质是模型补的；匹配器输入会转灰度，所以“颜色变了”不是充分解释；真正的问题是生成这一步把几何条件图里可用的结构也改坏了。
- 直接生成 + 无权并集已经判死；**不是“生成辅助配准”整条方向判死**。RoMa 在深度条件图上单源 59/60，说明“目标表示 + 强匹配器”还有空间，但下一步要针对这个 59/60 做增量，而不是回到生成图。

## Literature Landscape

- **C-GenReg**（CVPR 2026，代码在 `/home/data/return/paper_exam/CGenReg`）：把点云几何转成多视角一致 RGB，用 MASt3R 提稠密对应，再与 GeoTransformer 几何分支概率融合；3D-3D 配准，免训练，但依赖 Cosmos-Transfer/MASt3R，推理重。它已经覆盖“几何生成图像 + 匹配”的大框架，不能把“生成伪 RGB”当首创。
- **GRIP**（Gaussian rendering as cross-modal bridge）、**ReFineR**（point splatting 精修）、**DepthI2P**（深度一致性位姿检索）：分别覆盖渲染桥接、像素级精修、深度检索；都不是“从目标深度生成伪 RGB 再匹配”。
- **Utonia**（ICML 2026，代码在 `/home/data/return/paper_exam/Utonia`）：跨域预训练 PTv3 点云编码器，权重 `Pointcept/Utonia`（tiny/small），输入 coord/color/normal，支持无 color/normal；需要 CUDA 12.4 + PyTorch 2.5 + FlashAttention + spconv，单独环境。
- **PointVGGT**（多视角 RGB-D 零样本配准）、**FlashVGGT**（视觉几何 Transformer 加速）、**ZeroReg/DINOReg**（基础模型做 3D-3D 配准）：都不是“单图 + 单点云”的 I2P 稠密描述子。
- **ULIP/Uni3D/OpenShape**：图像-文本-3D 全局对齐，偏检索/分类，不是稠密对应；可作为全局候选检索的备选，不作为主方案。
- 本机现状：`return-unicorrn` 环境满足 Utonia 依赖；`utonia_tiny.pth` 已下载并跑通真实点云前向（0.431 秒/28.3 万点）；`FlashVGGT/ckpts` 仍为空。ControlNet 生成链路可用（已跑通 2 对伪 RGB 可行性小试）。

## 伪 RGB 可行性小试（本机，2026-12-04）

用现有 SD1.5 + depth ControlNet 对 3DMatch/ScanNet 各 1 对目标深度生成伪 RGB（`idea-stage/pilots/pseudo_rgb_feasibility.py`，输出 `output/pseudo_rgb/`）：

- 3DMatch redkitchen：桌子、椅子、台面的位置与深度一致；但颜色/材质被模型改写（红台面、红桌、地毯纹理都是补的）。
- ScanNet：几何大体对，白墙/黑板被改成红墙，纹理语义变化大。
- 结论与既有 60 对实验一致：**生成图几何可用、外观不可信**；直接拿它做 2D 匹配会把外观差异当成匹配噪声。除非换成多视角一致生成/更强生成器，否则不重复这条。

## Ranked Ideas

| 排名 | 想法 | 补哪个瓶颈 | 训练 | 现有证据 | 结论 |
|---|---|---|---|---|---|
| 1 | **Utonia 共享 3D 编码器**：源伪点云 + 目标点云同一冻结 Utonia，替换 FCGF | 几何描述子弱、候选池缺失 | 无 | **24 对 + 60 对确认均阴性**：C 几何 0/24、1/60；C_fuse 27/60 vs A_fuse 30/60；逐次 net 下降 | **停止，不建正式实现** |
| 2 | **Utonia 第二几何专家**：保留 FCGF，加一路 Utonia 距离，秩融合 | 几何描述子弱，但保留 FCGF | 无 | Utonia 单独已低于 FCGF；融合前需先证明 Utonia 有增量 | 低优先，Idea 1 阴性后不自动续做 |
| 3 | **深度条件图 + RoMa 选择性融合** | 目标表示 + 强 2D 匹配器 | 无 | RoMa 单源 59/60；加权融合 24/24 holdout | 必须超过 59/60 才立项 |
| 4 | **多视角一致生成伪 RGB（C-GenReg 式）** | 生成图外观不一致 | 无（重型模型） | C-GenReg 已覆盖；单视图生成 38/60 | 速度/依赖高风险，低优先 |
| 5 | **生成伪 RGB 只做候选验证** | 选择错误（170 对） | 无 | 选择器已近饱和；生成 6 秒/对 | 低优先，不解决池缺失 |

### Idea 1：Utonia 共享 3D 编码器（小试阴性，已停止）

**24 对小试 + 60 对确认结果（2026-12-04）**：24 对：A=FCGF AUC 0.744、2/24；C=Utonia 两侧 AUC 0.587、0/24；逐库三次重复 recover 0 / lose 1；R 0.620、0/24；D 0.741、5/24；N 0.615、0/24；C32/C128 0.588、0/24；A_fuse 3/24；C_fuse 4/24。60 对独立确认：A 26、C 1、R 15、IMG 25、A_fuse 30、C_fuse 27；C_fuse 对 A_fuse 逐次 recover [3,4,4] / lose [8,6,7]。C 低于随机初始化、低于 FCGF 和 FCGF 随机投影，不能归因于预训练 3D 特征；24 对的 C_fuse +1 是噪声。按门槛停止正式实现与全量。详见 `refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md`。

**原方案（保留作记录）**：
**Baseline 缺口（收紧后的表述）**：FreeReg 本来就用同一个 FCGF 编码源伪点云和目标点云（`pipeline/gen_feat.py`），所以“共享 3D 空间”不是这次新增的能力。0.546/0.660 的 AUC 是**图像扩散+几何混合描述子**的可分性，不是 FCGF 单独；现有证据只证明“混合描述子分不开”，还没有证明“FCGF 是主瓶颈”。因此本 idea 的动机只能是：**验证几何分支是否限制了对应质量，以及跨域预训练的三维表示能否缓解源伪点云/实测点云的差异**。不能直接说“FCGF 是主瓶颈，Utonia 正好解决”。

**做法**：
1. 源侧：DA3 深度 + 源 RGB 颜色 + 法向 → 伪点云；目标侧：实测深度 + 常量颜色 + 估计法向。
2. 两侧都过同一个冻结 Utonia（先 `utonia_tiny`，再 `small`），取逐点特征；替换 `pipeline/gen_feat.py` 的 FCGF 分支，图像扩散分支、PCA、0.5/0.5 拼接、互选、τ=0.3、RANSAC/PnP 都不变。
3. 若 Utonia 需要 GridSample/尺度归一化，按官方 transform 做；源/目标用同一套，不读目标 RGB。

**3 臂（按方案三“原基线 / 只改基线 / 改完加方法”重写）**：
- A：原基线，两侧 FCGF，原预处理；
- B：只改输入适配，两侧仍是 FCGF，加入可公平共享的尺度/采样/颜色/法向改动；
- C：在 B 的同一输入协议上，两侧换成冻结 Utonia。
**不要用“Utonia 只换目标侧”当 B**：源侧 FCGF、目标侧 Utonia 是两个不兼容特征空间，B 失败不能说明“目标特征不好”，C>B 也不能归因于共享空间。
必要对照：C-random（同架构随机初始化 Utonia）、C-dim（FCGF 投到同维度）、C-color（两侧同色/无色）、几何单独/图像单独/融合。C 必须优于 C-random/C-dim，才能归因于预训练。
同关键点、同图像特征、同剪枝/求解；主指标先看 AUC/top-1、候选池上界，再看 RR/IR/IN/FMR/RRE/RTE 和速度。

**门槛（按二审修正）**：AUC ≥0.60 且比 A +0.05 只作辅助；主判断是同求解预算下**逐库救回/弄丢/重复稳定性**，不能只看总成功数；24 对池缺失之外加少量原成功样本 + KITTI 回归，检查是否以破坏好样本换救回；先做冻结模型保存/独立重载/推理一致性；端到端 ≤3× FreeReg。不再用“每库 +20 对”的绝对门槛。

**风险**：环境（FlashAttention/spconv/CUDA 12.4）可能装不上；Utonia 权重需下载；PTv3 在 10k 点上的速度可能超 3×；Utonia 期望更稠密的点云，源伪点云/目标稀疏深度可能需要补密/降采样；颜色/法向缺失时特征可能退化。

### Idea 2：Utonia 第二几何专家（备选）

保留 FCGF，把 Utonia 距离作为第二路几何证据，按秩融合（不直接拼接），避免 Utonia 单独不如 FCGF 时整体下降。3 臂：A FCGF；B Utonia；C 秩融合。门槛同 Idea 1，且 C 必须 > A；若 C ≤ A，停止。

### Idea 3：深度条件图 + RoMa 选择性融合（必须超过 59/60）

现有 RoMa 在深度条件图上单源 59/60；此前的加权融合在 holdout 24/24，但那是深度条件图 + RoMa 与 FreeReg 的加权融合，不等于生成图。新方案只能做“选择性融合/拒配”，不能再做无权并集。3 臂：A FreeReg 57/60；B RoMa 单源 59/60；C 选择性融合（支持/覆盖/一致性门控）。门槛：C > 59/60，且不弄丢 B 的成功对；速度 ≤3×。若 C 只是打平 59/60，不立项。

### Idea 4/5：生成伪 RGB 的多视角/验证变体（低优先）

- 多视角一致生成（C-GenReg/Cosmos）能缓解单视图外观不一致，但依赖重型 WFM/MASt3R，速度大概率超 3×；C-GenReg 已覆盖这个框架，novelty 低。
- 生成图只做候选验证：每个候选 6 秒，170 个选择错误对 × 多候选，速度不可接受；且选择器已近饱和，不解决 490 对池缺失。

## Novelty Verification

- **不能主张**“首次用生成图像做配准”：C-GenReg（CVPR 2026）已做 geometry-to-image + MASt3R + 概率融合；本项目内部也已试过 ControlNet 生成图 + MatchAnything，阴性。
- **不能主张**“首次用 3D 基础模型做配准”：ZeroReg/DINOReg/PointVGGT 已用基础模型做 3D-3D 或多视角 RGB-D；Utonia 本身是点云编码器。
- **可主张的窄边界**：在严格 I2P（只有源 RGB + 目标点云）下，用**同一个冻结 3D 基础模型编码源伪点云和目标点云**，替换 FCGF 几何分支，保持图像扩散分支和原求解器；用 AUC/池上界证明它补的是“几何描述子/候选质量”，不是选边器。这是工程适配 + 诊断贡献，不是新算法。
- 需在 related work 里逐项对比 C-GenReg、GRIP、ReFineR、DepthI2P、PointVGGT、Utonia、ZeroReg/DINOReg；查新结论为 **PROCEED WITH CAUTION**：方向有依据，但 Utonia 在 I2P 的直接证据为零，必须先做小试。

## 模型流程图

Idea 1 的实际推理流程见 [`figures/xmodal_utonia_20261204.png`](figures/xmodal_utonia_20261204.png)。图中会标出：源 RGB → DA3 深度 → 源伪点云；目标点云；两侧同一冻结 Utonia；图像扩散特征；PCA/拼接；互选/剪枝/求解；A/B/C 三臂。

## 缓存诊断：几何分支是不是瓶颈（已完成，2026-12-04）

按 GPT 一审建议，在现有 24 对缓存上比较五种代价，全部走原互选 → τ=0.3 剪枝 → 同一 RANSAC/PnP：

| 臂 | 含义 | 成功 |
|---|---|---:|
| IMG | 只用图像扩散特征 | 2/24 |
| GEO | 只用 FCGF 几何特征 | 2/24 |
| FUSE | 当前 0.5/0.5 融合 | 4/24 |
| IGEO | 理想几何（GT 标签构造代价，诊断用） | **19/24** |
| IIMG | 图像 + 理想几何 | 10/24 |

分库：3DMatch IMG 0 / GEO 1 / FUSE 0 / IGEO 10 / IIMG 4；ScanNet IMG 2 / GEO 1 / FUSE 4 / IGEO 9 / IIMG 6。平均互选边数：IMG 103、GEO 149、FUSE 138、IGEO 131、IIMG 115。

读法：

1. **下游能用好几何**：理想几何 19/24，说明互选/剪枝/求解不是死路；当前 GEO 只有 2/24，几何分支是主要限制。
2. 图像-only 2/24、融合 4/24：图像分支单独很弱，融合只带来很小互补；IIMG 10 < IGEO 19，说明图像代价会稀释理想几何。
3. **这不是 Utonia 一定有效的证明**：IGEO 是 GT 标签构造的诊断，不是可部署上界；真值来自源深度反投影，仍有误差；24 对全是池缺失，没有原成功样本/KITTI。
4. 但它把研究动机从“混合描述子分不开”收紧为“几何分支是限制、理想几何能穿过原后处理”；下一步做 Utonia 24 对小试是合理的，不需要再回到生成图。

## External Critical Review

外部评审两轮（codex / gpt-6-astra / max）。最终判定 **PROCEED WITH CAUTION**：允许按修正协议进入 Utonia 24 对探索小试；不认可“每库 +20 对”的绝对门槛，不放行全量。逐轮回执如下。

### 一审（2026-12-04，codex / gpt-6-astra / max）

- 线程：`01a23f7f-8914-71f0-88c1-6b6504635a2d`
- 判定：**PROCEED WITH CAUTION——允许 Phase 0 环境/权重验收；不允许按现版 A/B/C 直接进 24 对小试。**
- 主要修正：
  1. 伪 RGB 止损结论成立；但不能说损失全部来自“几何结构被改坏”，纹理/亮度/边界/匹配器分布未拆开。
  2. RoMa 59/60 是历史小样本；严格重调/确认/历史回归没有稳定成功率提升，不能当所有新方案门槛。
  3. FreeReg 本来两侧共用 FCGF；“共享 3D 空间”不是新增能力；0.546/0.660 是混合描述子 AUC，不是 FCGF 单独。
  4. “Utonia 只换目标侧”是不兼容特征空间，B 臂不能隔离“目标特征更好”；应改成 A 原基线 / B 只改输入适配 / C 适配后加 Utonia。
  5. 需要 random-init Utonia、同维 FCGF、颜色/法向、几何/图像/融合对照；固定尺度/采样/回填。
  6. 24 对全是室内池缺失，缺原成功样本/KITTI；+20/库在 12 对上不可能；AUC 门槛互相冲突。
  7. 隔离目录/模型图/冒烟闭环/实验树/结果文件/外部回执均未闭合。
- 最便宜下一步：**现有 24 对缓存上比较图像-only、FCGF-only、融合、图像+理想几何、理想几何**，先确认几何分支是否该换、理想几何能否穿过原剪枝/求解；再决定是否投入 Utonia。

### 二审（2026-12-04，同一线程 reply）

- 判定：**PROCEED WITH CAUTION——允许按修正协议做 Utonia 24 对探索小试；不认可“每库 +20 对”门槛，不放行全量。**
- IGEO 19/24 足以支持“正确几何进入后处理能救回大量失败”，但没有证明 FCGF 是唯一原因，也没证明 Utonia 能找到。
- 更相关的比较是 **IIMG 10/24 vs FUSE 4/24**：图像分支或两路代价尺度可能压低几何收益；先核对标签是否被源预测深度污染，以及两路代价是否同量纲。
- 主判断改为：同求解预算下逐库救回/弄丢/重复稳定性；AUC ≥0.60 且 +0.05 只作辅助；加入少量原成功样本 + KITTI 回归；先做冻结模型保存/独立重载/推理一致性。
- 0.431 秒只证明单次前向，三倍速度要算两侧 + 完整流程。

### 本次回应

- 已按修正重写 A/B/C 与门槛；已补 random-init/同维/颜色法向对照；已建 `experiments/freereg_utonia/` 隔离目录；模型图补目标深度扩散路径/采样回填说明。
- 已完成 24 对缓存诊断（`experiments/freereg_utonia/cache_geometry_diag.py`）：IMG 2、GEO 2、FUSE 4、IGEO 19、IIMG 10；几何分支是限制。Utonia tiny 已在真实 28.3 万点点云上跑通（0.431 秒，四级 486 维）；24 对与 60 对小试均已完成并阴性。
- 仍未关闭：Utonia 24 对小试、Utonia 预训练数据与 ScanNet/SemanticKITTI 重叠核对、三库六项指标/速度。

## 风险与停止条件

| 风险 | 触发信号 | 停止/降级 |
|---|---|---|
| Utonia 环境装不上 | 已部分排除：`return-unicorrn` 可用；若正式接入失败 | 换 `utonia_tiny` 或 LitePT/PTv3；仍失败则只做 FCGF+全局检索 |
| 权重下载失败 | HuggingFace 不可达 | 按提示让用户下载 `Pointcept/Utonia`；不静默换模型 |
| 速度超 3× | Utonia tiny 仍 >3× FreeReg | 降采样/只换目标侧；仍超则停 |
| AUC 不升 | 小试 AUC ≤0.6 或比 FCGF 低 | 停 Idea 1，试 Idea 2 或回退 |
| 池上界不升 | +<20 对 | 停，说明特征不是瓶颈 |
| 颜色/法向缺失导致退化 | 无 color/normal 时特征明显变差 | 用渲染法向/常量色，做消融；仍差则停 |
| 伪 RGB 重复 | 又回到生成图直接匹配 | 直接引用既有 38/52 阴性，不重复 |

## Refined Proposal

- 提案：`refine-logs/FINAL_PROPOSAL.md`（Idea 1：Utonia 共享编码器）
- 计划：`refine-logs/EXPERIMENT_PLAN.md`
- 追踪：`refine-logs/EXPERIMENT_TRACKER.md`

## Next Steps

- [x] 下载 `utonia_tiny.pth`（36MB 到 `Utonia/ckpt/`），用 `return-unicorrn` 跑真实点云前向冒烟（0.431 秒/28.3 万点）
- [x] 24 对 AUC/top-1/位姿小试（A/C + 随机初始化/同维投影/无色/PCA 对照）：**阴性，未过门槛**
- [ ] 不建 `experiments/freereg_utonia/` 正式实现；不跑全量（P1 未过门槛，P2 起取消）
- [ ] 若继续“换几何描述子”，只剩训练适配器或 `utonia_small` 容量检查；按当前差距翻盘概率低
- [ ] 转向目标表示/训练路线；不再回到生成图直接匹配

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** PASS

All required stage records, review receipts, artifacts, and report sections are present.
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
