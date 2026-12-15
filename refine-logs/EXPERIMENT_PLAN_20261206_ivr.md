# EXPERIMENT PLAN（2026-12-06）：IVR 实例-顶点免训练 I2P

> 对应提案：`refine-logs/FINAL_PROPOSAL_20261206_ivr.md`
> 状态：方案 + P1/P2 两个 7Scenes 小 pilot；未实现完整方法、未跑 3DMatch/ScanNet/KITTI。
> 前序：GSF 已 ABANDON；IVR 换证据（实例/顶点），不换搜索。

## 0. 预声明

- 先跑 D1/D2；D2 是生死线，未过不做 D3。
- 所有门槛跑前写定；不看结果改样本/门槛。
- 真值只用于诊断/评测；正式方法不看真值。
- 颜色/无色分开报；禁止用查询图像 + 真值位姿给目标点云上色。
- 7Scenes 正对：`matchable_20261021/matchable_pair_7scenes_{val,test}.pkl`；负对：同名 `_excluded.csv` + 原始 `metadata/*-full.pkl` 中未保留的低重叠/不可配准对。

## 1. 资产

| 资产 | 路径/说明 |
|---|---|
| 7Scenes 数据 | `/home/data/return/paper_exam/datasets/7Scenes/data/<scene>/<seq>/{color,depth,cloud,pose}` |
| 内参 | `datasets/7Scenes/data/<scene>/camera-intrinsics.txt`（585/320/240） |
| 正对元数据 | `UniCorrn/research/curated_eval/metadata/matchable_20261021/matchable_pair_7scenes_{val,test}.pkl` |
| 负对元数据 | 同名 `_excluded.csv`；原始 `datasets/7Scenes/metadata/test-full.pkl` |
| 已有 pilot | `idea-stage/pilots/instance_vertex_pilot.py`（P1）、`vertex_pnp_pilot.py`（P2） |
| 图像分割 | SAM ViT-B（待装/下载）或 DINOv2 特征聚类（权重 `UniCorrn/pretrained_models/dinov2_vitl14_pretrain.pth`） |
| 3D 实例 | Open3D 平面/DBSCAN/超体素；语义可用冻结 3D 模型或多视渲染 + 2D VLM |

## 1.5 D0：必要条件检查（先做，Codex 协议）

- 12 对：heads/stairs/pumpkin 各 2 保留 + 2 剔除；两个重叠率范围；排除已有 pilot 共享资源；预封 12 对复查。
- 0–15min 冻结名单/参数；15–65min 图像/无色点云分开打乱，独立标实例和真实物理角点/固定接缝点；65–90min 锁定候选后评分程序才读真值，每对最多 8 个真实点；90–120min 同类实例整组交换、角点循环错位、随机坐标系对照。
- 门槛：6 个确认可配准正例中至少 5 个能提供 6 个共同物理点，且给定正确关联至少 5 个达到 5°/10cm；否则停止顶点主路线；4/6 只允许封存复查。
- 元数据：`matchable_20261021` 是抽样来源，不是准确正负标签；保留样本没有全部逐对人工确认。
- 泄漏：自动推理只读图像/无色坐标/内参；不读真值位姿/可见性/投影裁剪/真值实例对应；真值分支标“上界”；失败/弃配留在分母。

## 2. D1：实例/顶点可观测性（改进版）

- **样本**：7 正（每场景 1，overlap≥0.5）+ 4 负（`_excluded.csv`）；后续扩 12+12。
- **图像侧**：SAM 自动 mask（或 DINO 聚类）；每个 mask 取面积、bbox、轮廓角点、线段交点、椭圆边。
- **点云侧**：去地面/墙 → DBSCAN/超体素；每个实例取 3D bbox、平面交线、圆柱边。
- **配准**：用 GT 位姿把 3D 实例投影到图像；对每个 3D 实例，找图像 mask 的 IoU/包含关系；统计：
  - 正/负对的可匹配实例数（IoU≥0.3 且语义/形状一致）；
  - 每个实例的可见顶点数（3D 顶点投影在 mask 内且 2D 有角点/交点）；
  - 图像侧自动 mask 与投影区域的 IoU。
- **门槛**：正对平均 ≥3 个可匹配实例、≥12 个可见顶点；负对 ≤1 个 / ≤4 个。未过 → 实例分割/顶点定义要改。
- **注意**：这一步用 GT 位姿只做诊断；正式方法不能看 GT。

## 3. D2：实例匹配 recall（生死线）

- **样本**：7Scenes 正对 12 个（每场景 1–2）；3DMatch/ScanNet 各 4（若实例数据可得）。
- **Oracle 对应**：用 GT 位姿把 3D 实例投影到图像，按 IoU/中心距离建立实例对应。
- **自动匹配**：用图像实例描述子（CLIP/DINO + 形状）与点云实例描述子（几何 + 语义/渲染嵌入）做匹配；可选布局图。
- **指标**：recall@1/@3（正确实例是否在前 3）；匹配内点率；布局图 vs 单实例。
- **门槛**：recall@3 ≥60%；布局图相对单实例 ≥+10%；否则改描述子/布局。
- **泄漏防护**：描述子不得使用 GT 位姿/实例标签；颜色/无色分开。

## 4. D3：自动顶点对应 + PnP

- **样本**：D2 过的正对（目标 12 个）。
- **顶点**：图像 mask 轮廓角点/线交点/椭圆边；点云 3D bbox 角/平面交线/圆柱边；按可见性筛选。
- **对应**：匹配实例内枚举 ≤8 个顶点组合；PnP-RANSAC（EPnP，4px）；重投影/布局验证。
- **指标**：RR（20°/0.5m）、RRE/RTE、顶点内点率、候选数、耗时。
- **门槛**：6–8 个候选、内点率 ≥70%、RR ≥80%；否则改顶点定义/对应策略。
- **上界对照**：oracle 实例（D2 GT 对应）+ 自动顶点；oracle 顶点（P2）+ 自动实例；两者分离瓶颈。

## 5. D4：可配准性

- **样本**：7 正 + 4 负（先），扩 12+12；负对含“结构相似但不同场景/不可配准”。
- **分数**：匹配实例数、可见顶点数、布局一致性、mask/重投影一致性。
- **指标**：AUC、风险—覆盖率、负对误接受（保留 ≥23/24 正对时 ≤25%）。
- **门槛**：AUC ≥0.8、负对误接受 ≤10%（或按风险—覆盖率门槛）；否则删掉门控主 claim。

## 6. D5：速度

- 分段计时：SAM/DINO、3D 实例、图匹配、顶点提取、PnP、验证。
- 门槛：单对 ≤3× FreeReg；GPU 批处理；报告每秒对数。

## 7. M1 小试（24–32 对）

- 7Scenes 正/负各 12；3DMatch/ScanNet 各 4；KITTI 4（先无色）。
- 对照：A=FreeReg；B=IVR-full；C=IVR 无布局图；D=IVR oracle 实例；E=IVR oracle 顶点；F=稠密描述子基线。
- 门槛：B 的 RR ≥ A 在 ≥2 库；7Scenes 正对 RR ≥80%；负对误接受 ≤10%；B 相对 C ≥+2 对；速度 ≤3×。未过即停。

## 8. M2 全量（仅在 M1 通过后）

- 3DMatch/ScanNet/KITTI 全量；IR/IN/FMR/RR/RRE/RTE；速度；同协议对照。
- 颜色/无色分开；负对/弃配曲线单列。

## 9. 运行顺序与预算

1. 装 SAM ViT-B / 准备 DINOv2（1–2 h）。
2. D1（7+4，CPU/GPU）→ 3. D2（12，GPU）→ 4. D3（12）→ 5. D4（12+12）→ 6. M1（24–32）。
- 单对 SAM + 3D 实例 + 图匹配 + PnP 目标 <10 s；3× FreeReg 约 68 s，有余量。
- 总 GPU 预算：D1–D4 ≤8 GPU·h；M1 另算。
- 先挑最空闲 GPU（`nvidia-smi`），不占 1 号卡（当前 100%）。

## 10. 不做

- 不训练任何任务专用网络/适配器。
- 不把 CNOS/OpenIns3D 原样搬来当贡献；不把“实例匹配”本身当主 claim。
- 不用查询图像 + 真值位姿给目标点云上色。
- 不在 D2 未过时做 D3/全量。
- 不把彩色结果说成无色方法的胜利。
