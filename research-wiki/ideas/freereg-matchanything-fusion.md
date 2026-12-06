---
type: idea
node_id: idea:freereg-matchanything-fusion
title: "FreeReg × MatchAnything 跨模态第二匹配源融合"
stage: pilot
outcome: positive
added: 2026-11-30T15:10:00Z
based_on: ["idea:freereg-pnp-reprojection", "paper:matchanything2026_crossmodal"]
target_gaps: []
tags: ["freereg", "matching", "cross-modal", "frozen-matcher", "positive"]
---

# FreeReg × MatchAnything 跨模态第二匹配源融合

**stage:** `pilot`  ·  **outcome:** `positive`

## Thesis
用冻结的 MatchAnything（EfficientLoFTR 版）在源 RGB 与 DA3 目标深度渲染图之间产生第二组对应，与 FreeReg 的 τ=0.3 剪枝边并集后做 PnP，补上 FreeReg 位置不准或缺失的匹配。

## Evidence
- 旧版内点率漏了真值位姿变换，已修正；“并集 IR 9–33%”作废。
- 单独 MatchAnything 开发 32 对：conf≥0.05 时 3DMatch 12/12、KITTI 8/8、ScanNet 12/12；修正 IR 95%/85%/90%。
- 目标深度必须用 DA3 深度渲染；传感器深度渲染时最好只有 9/12、6/8、5/12。
- 融合：FreeReg 剪枝边 + MatchAnything conf≥0.05、按目标像素去重、按置信度取前 500、**实测目标几何** → PnP；开发 32/32、历史留出 28/28，共 **60/60**；救回 35→36、18→19、54→55，无丢失；并集 IR 96/90/90% 与 90/93/96%。
- 阈值：20/10/5 px = 60/59/59（10/5 px 丢 13→18）；4 px 位姿筛后合计 59/60、IR 95–98%，暂不作主方案。
- 误差多数下降：开发 3DMatch 6.79°→3.25°、0.252→0.133 m；留出 ScanNet 2.34°→1.03°、0.098→0.032 m。
- 严格设置三臂（2026-12-01）：目标 RGB 并集 60/60；传感器渲染并集 56/60；ControlNet 生成图并集 52/60；ControlNet 深度条件图（不生成）并集 57/60；FreeReg+剪枝 57/60。生成图净丢 6 对、救 1 对。
- 层次 PnP（2026-12-01）：20→10→5 px 级联修复 13→18，目标 RGB 20/10/5 px 均 60/60；严格设置 57/60 不掉。
- 加权匹配级融合（2026-12-01）：跨源支持 + 置信度 + 源预算 + 加权 RANSAC；严格·深度条件图同池无权 57/60→完整加权 59/60（预算-only 仍 57），目标 RGB 60/60；位姿级仲裁严格 60/目标 RGB 59，判不稳定不采用。
- SC2（2026-12-01）：尺度校准 + 二阶 `S=(A@A)*A` + 评测深度内点率；本地二阶 55/60、ratio 0.20 打平 57；官方 SC2-PCR 位姿 53/60、top-K 53/60、内点集 54/60，均低于尺度剪枝 57/60。只否定“替换这套管道的筛选器”，不否定 SC2 原论文结果。
- RoMa（2026-12-01）：严格·深度条件图单源 59/60（固定 20 px，2.57°/0.211 m）、加权融合 59/60（2.20°/0.170 m）；目标 RGB 辅助参照单源 60/60（1.78°/0.119 m）；约 0.24 秒/对。
- 修复与独立重调（2026-12-01）：RoMa 原始置信度、支持感知权重预算 γ、加权 LM 精修、EfficientLoFTR 阈值入网格、基线同求解器。tune 28 对（ScanNet 7 新场景）：FreeReg 27/28，RoMa 融合 27/28（3.03°/0.120 m），ELoFTR 融合 27/28（3.36°/0.129 m）；holdout 24 对（6 新场景）：FreeReg 24/24（3.02°/0.114 m），RoMa 融合 24/24（2.67°/0.096 m），ELoFTR 融合 24/24（2.47°/0.093 m）。成功率与 FreeReg 持平，融合只带来精度收益；参考 44 对稳定 41/44（种子 2 可达 43/44 但不稳定）。
- 严格输入重调与确认（2026-12-01 晚，最终版）：修复 RoMa 原始置信度、零支持丢弃 MA 边、每级加权精修、基线同加权 RANSAC、γ=0 语义、冻结入口、目标帧不读 RGB。tune 28 对：FreeReg 27/28（3.96°/0.151 m）；RoMa 融合 28/27/27（3.09°/0.129 m）；ELoFTR 融合 27/28/26（3.37°/0.145 m）。holdout 24 对：FreeReg 24/24（3.35°/0.140 m）；RoMa 融合 24/24 三种子（2.68°/0.107 m）；ELoFTR 融合 24/24（3.19°/0.128 m）。参考 44 对：FreeReg 41/44；RoMa 融合 41/41/41、ELoFTR 41/41/40。成功率无稳定提升，精度收益稳定（RoMa 旋转 −20%、平移 −24%）。
- 未见场景验证（2026-12-01，44 对 / 11 场景，冻结配置）：FreeReg 41/44、RoMa 单源 39/44、RoMa 加权 39/44、EfficientLoFTR 单源 20/44、EfficientLoFTR 加权 43/44；共同成功 38 对上 RoMa 加权 3.09°/0.108 m 最低。RoMa 加权把 3 对 FreeReg 能解的 ScanNet 对弄坏，不能作唯一默认；KITTI 无未用序列。
- 有效性问题：FreeReg 用目标实测三维点、MA 用 DA3 预测三维点（此前）；严格设置与目标 RGB 设置必须分开；ScanNet 目标主点差约 8.6 px；cap/conf/支持半径为 60 对选参；历史留出复用；ControlNet 微调权重与 3DMatch/ScanNet 训练数据有重叠风险。

## Key risks
- 60/60 依赖目标 RGB 生成 DA3 深度；严格设置（只用目标点云、传感器渲染）只有 57/60；ScanNet 主点错位；cap/conf 为 60 对选参。
- cap/conf 在 60 对上选过，必须用新场景冻结确认。
- 历史留出已反复使用，不是新场景。

## What would change the decision
在新场景上保持“无库下降、平均成功数 +3 点”，且通过位姿内点筛/SC2/Fuse2Match 匹配级融合把内点率拉回可接受范围。

## Connections
`paper:matchanything2026_crossmodal` · `idea:freereg-pnp-reprojection` · `idea:freereg-scale-consistency-prune`
