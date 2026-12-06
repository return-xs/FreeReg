---
type: idea
node_id: idea:freereg-render-verify
title: "FreeReg 末端：免训练深度渲染一致性位姿假设验证"
stage: implemented
outcome: weak-positive
added: 2026-12-01T18:30:00Z
based_on: ["idea:freereg-matchanything-fusion", "paper:huang2026_depthi2p_generalized", "paper:anon2024_mafree_i2p"]
target_gaps: []
tags: ["freereg", "verification", "render-and-compare", "training-free", "inconclusive", "consensus"]
---

# FreeReg 末端：免训练深度渲染一致性位姿假设验证

**stage:** `implemented` · **outcome:** `inconclusive`

## Thesis
FreeReg 的失败多来自“自洽的错误对应选出了错误位姿”。用目标实测点云按候选位姿渲染回源相机、与源单目深度做稠密比较，可在不依赖对应的情况下给候选位姿排序，替换“单次 RANSAC 直接输出”的末端。

## Evidence
- 正式实现 `freereg_renderverify/`，冻结评分（网格 1/2、分块 4×4、不用可见性掩码、违反权重 0）。
- 评审修正：稀疏分方向取反（21/20/31→27/22/38）；融合回退与同源种子重复计票（调参 28→27）；缺失分支计入分母；诊断与正式评分配置对齐；删除未实现的双向渲染；z-buffer 改 `np.minimum.at`。
- 修正后（6 组边 + 组合分）：调参 27/28、确认 24/24、参考 44/44；五路 28/24/42；FreeReg 27/24/41。
- 路线 A（τ=0.2 补路）只救回历史集的 `scene0457`，同时在调参集 `scene0334` 引入误选；路线 B（跨来源共识）救回 `scene0231`，但独立集无净增。
- 选择→保存→加载→评测闭环 `verify_selection.py` 复算一致。
- 同候选池上纯渲染 27/24/43，稀疏内点 27/22/38、统一并集边 26/23/38；纯渲染成功数不低于两者，调参集打平。

## Key risks
- **DepthI2P（TMM 2026）与 InLoc 等重渲染位姿验证是直接相关工作**；不能宣称首次，只能定位为固定预算下的工程改进。
- 已做同候选池对照：稀疏选择 27/28、22/24、38/44，最终配置 27/28、24/24、44/44；独立集成功数不变，参考集 +3 来自历史数据。
- 覆盖率受分辨率影响（640×480 目标 vs 1296×968 源，上限约 24.5%）；目标点云含补全深度；遮挡与尺度需处理。
- 统计证据弱：参考集 3/44 改善、0 退化，但参考集非独立；调参集一增一损打平，确认集到顶；独立数据只有 ScanNet tune/holdout。

## What would change the decision
同候选池上，改进深度评分稳定优于稀疏评分；新测试集上成功率净增且不丢对；端到端 ≤ FreeReg 3 倍。

## Connections
`idea:freereg-matchanything-fusion` · `paper:huang2026_depthi2p_generalized` · `paper:anon2024_mafree_i2p` · `paper:haitman2026_cgenreg_trainingfree_point`
