---
type: idea
node_id: idea:freereg-pnp-reprojection
title: "FreeReg 固定匹配边的二维—三维重投影求解"
stage: pilot
outcome: gate_failed
added: 2026-11-30T12:50:00Z
based_on: ["idea:freereg-scale-consistency-prune"]
target_gaps: []
tags: ["freereg", "training-free", "pose", "pnp", "pilot"]
---

# FreeReg 固定匹配边的二维—三维重投影求解

**stage:** `pilot`  ·  **outcome:** `gate_failed`

## Thesis
固定已接受候选（DA3 + 剪枝 τ=0.3）的匹配边，把末端从“源预测三维点 + 目标实测三维点”的带尺度拟合换成“源 RGB 像素 + 目标实测三维点”的稳健 PnP，检验源深度误差是否在位姿端造成剩余失败。

## Evidence
- 60 对、每臂重复执行 10 次；PnP 十次输出完全相同（OpenCV 4.3 内部固定随机源），不是十份独立抽样。
- 三维—三维 55/60，PnP 57/60；开发 30/32→30/32，净增两对全部来自历史留出复用；RRE 5.22°→4.10°，RTE 0.385→0.280 m。
- 五个剩余失败对救回 3 个：9→10、19→20、44→45（各 10/10）；18→19、54→55 仍失败，换原匹配跑 PnP 也 0/10。
- 但 3DMatch 35→36 从 10/10 掉到 0/10，违反“原稳定成功保持 ≥8/10”的预声明闸门。
- 35→36 机制：匹配像素与真值投影的中位偏差 70 px；错误 PnP 位姿反而更贴合重投影目标；真值像素零噪声可恢复到 0.009°，1 px 噪声 10/10 成功。
- 严格重投影内点、三维/重投影残差选择器都无法区分“PnP 对但三维—三维错”和“三维—三维对但 PnP 错”。

## Key risks
- 20 像素阈值来自开发集，确认集是历史留出复用，不是新场景。
- 两种求解器各有胜负，且没有无真值仲裁规则；直接替换会丢失 35→36。

## What would change the decision
能事前识别 35→36 这类几何退化（平面主导、短基线、深度误差方向），或把 PnP 作为第二假设交给多帧/位姿图仲裁，并在未参与分析的新场景上确认无稳定成功损失。

## Connections
`idea:freereg-scale-consistency-prune` · `idea:freereg-depth-correction-rejected`
