# EXPERIMENT TRACKER：Utonia 共享 3D 编码器（2026-12-04，已结项）

| 阶段 | 实验 | 状态 | 门槛 | 产物 |
|---|---|---|---|---|
| P0 | 下载 Utonia tiny + 环境冒烟 | **done（2026-12-04）** | 真实点云 0.431 秒、四级 486 维特征 | `Utonia/ckpt/utonia_tiny.pth` |
| P0 | 单点云前向冒烟（tiny） | done | 真实 28.3 万点 0.431 秒 | 本报告 |
| P0.5 | 缓存几何诊断（24 对） | done | IMG 2 / GEO 2 / FUSE 4 / IGEO 19 / IIMG 10 → 几何分支是限制 | `output/freereg_utonia/cache_diag_24.json` |
| P1 | Utonia 24 对 A/C + 对照诊断（评审修正版） | **done（2026-12-04）阴性** | C 逐库 recover 0 / lose 1（三次重复一致）、AUC 0.587 < A 0.744、0/24 → 不通过 | `output/freereg_utonia/pilot_24_corrected.json`、`refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md` |
| P1.5 | 60 对独立确认（C_fuse） | **done（2026-12-04）阴性** | C_fuse 27/60 vs A_fuse 30/60；逐次 recover [3,4,4] / lose [8,6,7] → 反向 | `output/freereg_utonia/pilot_60_confirm.json` |
| P2 | `experiments/freereg_utonia/` 实现 + 三库 smoke + 闭环 | **cancelled（P1 未过门槛）** | 不建正式实现 | — |
| P3 | 开发集 A/B/C | **cancelled（P1/P1.5 未过门槛）** | 池上界 +≥20；RR 不降 >5 | — |
| P4 | 全量六项指标 + 速度 | **cancelled（P1/P1.5 未过门槛）** | ≤3× FreeReg | — |

## 当前结论

- 伪 RGB 直接生成已由既有 60 对实验判死（生成图 + MA 38/60、融合 52/60；深度条件图 57/60；RoMa 单源 59/60）。本轮不重复。
- Utonia tiny 24 对零训练替换阴性（评审修正协议：独立掩码、四级 486 维、全零无色）：C AUC 0.587、top-1 3.3%、0/24；A AUC 0.744、top-1 10.3%、2/24；C 低于随机初始化（0.620）。逐库、三次重复都是 recover 0 / lose 1。
- 原融合 A_fuse AUC 0.820、top-1 14.9%、3/24；C_fuse（原图像分支+Utonia）AUC 0.736、top-1 9.9%、4/24；C_fuse 对 A_fuse 净增仅 1 对（recover [2,2,2] / lose [1,1,0]），逐库方向不一致且 AUC/top-1 更差。
- 60 对独立确认（每库 15 成功 + 15 失败，排除 24 对）：A 26/60、C 1/60、R 15/60、IMG 25/60、A_fuse 30/60、C_fuse 27/60；C_fuse 对 A_fuse 逐次 recover [3,4,4] / lose [8,6,7] → 24 对上的 +1 是噪声，C_fuse 也否定。
- 未建 `experiments/freereg_utonia/` 正式实现；P1 未过门槛，P2 起取消。B 臂没有跑：FCGF 源 + Utonia 目标不是同一特征空间，零训练下无定义。

## 停止记录

- 2026-12-04：Utonia tiny 24 对未过门槛（C 逐库 recover 0 / lose 1，三次重复一致；AUC 0.587 < A 0.744，且低于随机初始化 0.620；0/24 成功）；60 对确认 C_fuse 27/60 vs A_fuse 30/60，逐次 recover [3,4,4] / lose [8,6,7]。外部评审最终 **ABANDON**。停止正式实现与全量。结果见 `refine-logs/EXPERIMENT_RESULTS_20261204_utonia_pilot.md`。

## 2026-12-06 追加：跨来源支持项消融

| 阶段 | 实验 | 状态 | 门槛 | 产物 |
|---|---|---|---|---|
| S1 | 含支持（0.02） vs 删支持（0）等条件对照 | **done（2026-12-06）** | 各库成功数不变、配对 recover/lose=0/0、选择改变≤1 | `output/freereg_hybrid_weight/support_ablation.json`、`refine-logs/EXPERIMENT_RESULTS_20261206_support_ablation.md` |

- 结果：ScanNet 4187/4660、KITTI 338/342、3DMatch 1023/1210、KITTI-Odometry 305/324，A/B 完全相同；KITTI 仅 1 对选择改变，无成功↔失败转换。
- 决策：后续混合权重默认不含跨来源支持；`support_w=0.02` 保留历史复现入口。
