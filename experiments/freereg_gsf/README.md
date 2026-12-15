# freereg_gsf：Glance–Sweep–Fixate（pilot 阶段，已判 ABANDON）

日期：2026-12-06。状态：**当前实现 ABANDON，不进入全量**。

## 模型流程（推理，无训练）

见 `idea-stage/figures/gsf_pipeline_20261206.png`。文字版：

```
源 RGB ──► 冻结单目深度 D_s
目标点云 ──► 结构提取（主地面法向 → 重力轴 g）
        │
        ├─► Glance：可配准性（纯结构版已阴性）
        ├─► Sweep：绕 g 粗扫偏航；每视角 [R|0] 渲染 → 深度尺度 + 2D 相关估平移 → 支持度
        ├─► Early stop（未启用/未验证）
        ├─► Fixate：top-K 无梯度模式搜索（3 旋转 + 3 平移）
        ├─► Select：支持度 ≥0.95×max，按裁剪误差 tie-break
        └─► Abstain：支持度低于阈值（未验证）
```

## 结果（证据边界）

- 4 对 positive：4/4 RR，但 **identity 也 4/4 且平移更小** → 零基线。
- 16 对池缺失：最终 2/16（12.5%），top-6 3/16（18.75%），3DMatch 0/8。
- 可配准性 4 正 + 4 负：AUC≈0.56。
- oracle：GT 旋转 + 估计平移 1/8；GT 旋转 + GT 平移 4/8 final、6/8 top-6。
- 外部评审：gpt-6-astra(max)，thread `01a24ba2-d275-7be2-b365-de07df982b2d`，**ABANDON**。

## 代码

- `pose_sweep_pilot.py`：GSF 最小闭环（Sweep + Fixate + Select + oracle 开关）。
- `plane_pose_pilot.py`：平面平移 oracle 诊断（阴性/脆弱）。
- `registrability_pilot.py`：可配准性正负诊断（AUC≈0.56）。
- `pipeline/`：FreeReg 完整 pipeline 快照，供后续实现参考。

## 不做什么

- 不把本目录当作已验证方法；不进入全量/KITTI。
- 若继续，只做两个 1–2 天小修：平移初始化（`gravity` 臂 1/8→≥4/8）、评分排序（`both` 臂 4/8→≥6/8）；都过才复测 16 对。
