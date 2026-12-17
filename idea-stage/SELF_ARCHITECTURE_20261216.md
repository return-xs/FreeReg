# 自建 Training-Free 结构配准架构（2026-12-16，无 FreeReg 分支）

## 研究动机

用户明确要求：**不要使用 FreeReg 分支（FreeReg baseline/A 臂/缓存对应/特征），要一条我们自己搭建的架构**。
此前跨模态 v1.1 的 H 仍来自缓存 FreeReg correspondences 的 A 臂 PnP；虽然修正了标定不一致，但方法依赖 FreeReg 分支，不符合“自建架构”。本轮将姿态/尺度来源替换为自建结构匹配模块，形成一条端到端自有管线：

```
source RGB + GPT key-edge list + SAM3 + DA3 depth
        └─→ source 3D 结构角点
target raw sparse depth
        └─→ 自建两层平面重建深度 + B/C/P 边 + J 角点
source corners + target corners
        └─→ 自建兼容图 + 多峰尺度 + RANSAC/Umeyama 全局位姿尺度假设 T (self_pose.py)
假设 T
        └─→ T→S / R→T 跨模态边验证/过滤/重建（不依赖任何 FreeReg 分支）
```

流程图：`idea-stage/figures/self_architecture_pipeline.png`（脚本 `idea-stage/figures/draw_self_architecture_pipeline.py`）。

## 各模块职责（全部自建/无 FreeReg）

| 模块 | 文件 | 作用 | 是否用 FreeReg |
|---|---|---|---|
| Source 结构提取 | `experiments/freereg_biedge/self_pose.py::source_corners_from_sam3` | SAM3 masks + GPT 关键边缘词表 + DA3 深度 → source 3D 多边形角点（table/chair/whiteboard/computer desk/monitor/bottle） | 否 |
| Target 深度结构 | `experiments/freereg_biedge/depth_plane_target.py` + `edge_depth_v2.py` | raw sparse depth → near/background 平面重建 → D_rec/B/C/P 边 + J + provenance | 否 |
| 自建尺度/位姿 | `experiments/freereg_biedge/self_pose.py` + `global_scale_pose.py` | 角点兼容图、归一化距离/角度不变量 → 多峰尺度分布 → RANSAC 三元组 + Umeyama 相似变换假设 T=sR x+t | 否 |
| 跨模态分支 | `experiments/freereg_biedge/cross_modal_loop.py` | T→S 验证 source 轮廓（target skeleton+深度一致性+r_loc）；R→T 投影 source prior、source-aware 合并、深度 hybrid、边过滤与 J 重建 | 否 |
| 运行/评测 | `experiments/freereg_biedge/run_cross_modal_loop.py` | 串起上述自建管线，保存消融/结果；GT 仅离线诊断 | 否 |

已从 `cross_modal_loop.py` 删除 `get_A_arm_pose` 及 `full_cache_roma_scannet.pkl`/`freereg_fuse2match`/`freereg_pnp_hier` 依赖。当前方法路径不读取 FreeReg 特征、权重、缓存对应或 A 臂位姿；`baseline_fixes.load_camera_intrinsics` 仅用于读取数据自身内参。

## pair1 自建架构首轮结果（条件原型，GT 仅离线诊断）

- 自建 pose：source SAM3 角点 32 个，target 深度平面角点 47 个；尺度分布峰值 center≈0.878；生成 6+ 全局假设；首位假设（inlier=11）：
  - s≈0.989（source→target 相似变换）
  - 离线诊断相对 GT：**RRE≈5.95°, RTE≈0.20m**
  - pose 求解耗时 **≈4.95s**（Python 兼容图/多峰/RANSAC，未优化）
- 对比已弃用的 FreeReg A 臂（3.90°/0.144m/0.33s）：自建 pose 精度略低、耗时更高；但方法完全自建、无外部分支依赖。
- 跨模态 loop（自变量替换为自建 T）：
  - B0 单侧 target：111 边 (B38/C56/P17) / 47 角点
  - B1 固定背景 hybrid：75 边 (B22/C44/P9)
  - B2 hybrid+source merge 无过滤：144 边
  - B3 完整自建跨模态：**76 边 (B20/C33/P23) / 35 角点**
  - 深度数值变化仍全部来自 B1 固定背景替换（离线 <=5cm .852→.880，<=10cm .925→.932）；source prior 当前只影响边筛选/合并。
  - T→S 状态：table/chair 为 geometry_supported_depth_conflict；whiteboard/computer desk/monitor geometry_supported；bottle not_visible_in_target。
- 已知问题（诚实）：
  1. 自建 pose 误差（~6°/0.2m）使 source prior 边界投影存在数像素错位，最终边 76 条中仍有误支持/杂线（比 A 臂的 55 条多）；
  2. 目标 skeleton 里仍有背景平面碎片，whiteboard 自建 pose 下 support 偏高可能是错位碰巧贴到杂线，需把 T→S 验证细化为 edge-segment 级 + 位姿协方差带宽；
  3. 需要多假设验证/精化（score ≥ K hypotheses，用未参与拟合的 target/source 观测块验收），以及多 pair 预注册消融；
  4. 未实现严格空间块留出、尺度 K 变化/KITTI、全流程 FPS 与最终 IR/IN/FMR/RR/RRE/RTE 评测。

## 下一步（按优先级）

1. **自建 pose 精化/选择**：用我们自己的平面/边段/角点对应（非 FreeReg）对 top-K 假设做分层验证与精化（方向/平面/深度一致性），降低 6°/0.2m 误差并压缩 4.95s 耗时（向量化 compat/RANSAC）。
2. **让 T→S 真正反馈**：将验证从整 mask 降到边段级，按 T 的位姿协方差自适应带宽；whiteboard 等 source-only 边保留为独立假设不参与 target 独立投票。
3. **让 source 真正修改 target 深度**：目前 source 不改深度数值；下一步用 source 提出候选平面/边界修改（如近层区域边界修正），以未参与修改的 target 原始观测块验收。
4. **多 pair 评测**：dev/test scene-level split，比较自建完整架构/仅基线/各模块消融的 structure 指标 + IR/IN/FMR/RR/RRE/RTE/FPS，失败计入统计。
