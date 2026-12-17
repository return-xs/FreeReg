# SNAP 点云分割探针（pair1 target，2026-12-15）

## 动机
用户建议：图像侧已用 SAM3 + GPT“关键结构边缘”prompt + 开放词表；接下来解决深度图/点云侧关键结构边缘提取，候选方向之一是使用 `/home/data/return/paper_exam/SNAP`。若 raw 点云太稀疏，用 target dense 深度按深度相机内参 `dpt_intrinsic` 反投影成点云再跑。

## 环境与接口
- 代码：`/home/data/return/paper_exam/SNAP`，checkpoint `SNAP_C.pth`（200MB，预训练仅推理，不训练）
- 环境：`return-unicorrn`（Python 3.11, torch 2.7；有 spconv/torch_cluster/torch_scatter/open3d；缺 hdbscan/clip/pyvista，避免 python_demo 的 clip/pyvista 依赖，直接调用 `SNAP`/`DemoDatset` 模块）
- 关键：`DemoDatset(domain='Indoor', grid_size=0.02)` 做 CenterShift+GridSample；`run_input_encoder` + `run_backbone` 得到 `point_features` 与 `mid_points_features`；用 mid_points 坐标作 prompt 调 `run_mask_decoder`。
- 脚本：`experiments/freereg_biedge/snap_target_probe.py`
- 流程图（写码）：`idea-stage/figures/snap_target_probe_pipeline.png`

## 结果
### 1) raw sparse target point cloud（pair1 10.depth.png，11,312 pts）
- grid sampled 10,641 pts；mid points 120；backbone 1.17s（加载+前向）
- 24 prompts mask decoder 0.10s（约 0.004s/prompt）；kept(score≥0.35, IoU>0.8) 6 masks
### 2) dense target depth backprojection（10.dense.depth.png + Kt，304k pixels）
- grid sampled 38,730 pts；mid points 164；backbone 1.09s
- 全部 164 prompts 0.49s（约 0.003s/prompt）；score≥0.5 去重后 12 masks（面积 70–10,657 grid points）
- 可视化：`idea-stage/figures/snap_pair1_dense_masks_viz.png`
- 坐标映射：GridSample 前 CenterShift(apply_z=True) 减 `[ (xmin+xmax)/2, (ymin+ymax)/2, zmin ]`，映射回像素需加回 shift；已修正并验证 sampled coord 到原 dense 点的 NN 距离 ~2e-4m。

## 观察 / 局限
- SNAP 不是自动“segment everything”语义分割器，而是交互式点云分割；demo 的 Indoor 自动模式用 mid points 随机抽 80% 当 prompts，产出大量重叠/嵌套 mask（需要更强 NMS/聚类/de-duplication）。
- 164 prompts 只有约 12 个 mask 分数 ≥0.5；部分 mask 是左右墙/白板/桌等大区域，物体级/部件级分离不稳定；未得到 C 折棱（SNAP 只给点云区域 mask，不给几何折棱）。
- 运行速度很快：backbone ~1.1s、每 prompt ~3ms，有潜力做多点提示的 proposal 生成；但若要得到干净 target 结构边，需要：
  1) 用 depth plane labels/法向/raw 点采样更有效的 prompt 点（或从 source SAM3 mask 通过粗位姿假设投影作 prompt，进入 T→S 分支）；
  2) 对 SNAP masks 做 3D/2D NMS 与面积/形状过滤；
  3) mask 边界作为 B 候选，C 折棱仍由 depth/normal dihedral 产生，raw 点云验证 provenance。
- 目标侧是 training-free 要求下可用的预训练模型推理；需冻结模型与推理环境。

## 决策建议
- 不立刻进入两条跨模态分支（目标侧 B/C 候选还没验证）；也不无止境审核 P0。
- 先做 SNAP + 深度几何的 target 侧候选对比实验（dense 反投影 + 有效 prompt + NMS；SNAP mask 边界 vs plane dihedral C vs raw sparse 验证），关闭 P0 中影响 evidence/provenance 的关键接口问题；有稳定 target 边后再接两分支与 merge。
