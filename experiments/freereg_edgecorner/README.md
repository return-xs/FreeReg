# freereg_edgecorner — E0c 结构边网络 + 边交点角点 2×2

- 方案：`idea-stage/IDEA_REPORT_20261215_edge_intersection.md`（v3.1 → v3.2）
- 预注册：`idea-stage/PREREG_EDGECORNER_20261215.md`
- 流程图（写码前）：`idea-stage/figures/e0c_edge_intersection_pipeline.png`
- 主脚本：`e0c_edge_corner_2x2.py`（v2 修复版；点 Kabsch 中心化、B/C/I 边清理、原始角点路封存）
- 独立评测（GT 只在这里）：`e0c_eval.py`
- 评测审计：`baseline_identity_check.py` → `output/freereg_edgecorner/identity_baseline.json`
- 结果：`output/freereg_edgecorner/e0c_sealed_runs_v2.json`、`e0c_eval_v2.json`
- 可视化：`idea-stage/e0c_edge_corner_flow.ipynb`（由 `idea-stage/figures/build_e0c_notebook.py` 生成）
- 复现：
  `python experiments/freereg_edgecorner/e0c_edge_corner_2x2.py --indices 1,2,3,4,5,6,7,8 --seeds 0,1,2 --out e0c_sealed_runs_v2.json`
  `python experiments/freereg_edgecorner/e0c_eval.py --sealed e0c_sealed_runs_v2.json --out e0c_eval_v2.json`
- 注意：v0/v1 有 bug，已被 v2 取代；历史 E0b 数字受未中心化点 Kabsch + 相邻帧 split 饱和污染，见 `idea-stage/EVAL_AUDIT_20261215.md`。

## 完整流程可视化（pair1）

- `idea-stage/e0c_full_pipeline_pair1.ipynb`（由 `idea-stage/figures/build_full_pipeline_notebook.py` 生成并执行；样式对齐 `idea-stage/pilots/pipeline_flow.ipynb`）：
  两侧成图（源 RGB/DA3/法向/平面标签 + 目标点云原生相机平面）→ 平面拟合 → C/B/I 结构边 → 边交点角点 → 候选/二阶匹配 + 尺度分布 → 对应 ConnectionPatch 连线 → raw/GT 位姿对照 `[eval only]`。
- 尺度分布：`idea-stage/figures/e0c_full_pair1_scale_hist.png`（候选结构对应距离比加权直方图，pair1 众数≈1.03，中位≈1.01）。
- 面板 PNG：`e0c_full_pair1_stage{1,2_edges,3_corners,4_scale,5_corr,6_pose}.png`。

## 2026-12-15 更新：深度图为主 + 法向图配合的边提取
- 新模块 `depth_edges.py`：`clean_depth`（孔洞 inpaint + 中值）→ `depth_discontinuity`（主通道 B）→ 深度平面标签边界（C/B）→ `coarse_candidates` 25px 法向转角（辅助/置信）→ 骨架/剪枝/3D 有限段 → `edge_corners_depth`（深度网格投影交点）。
- `idea-stage/e0c_full_pipeline_pair1.ipynb` Stage ①②③ 已切换为新 depth-first 通道；Stage ④+ 仍为旧 pilot 接口说明（不做新实验）。
- 新最终方案（未执行）：`idea-stage/IDEA_REPORT_20261215_bidirectional_edge.md`，图：`idea-stage/figures/e0c_biedge_pipeline.png`。
- 最终方向方案 v2：`idea-stage/FINAL_PROPOSAL_20261215_bidirectional_edge.md`（双向跨模态边提取 + 原始证据祖先去重合并；未执行）。
