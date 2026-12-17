# 实例分割探针（pair1 RGB，2026-12-15）

## 动机
用户指出手画的“目标真值图”不准确，无法据此优化；尝试用 training-free 预训练实例分割给出数据驱动的对象外轮廓/角点，并检查与当前 depth-first 结构边的差距。

## 实现
- 模型：torchvision `maskrcnn_resnet50_fpn`（COCO 预训练，仅推理，不训练）。权重下载到 `output/weights/torch/`（未写入系统盘）。
- 备注：曾尝试本地 SAM ViT-H（`/home/data/lhy/Code/grounded-sam/...`），被 auto mode 以“外部 repo/checkpoint 未获用户点名”拦截，未执行；改用已安装 torchvision 的 COCO 预训练 Mask R-CNN。
- 代码：`experiments/freereg_biedge/instance_seg_probe.py`、`instance_seg_analyze.py`
- 输出：`output/freereg_biedge/maskrcnn_pair1/{maskrcnn_masks.npz,maskrcnn_meta.json,instance_analysis.json}`
- Notebook：`idea-stage/instance_seg_probe.ipynb`
- 图：`idea-stage/figures/instance_seg_pair1_overview.png`、`instance_seg_pair1_target.png`、`instance_seg_pair1_vs_depth.png`
- 流程图（写码前）：`idea-stage/figures/instance_seg_probe_pipeline.png`

## pair1 结果
- 推理 0.61s/图（RTX 4090），检测 8 个实例；去重包含关系后保留主要实例：chair(1.00)、bottle(0.97)、tv/monitor(0.97)、keyboard(0.96)、mouse(0.90)、dining table(0.83)、whiteboard(被标 tv 0.71)。
- 多边形简化（RDP ε≈1.2% 周长）顶点数：chair 7、bottle 7、monitor 5、keyboard 8、mouse 8、table 5、whiteboard 4。
- 与当前 depth-first 骨架重合度：实例边界距当前骨架 ≤5px 仅 38.9%；当前骨架距实例边界 ≤5px 仅 23.3%；落在实例内且距实例边界 ≤5px 的骨架 46.5%。
- 局限：COCO 类别不可靠（whiteboard→tv，laptop 与 tv 重叠）；target 无色点云不能直接跑 RGB 实例分割；实例分割只提供对象外轮廓 B 与 object-level 候选角点，不提供 C 折棱（墙面交线/桌面折线/屏幕边框内折）；推理 0.6s 占 FPS 预算。
- 下一步建议：source 侧用实例轮廓作为 B 候选（替代/补充平面标签 P 链路），C 由深度法向 dihedral 单独生成，交点为角点；target 侧用几何/跨模态投影候选 + raw sparse 点云验证，不能直接使用 source RGB 实例分割。


## 后续：SAM3（用户指定）
之后用户指定 `FreeReg/research/sam3`，已在 `return-unicorrn` 环境运行 SAM3 instances（见 `idea-stage/SAM3_PROBE_20261215.md`），并用 SAM3 真实 mask 轮廓 + major polygon 顶点重绘目标图覆盖 `idea-stage/figures/key_structure_edge_target.png`。SAM3 与 depth skeleton 的重合度更高（边界 62.4% vs 38.9%），且正确分出两个 whiteboard / desk / table。
