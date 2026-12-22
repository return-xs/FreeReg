# SUN3D 双垃圾桶：结构边缘对照

**研究动机**：用已知 pair 展示 D1–D3 怎样从不同视角提取共同可见的几何结构，以及最终 V2 对目标结构边权的实际影响。不是新方法或精度评测。

输入为 `sun3d_gen/mit_76_studyroom/color_295.png` 和 `cloud_305.npy`。旧 hard7 manifest 对应第 0 条，历史 overlap 项 `0.5238`，源侧复用同一条目的 `idea-stage/pilots/da3_depth/0.npy`，内参读取原场景文件。两侧保留原生相机视角；不读取 GT、不运行 D4/D5。目标侧实际调用 `target_rendered_field.build_rendered_target_field`。前后保持同一旧 RENDER_TGT 渲染深度、D1–D3 与采样点：脚本断言渲染深度与旧 renderer 逐值一致；目标点、法向、切平面残差不变；V2 权重与从原生投影支撑独立计算的乘法调制逐值一致。

可见投影像素占 4.06%；投影点间距中位数 3.16 px，置信带宽 11.07 px。目标侧同 2,500 个点总边权 857.73 → 821.77（−4.2%），置信倍率中位数 0.990。主要差异在最右侧低支撑窄带，桶口和墙脚等主体结构仍然显眼。图展示的是相对密度下的降权，不是边分类、重定位、配准成功率或 D1–D3 独立增益。

[横向展示图](../output/freereg_coarsepose/sun3d_295_305_edges/structure_edges.png) · [目标侧差值](../output/freereg_coarsepose/sun3d_295_305_edges/target_weight_change.png) · [D1–D3 细节](../output/freereg_coarsepose/sun3d_295_305_edges/d1_d3_detail.png) · [嵌图 notebook](../output/freereg_coarsepose/sun3d_295_305_edges/SUN3D_295_305_edges.ipynb)

复现：在 `return-freereg` 环境中执行 `python -I idea-stage/figures/build_sun3d_295_305_edges.py`。MCP 方法口径复核：`gpt-6-astra` / `max`，`01a286e0-57dd-7052-b78d-01cb742da9e4`，仅讨论评分对照，不提供场景文件。
