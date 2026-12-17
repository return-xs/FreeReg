# SNAP 文本提示词实验（GPT 关键结构边缘词表 + 开放词表，pair1 target，2026-12-15）

## 动机
用户指出 SNAP 支持文本提示词；同场景配准下图像侧 GPT/SAM3 词表可复用于 SNAP。若 target raw 点云太稀疏，用 target `10.dense.depth.png` + `dpt_intrinsic` 反投影为 dense 点云再推理。

## 方法
- 环境：`return-unicorrn`（torch 2.7 + spconv/torch_cluster/open3d；SNAP_C.pth 仅推理）
- 点云：dense target depth 304k 像素反投影，voxel grid 0.02m → 38,730 points；附加 depth moment normals；
- 提示点：均匀 grid prompts 512 个（deterministic stride over sorted centered grid coords）；
- SNAP backbone 1.0s，512 prompts mask decoder 1.4s（~0.003s/prompt）；
- 文本词表：GPT 关键边缘 8 词（table, wall, whiteboard, chair, computer desk, monitor, floor, water bottle）+ 开放词表（desk/tv/keyboard/mouse/bottle/screen/chair backrest 等 26 词）；
- 文本匹配：CLIP ViT-B/32（open_clip openai 权重，本地 `output/weights/hf`）编码词表；与 SNAP mask text token 做 cosine；按 top-similarity + IoU 去重选择 mask；
- 脚本：`experiments/freereg_biedge/snap_text_grid_probe.py`、`snap_text_result.py`、`instance_seg_sam3_probe.py`
- 输出：`output/freereg_biedge/snap_text_grid_pair1/`
- 图：`idea-stage/figures/key_structure_edges_result.png`（source SAM3 + target SNAP/depth 合并结果）、`snap_text_target_edges.png`（target 侧结果）、`key_structure_edge_target.png`（source SAM3 目标图）
- Notebook：`idea-stage/key_structure_edges_result.ipynb`

## 结果
- SNAP 512 grid prompts → 512 masks（含大量重叠/碎片）；CLIP text-top 选择后去重保留 6-12 个 mask；
- 结构图：红色 = SNAP text mask 外轮廓（B 候选）；青色 = depth plane-label dihedral ≥8° 的 C 有限段（target 提取过滤后 10 段）；黄色 = SNAP mask 多边形主顶点 J；
- 关键结果：SNAP text-prompt masks 能覆盖部分桌面/显示器/椅背/墙面区域，但在无色 dense depth 点云上 mask 碎片化严重、语义匹配置信度低（text cosine ~0.18–0.30），CLIP 标签与 mask 语义常不一致；C 折棱依赖 depth dihedral 而非 SNAP。
- 思考：SNAP_C 的 text head 在 ScanNet 点云上有大量 RGB/法向输入训练；target 无色/法向噪声输入使 text token 退化（绝大多数 mask 与 wall/ceiling 高相似）。下一步应：
  1) 用 source SAM3 的 GPT 词表作为 **语义先验**，结合 depth 平面/法向与 raw sparse 点云验证来选 SNAP masks（而不是只靠 CLIP text cosine）；
  2) 对 SNAP masks 做更强 NMS/连通性/平面一致性过滤；
  3) 继续用 depth plane dihedral + raw target points 产生/校验 C 折棱，SNAP 主要补对象级 B。
- 部署注意：SNAP 权重 200MB，backbone+prompts 约 2.4s/pair（GPU），比 SAM3 图片侧 0.55s 更重；需要缓存 prompts/批量/轻量化后再谈 FPS。

---

# 追加：筛选稳定 SNAP masks + depth dihedral + raw 点云验证（2026-12-15）

## 稳定化流程
1. 对 512 个 grid-prompt SNAP mask，按 IoU≥0.5 建图、只保留 score≥0.3（423 个）→ connected components 聚类（19 个 cluster），cluster support = 产生相似 mask 的 prompt 数。
2. 稳定 filter：
   - support ≥ 3（prompt 共识）
   - 连通/紧凑：像素 mask closing+fill_holes 后 connected components ≤4 且 largest comp ≥0.85
   - 面积 500–60,000 px
   - 深度不连续边界证据：边界像素落在 depth jump 图上的比例 ≥0.15
   - raw 点云验证：边界 3D 点 5cm 内存在原始 raw target 点的比例 ≥0.5（额外记录 8 个角度 bin 的 raw boundary coverage）
3. 与 target depth plane-label dihedral ≥8° 的 C 折棱有限段（过滤长度/投影长度）和 mask 主顶点 J 合并。

## 结果（pair1 target）
- 19 clusters → **3 stable masks**：
  - mask 425：support 35, IoU 0.77, pix 14365, jump_bd 0.416, raw_bd_frac 0.943, raw_cov 1.0（显示器/桌面区域）
  - mask 449：support 6, IoU 0.411, pix 2601, jump_bd 0.732, raw_bd_frac 0.986, raw_cov 1.0（桌面/显示器下方区域）
  - mask 498：support 8, IoU 0.485, pix 8032, jump_bd 0.534, raw_bd_frac 0.957, raw_cov 1.0（桌子右侧区域）
- C 折棱有限段：10；主顶点角点：12
- 产出：
  - 合并图：`idea-stage/figures/key_structure_edges_result.png`
  - target 单体图：`idea-stage/figures/snap_stable_target_edges.png`
  - Notebook：`idea-stage/key_structure_edges_result.ipynb`
  - 数据：`output/freereg_biedge/snap_text_grid_pair1/{stable_result_arrays.npz,stable_selection.json}`
  - 脚本：`experiments/freereg_biedge/snap_stable_probe.py`

## 观察
- 稳定化后 mask 边界明显更干净，且三个稳定 mask 都同时满足 depth jump 与 raw 边界验证；但召回仍低（车/桌/白板大面未稳定分割），说明 colorless dense-depth 点云上 SNAP 语义/区域 proposal 仍偏保守且碎片化。
- 文本 CLIP 匹配目前仅用于候选排序，不能单独当语义真值；下一步可用 source SAM3 的 GPT 词表作为语义先验，通过粗位姿假设投影到 target 侧提示 SNAP，或改进 SNAP prompt 采样/去重。

---

# 追加：SNAP prompt 采样对比 + NMS + 回到点提示（2026-12-15）

## Prompt 采样 / NMS 对比（pair1 dense target depth，同 backbone/normals）
| 采样方式 | prompts | clusters | NMS 后 | stable | mask decoder 时间 |
|---|---:|---:|---:|---:|---:|
| mid（SNAP 自带 mid points 点提示） | 164 | 20 | 14 | 1 | 0.49s |
| grid512（均匀 grid 点） | 512 | 12 | 12 | 2 | 1.32s |
| fps512（FPS 512） | 512 | 19 | 10 | 1 | 1.32s |
| random512（随机 512） | 512 | 17 | 13 | 3 | 1.32s |
| interior512（远离深度边缘 512 点） | 512 | 7 | 6 | 2 | 1.32s |
| **planeseed（点提示：每个深度平面内部最远点，10 个）** | **10** | — | **4→NMS 3** | **3** | **0.08s** |

NMS：按 cluster support×IoU 排序，抑制 mask IoU>0.5 或 containment>0.7；几何/raw 验证与之前一致（compact、depth jump boundary≥0.15、raw boundary support≥0.5）。

## 采用：回到点提示方式（plane-interior point prompts）
- 在每个 dense depth 平面 label（`fit_planes_labels`）内取距离边界最远的像素（distance transform argmax）作为 3D 点提示，共 10 个 prompt（无需文本词表，不依赖 CLIP 语义）。
- SNAP backbone 1.09s + 10 点 prompts 0.08s，远快于 512 grid prompts 1.32s；stable 输出 3 个 mask（NMS 前 4 个，1 个嵌套被 NMS 删除）：
  - plane 3：pix 15060, IoU 0.72, jump_bd 0.45, raw_bd 0.93
  - plane 2：pix 12784, IoU 0.63, jump_bd 0.52, raw_bd 0.83
  - plane 1：pix 7700, IoU 0.45, jump_bd 0.57, raw_bd 0.95
- 结合 target depth plane-label dihedral C 有限段（10 条）+ mask 主顶点 J（16 个）。
- 新图：`idea-stage/figures/key_structure_edges_result.png`（更新 B 侧为 plane-seed 点提示结果）、`snap_pointprompt_target_edges.png`、`snap_prompt_sampling_compare.png`
- 脚本：`experiments/freereg_biedge/snap_prompt_nms_probe.py`、`snap_planeseed_probe.py`
- 数据：`output/freereg_biedge/snap_prompt_nms_pair1/`、`output/freereg_biedge/snap_planeseed_pair1/`

## 结论
- Uniform/grid/FPS 文本提示采样要 512 次 mask decoder，且稳定 mask 不多（1-3 个）；SNAP 自带 mid points 虽快但稳定 mask 仅 1 个；
- **depth-plane-interior 点提示**只用 10 个 prompt、0.08s，得到 3 个稳定 mask，是目前最优的 prompt 采样方式；也符合“prompt 采样效果不好就回到点提示”的策略；
- 文本词表/CILP 匹配在无色点云上不可靠，仅保留作离线语义先验；target 侧稳定 B 主要靠点提示+几何/raw 验证，C 仍靠 depth dihedral。

---

# 追加：用户反馈后回退深度图路线（2026-12-15）

用户指出 SNAP 结果仍漏掉明显椅背/木桌、反而圈出地面块，要求若点云太稀疏则从深度图入手。诊断确认上游 dense depth 前景被 raw far ghost 点污染（fill_in_fast 只填洞不修 raw valid ghost），因此 SNAP 点云侧路线暂停，改走深度图两层平面重建；本轮工作记录在 `idea-stage/DEPTH_PLANE_TARGET_20261215.md`，新图 `idea-stage/figures/depth_plane_target_edges.png`、`key_structure_edges_result_v2.png`。
