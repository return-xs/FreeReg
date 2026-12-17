"""Build + execute instance segmentation probe notebook (pair1 RGB)."""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/instance_seg_probe.ipynb'
nb = nbf.v4.new_notebook(); cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# 实例分割尝试（pair1 RGB）

针对“目标图/真值不对”的问题，先做一个 training-free 实例分割探针：
- 模型：torchvision `maskrcnn_resnet50_fpn`（COCO 预训练权重，仅推理，不训练；1 张图 4090 上约 0.6s）
- 流程：RGB → 实例 mask/boxes/scores → 去重 → 外轮廓 → polygon 简化（RDP）→ 边界段 + 多边形角点
- 目的：看实例分割能提供什么结构边界/角点，和当前 depth-first 结构边差多远；**本方法不使用 GT**

注意：target 侧是**无色点云/深度**，不能直接跑 RGB 实例分割；这里实例分割只用于 source RGB 侧诊断/候选，target 侧仍要靠几何或跨模态分支。"""))

cells.append(nbf.v4.new_code_cell(r"""import json, sys, numpy as np, cv2
from pathlib import Path
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage as ndi
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
ROOT = Path('/home/data/return/paper_exam/FreeReg')
out = ROOT / 'output/freereg_biedge/maskrcnn_pair1'
meta_all = json.load(open(out / 'maskrcnn_meta.json'))
det = meta_all['detections']
masks_all = np.load(out / 'maskrcnn_masks.npz')['masks']
rgb = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
H, W = rgb.shape[:2]
print('model:', meta_all['model'], '| load %.2fs infer %.2fs | raw detections %d' % (
    meta_all['t_load_s'], meta_all['t_inf_s'], len(det)))

# drop low-score mask largely contained in a higher-score mask (duplicate proposal)
order = np.argsort([-d['score'] for d in det])
keep = []
for i in order:
    m = masks_all[i]
    if any((m & masks_all[j]).sum() / max(m.sum(), 1) > 0.5 for j in keep):
        continue
    keep.append(int(i))
keep = sorted(keep)
masks = masks_all[keep]; det = [det[i] for i in keep]
print('kept instances:', len(keep), [(d['name'], round(d['score'], 2)) for d in det])
"""))

cells.append(nbf.v4.new_code_cell(r"""# instance masks visualization + polygon/boundary extraction
palette = plt.cm.tab10(np.linspace(0, 1, 10))[:, :3]
ov = rgb.astype(float) / 255.0
boundary = np.zeros((H, W), bool)
polys = []
for i, (m, d) in enumerate(zip(masks, det)):
    col = palette[i % 10]
    ov[m] = 0.55 * ov[m] + 0.45 * col
    b = m & ~ndi.binary_erosion(m, iterations=1)
    boundary |= b
    u8 = (m.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    per = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, max(2.0, 0.012 * per), True).reshape(-1, 2)
    polys.append(dict(i=i, name=d['name'], score=d['score'], area=int(m.sum()),
                      contour=c.reshape(-1, 2), polygon=approx, n_corners=len(approx)))

fig, ax = plt.subplots(1, 2, figsize=(18, 8.5))
ax[0].imshow(rgb); ax[0].set_title('pair1 source RGB'); ax[0].axis('off')
ax[1].imshow(ov)
ys, xs = np.nonzero(boundary); ax[1].scatter(xs, ys, s=0.35, c='white', alpha=0.85)
for p in polys:
    x0, y0 = p['polygon'].min(0); x1, y1 = p['polygon'].max(0)
    ax[1].text(x0 + 4, max(18, y0 + 18), '%s %.2f' % (p['name'], p['score']),
               color='black', fontsize=8, bbox=dict(fc='white', alpha=0.72, ec='none', pad=1))
ax[1].set_title('Mask R-CNN 实例 mask + 边界（COCO 预训练，不训练）'); ax[1].axis('off')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/instance_seg_pair1_overview.png', dpi=140, bbox_inches='tight')
plt.show()
print('instance corners total:', sum(p['n_corners'] for p in polys))
for p in polys:
    print('  %-12s score %.2f area %6d polygon_corners %2d' % (
        p['name'], p['score'], p['area'], p['n_corners']))
"""))

cells.append(nbf.v4.new_code_cell(r"""# compare instance boundaries with current depth-first structural edge skeleton
from experiments.freereg_biedge import edge_depth_v2 as E
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb2 = M.load_pair(1)
Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb2.shape, Dt.shape)
S = M.fit_planes_labels(Ls, Ds, Ks, 14)
Ls_m = np.full_like(Ls, -1)
for pi, p in enumerate(S):
    for lab in p['labels']:
        Ls_m[Ls == lab] = pi
NS = np.stack([p['n'] for p in S])
es, cs, inf = E.extract_edges_v2(Ds, Ks, L=Ls_m, plane_normals=NS, view_ns='source_da3')
sk = inf['skeleton']
border = boundary.copy(); border[:3, :] = False; border[-3:, :] = False
border[:, :3] = False; border[:, -3:] = False
d_inst = ndi.distance_transform_edt(~boundary)
d_sk = ndi.distance_transform_edt(~sk)
union_mask = masks.any(0)
sk_in = sk & ndi.binary_dilation(union_mask, iterations=3)
print('instance boundary px:', int(border.sum()))
print('instance boundary within 5px of depth skeleton: %.1f%%' % (100 * (d_sk[border] <= 5).mean()))
print('depth skeleton within 5px of instance boundary: %.1f%%' % (100 * (d_inst[sk] <= 5).mean()))
print('depth skeleton inside instances & near boundary: %.1f%%' % (100 * (d_inst[sk_in] <= 5).mean()))

fig, ax = plt.subplots(1, 2, figsize=(18, 8.5))
ax[0].imshow(rgb)
ax[0].scatter(np.nonzero(boundary)[1], np.nonzero(boundary)[0], s=0.35, c='#ff2d55')
ax[0].set_title('实例分割边界（可作为 B 结构边候选）'); ax[0].axis('off')
ax[1].imshow(rgb)
ax[1].scatter(np.nonzero(boundary)[1], np.nonzero(boundary)[0], s=0.35, c='#ff2d55', alpha=0.8)
ax[1].scatter(np.nonzero(sk)[1], np.nonzero(sk)[0], s=0.3, c='#00e5ff', alpha=0.8)
ax[1].set_title('红=实例边界；青=当前 depth-first 骨架（两者只有部分重合）'); ax[1].axis('off')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/instance_seg_pair1_vs_depth.png', dpi=140, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_code_cell(r"""# render target-style wireframe directly from instance polygons on RGB
B = '#ff2d55'; C = '#00d4ff'; J = '#ffd60a'
fig, ax = plt.subplots(figsize=(16, 12))
ax.imshow(rgb); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
for p in polys:
    poly = np.asarray(p['polygon'], float)
    if len(poly) < 2:
        continue
    ax.plot(poly[:, 0], poly[:, 1], color='black', lw=5.2, alpha=0.5, solid_joinstyle='round', zorder=5)
    ax.plot(poly[:, 0], poly[:, 1], color=B, lw=2.2, solid_joinstyle='round', zorder=6)
    # polygon vertices are data-driven candidate corners J
    ax.scatter(poly[:, 0], poly[:, 1], s=55, c=J, edgecolors='black', linewidths=0.8, zorder=8)
handles = [
    Line2D([0], [0], color=B, lw=2.5, label='实例分割外轮廓（B 遮挡/轮廓边候选）'),
    Line2D([0], [0], marker='o', color=J, markerfacecolor=J, markeredgecolor='black',
           markersize=8, lw=0, label='多边形顶点（候选角点 J，非深度折棱）'),
]
ax.legend(handles=handles, loc='upper left', fontsize=10, framealpha=0.65,
          facecolor='black', labelcolor='white', edgecolor='white')
ax.set_title('用实例分割数据生成的候选目标图：实例外轮廓 B + 多边形顶点 J（C 折棱仍需深度/法向）',
             fontsize=12, weight='bold')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/instance_seg_pair1_target.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 观察与下一步

1. **实例分割确实给出了比手画/target depth 分类更干净的对象轮廓**：chair、bottle、monitor(tv)、keyboard、mouse、dining table、whiteboard 的外轮廓与 polygon 角点直接来自 mask，不依赖深度孔洞/平面标签。
2. **它只覆盖 B（遮挡/外轮廓）和 object-level 角点**：C 折棱（墙面交线、桌面折线、显示器边框内折）仍需深度/法向 dihedral；实例分割不能替代 C。
3. **当前 depth-first 骨架和实例边界重合有限**：实例边界只有 38.9% 附近 5px 有当前骨架，当前骨架只有 23.3% 附近 5px 有实例边界 → 现有 extraction 不是理想的“关键结构边缘”。
4. **局限**：COCO 类别不完美（whiteboard 被标成 tv，laptop 与 tv 重叠要靠去重）；target 无色点云不能直接用 RGB 实例分割；推理 0.6s/图 会占 FPS 预算，需要轻量化/按需触发。
5. **建议**：source 侧把实例分割外轮廓作为 B 边候选（去掉平面标签 P 依赖），C 边由深度法向 dihedral 单独生成；两路在角点/交点处拼接成 sparse wireframe，再交给 P1 的 T→S/R→T 分支与 ancestry 去重 merge。target 侧用几何/跨模态投影候选 + raw sparse 点云验证，不能直接跑 source RGB 实例分割。
"""))

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, NB)
print('written', NB)
