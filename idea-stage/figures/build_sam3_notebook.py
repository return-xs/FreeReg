"""Build + execute SAM3 instance segmentation probe notebook and redraw target figure."""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/sam3_instance_seg_probe.ipynb'
nb = nbf.v4.new_notebook(); cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# SAM3 实例分割（pair1 RGB）与重新绘图

用户指定使用本地 `FreeReg/research/sam3`（SAM3 image model + `sam3.pt`）尝试实例分割，并基于实例结果重新画目标图。

- 环境：`return-unicorrn`（SAM3 依赖 iopath/timm 等已装；sam3 env 缺 iopath）
- 推理：SAM3 text prompts（chair,bottle,monitor,tv,keyboard,mouse,table,dining table,whiteboard,desk），confidence 0.35；只推理不训练
- 输出：`output/freereg_biedge/sam3_pair1/{sam3_masks.npz,sam3_meta.json}`
- 脚本：`experiments/freereg_biedge/instance_seg_sam3_probe.py`
- 耗时：模型加载 29.6s；单图 set_image 0.24s；10 个 prompt 共 0.47s（RTX 4090）
- 结果：12 个 raw detections（含同义 prompt 重复：monitor/tv、table/desk），去重后 8 个主要实例：chair、bottle、tv(monitor)、keyboard、mouse、table、desk、whiteboard×2
"""))

cells.append(nbf.v4.new_code_cell(r"""import json, numpy as np, cv2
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
out = ROOT / 'output/freereg_biedge/sam3_pair1'
meta = json.load(open(out / 'sam3_meta.json'))
masks_all = np.load(out / 'sam3_masks.npz')['masks']
rgb = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
H, W = rgb.shape[:2]
print('SAM3 timings: load %.2fs image %.2fs prompts %.2fs | raw detections %d' % (
    meta['t_load_s'], meta['t_image_s'], meta['t_prompts_s'], len(meta['detections'])))
det = meta['detections']

# dedup: keep highest-score mask per overlapping group (IoU>0.6)
order = np.argsort([-d['score'] for d in det])
keep = []
for i in order:
    m = masks_all[i]
    if m.sum() == 0:
        continue
    dup = False
    for j in keep:
        mj = masks_all[j]
        inter = (m & mj).sum(); union = (m | mj).sum()
        if inter / max(union, 1) > 0.6:
            dup = True; break
    if not dup:
        keep.append(int(i))
# ensure larger dining table kept over small desk duplicate already handled by score/IoU
keep = sorted(keep)
masks = masks_all[keep]; det = [det[i] for i in keep]
print('kept:', [(d['prompt'], round(d['score'], 2), d['area']) for d in det])
"""))

cells.append(nbf.v4.new_code_cell(r"""# masks overview + polygons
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
    approx = cv2.approxPolyDP(c, max(2.0, 0.010 * per), True).reshape(-1, 2)
    major = cv2.approxPolyDP(c, max(3.0, 0.025 * per), True).reshape(-1, 2)
    polys.append(dict(i=i, name=d['prompt'], score=d['score'], area=int(m.sum()),
                      contour=c.reshape(-1, 2), polygon=approx, major_polygon=major,
                      n_corners=len(approx), n_major_corners=len(major)))

fig, ax = plt.subplots(1, 2, figsize=(18, 8.5))
ax[0].imshow(rgb); ax[0].set_title('pair1 source RGB'); ax[0].axis('off')
ax[1].imshow(ov)
ys, xs = np.nonzero(boundary); ax[1].scatter(xs, ys, s=0.35, c='white', alpha=0.85)
for p in polys:
    x0, y0 = p['polygon'].min(0)
    ax[1].text(x0 + 4, max(18, y0 + 18), '%s %.2f' % (p['name'], p['score']),
               color='black', fontsize=8, bbox=dict(fc='white', alpha=0.72, ec='none', pad=1))
ax[1].set_title('SAM3 实例 mask + 边界（text prompts，不训练）'); ax[1].axis('off')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/sam3_pair1_overview.png', dpi=140, bbox_inches='tight')
plt.show()
print('unique instances:', len(polys), '| polygon corners total:', sum(p['n_corners'] for p in polys))
for p in polys:
    print('  %-10s score %.2f area %6d corners %2d' % (
        p['name'], p['score'], p['area'], p['n_corners']))
"""))

cells.append(nbf.v4.new_code_cell(r"""# compare with depth-first structural skeleton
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
print('SAM3 instance boundary px:', int(border.sum()))
print('instance boundary within 5px of depth skeleton: %.1f%%' % (100 * (d_sk[border] <= 5).mean()))
print('depth skeleton within 5px of instance boundary: %.1f%%' % (100 * (d_inst[sk] <= 5).mean()))
print('depth skeleton inside instances & near boundary: %.1f%%' % (100 * (d_inst[sk_in] <= 5).mean()))

fig, ax = plt.subplots(1, 2, figsize=(18, 8.5))
ax[0].imshow(rgb)
ax[0].scatter(np.nonzero(boundary)[1], np.nonzero(boundary)[0], s=0.35, c='#ff2d55')
ax[0].set_title('SAM3 实例外轮廓（B 候选）'); ax[0].axis('off')
ax[1].imshow(rgb)
ax[1].scatter(np.nonzero(boundary)[1], np.nonzero(boundary)[0], s=0.35, c='#ff2d55', alpha=0.85)
ax[1].scatter(np.nonzero(sk)[1], np.nonzero(sk)[0], s=0.3, c='#00e5ff', alpha=0.8)
ax[1].set_title('红=SAM3 实例轮廓；青=当前 depth-first 骨架'); ax[1].axis('off')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/sam3_pair1_vs_depth.png', dpi=140, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_code_cell(r"""# redraw target-style figure from SAM3 instance polygons on RGB (data-driven, no hand-drawn edges)
B = '#ff2d55'; C = '#00d4ff'; J = '#ffd60a'
# optional depth-dihedral C crease evidence visible & reliable: vertical wall corner segments from plane normals
# keep this panel honest: only B/J from SAM3 is shown; C annotation notes depth dihedral separately.
fig, ax = plt.subplots(figsize=(16, 12))
ax.imshow(rgb); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
for p in polys:
    cont = np.asarray(p['contour'], float)
    if len(cont) < 2:
        continue
    ax.plot(cont[:, 0], cont[:, 1], color='black', lw=4.6, alpha=0.5, solid_joinstyle='round', zorder=5)
    ax.plot(cont[:, 0], cont[:, 1], color=B, lw=2.0, solid_joinstyle='round', zorder=6)
    maj = np.asarray(p['major_polygon'], float)
    ax.scatter(maj[:, 0], maj[:, 1], s=90, c=J, edgecolors='black', linewidths=1.0, zorder=8)
handles = [
    Line2D([0], [0], color=B, lw=2.6, label='SAM3 实例外轮廓 → B 遮挡/轮廓边候选'),
    Line2D([0], [0], marker='o', color=J, markerfacecolor=J, markeredgecolor='black',
           markersize=9, lw=0, label='SAM3 mask 轮廓主顶点（major polygon）→ 候选角点 J'),
]
ax.legend(handles=handles, loc='upper left', fontsize=10, framealpha=0.65,
          facecolor='black', labelcolor='white', edgecolor='white')
ax.text(0.012, 0.015,
        '说明：B 为 SAM3 实例 mask 的真实外轮廓；J 为轮廓简化主顶点。\n'
        'C 折棱（墙/桌面交线等）不能由实例分割单独给出，仍需深度/法向 dihedral 证据后另画。\n'
        'target 侧为无色点云/深度，不能直接跑 RGB 实例分割；SAM3 结果只作 source 侧候选/诊断。',
        transform=ax.transAxes, fontsize=9.2, color='white', va='bottom', ha='left', linespacing=1.45,
        bbox=dict(boxstyle='round,pad=0.45', fc='black', ec='white', alpha=0.62, lw=0.8))
ax.set_title('SAM3 实例分割重新绘制：pair1 RGB 上的实例外轮廓 B + polygon 角点 J（不手画）',
             fontsize=12, weight='bold')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/sam3_pair1_target.png', dpi=150, bbox_inches='tight')
fig.savefig(ROOT / 'idea-stage/figures/key_structure_edge_target.png', dpi=150, bbox_inches='tight')
fig.savefig(ROOT / 'idea-stage/figures/key_structure_edge_target_on_rgb.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 结论

- SAM3 实例分割比 Mask R-CNN 更少类别混淆：whiteboard×2、desk(小桌)、table(大桌) 都分出来了；同义 prompt 重复靠 IoU>0.6 去重为 8 个实例。
- 速度：模型加载 29.6s 一次性，单图 `set_image` 0.24s + 10 prompts 0.47s（RTX 4090），比 Mask R-CNN 的单次 0.61s 相近但更灵活（可 prompt 指定类别/概念）。
- SAM3 轮廓主要覆盖 **B（对象遮挡/外轮廓）** 和 object-level 多边形角点 J；**C 折棱仍需深度/法向 dihedral**，不能由实例分割单独得到。
- 当前 depth-first 骨架与 SAM3 实例边界的重合度仍然有限（见对比图），说明此前手画/平面标签路线不可靠；下一步应把 SAM3 实例外轮廓作为 source B 候选，C 由深度法向单独生成，角点由两类边交点定义。
- SAM3 结果未使用 GT，也未训练；target 无色点云不能直接用 source RGB 实例分割，只能通过 T→S 跨模态分支/位姿投影传递后再用 raw target 点云验证。
"""))

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, NB)
print('written', NB)
