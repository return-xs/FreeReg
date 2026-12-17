from pathlib import Path
import nbformat as nbf
import json

ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/depth_plane_target_result.ipynb'
nb = nbf.v4.new_notebook(); cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# Target 深度图优先关键结构边提取：两层平面重建 + B/C 边 + 交点 J

**动机**：target 侧只有无色稀疏深度（raw valid ≈ 3.7%），且上游 `dense.depth.png` 在木桌/椅背前景区域出现严重远深度条纹（fill_in_fast 只填洞、不修复 raw ghost 点）。SNAP 点云分割因此把木桌/椅背撕裂，圈出错误地面块。

**方法（无训练、无 RGB、无 GT，仅 raw depth + depth 相机内参 K）**：
1. 局部深度包络检测 near 点（抑制前景表面上的 far ghost 点）；
2. 两层 RANSAC 平面：近层（木桌/椅背/左侧椅背）+ 背景层（墙/地板/显示器/桌面）；
3. 平面深度重建：近层 inlier 空间聚类 → 凸包 mask，遮挡按最近 z；背景层距离变换 Voronoi；
4. 相邻标签融合（法向<10°、边界深度差<6cm、同层）→ `extract_edges_v2` 输出 B（深度跳变）/C（折痕）/P 与交点角点 J。

**注意**：图中 RGB 仅作可视化背景，算法本身只读取 raw depth 与 K。"""))

cells.append(nbf.v4.new_code_cell(r"""import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'output/freereg_biedge/depth_plane_target_pair1'
ARR = np.load(OUT / 'target_depth_plane_arrays.npz')
RES = json.load(open(OUT / 'target_depth_plane_result.json'))
raw = ARR['raw']; D = ARR['D_rec']; L = ARR['L_merged']; K = ARR['K']
skel = ARR['skeleton']; layer_map = ARR['layer_map']
fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
H, W = raw.shape
trgb = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/10.color.png').convert('RGB'))
Dt_dense = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/10.dense.depth.png')).astype(np.float32) / 1000.0

def proj(p):
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    return fx * x / z + cx, fy * y / z + cy

edges = RES['edges']; corners = RES['corners']
print('meta:', RES['meta'])
print('merged labels:', len(RES['near_planes']), 'near planes +', len(RES['bg_planes']), 'bg planes ->', len(np.unique(L)), 'labels')
print('edges:', len(edges), {t: sum(1 for e in edges if e['type'] == t) for t in 'BCP'}, 'corners:', len(corners))
print('near planes:')
for p in RES['near_planes']:
    print('  n=', np.round(p['n'], 2), 'd=', round(p['d'], 3), 'zmed=', round(p['zmed'], 2),
          'support=', p['count'], 'comps=', [c['mask_px'] for c in p['components']])
print('times:', RES['times'])
"""))

cells.append(nbf.v4.new_code_cell(r"""B_COL = '#ff2d55'; C_COL = '#00e5ff'; P_COL = '#ffd60a'; J_COL = '#ffe600'

def draw_edges(ax, alpha_txt=True, lw_scale=1.0):
    for e in edges:
        try:
            x0, y0 = proj(e['p0']); x1, y1 = proj(e['p1'])
        except Exception:
            continue
        if e['type'] == 'B':
            ax.plot([x0, x1], [y0, y1], color=B_COL, lw=2.8 * lw_scale, solid_capstyle='round', zorder=6)
        elif e['type'] == 'C':
            ax.plot([x0, x1], [y0, y1], color=C_COL, lw=2.3 * lw_scale, solid_capstyle='round', zorder=5)
        else:
            ax.plot([x0, x1], [y0, y1], color=P_COL, lw=1.6 * lw_scale, ls=(0, (3, 2)), zorder=4)
    xs, ys = [], []
    for c in corners:
        u, v = proj(c['x'])
        if 0 <= u < W and 0 <= v < H:
            xs.append(u); ys.append(v)
    if xs:
        ax.scatter(xs, ys, s=42, c=J_COL, edgecolors='black', linewidths=0.8, zorder=9)

legend_handles = [
    Line2D([0], [0], color=B_COL, lw=3.0, label='B 深度跳变/遮挡边'),
    Line2D([0], [0], color=C_COL, lw=2.4, label='C 折痕边'),
    Line2D([0], [0], color=P_COL, lw=1.6, ls=(0, (3, 2)), label='P 平面内弱边'),
    Line2D([0], [0], marker='o', lw=0, color=J_COL, markeredgecolor='black', markersize=8, label='J 边交点/角点'),
]

# ---------- comparison figure: upstream dense vs reconstructed ----------
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
ax[0].imshow(Dt_dense, cmap='turbo', vmin=0.8, vmax=2.8); ax[0].axis('off')
ax[0].set_title('上游 dense.depth.png（前景条纹/错误远深度）', fontsize=11)
ax[1].imshow(np.where(D > 0, D, np.nan), cmap='turbo', vmin=0.8, vmax=2.8); ax[1].axis('off')
ax[1].set_title('本文平面重建 D_rec（仅 raw sparse depth + K）', fontsize=11)
ax[2].imshow(trgb); ax[2].axis('off')
ax[2].set_title('target RGB（仅可视化参考）', fontsize=11)
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/depth_plane_reconstruction_compare.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_code_cell(r"""# ---------- main polished result: 2 x 3 ----------
fig, ax = plt.subplots(2, 3, figsize=(18.5, 10.5))
# (a) raw sparse
ax[0, 0].imshow(np.where(raw > 0, raw, np.nan), cmap='turbo', vmin=0.8, vmax=2.8)
ys, xs = np.nonzero(raw > 0)
ax[0, 0].set_title(f'(a) raw sparse depth：valid {len(ys)}/{H*W} = {len(ys)/(H*W)*100:.1f}%', fontsize=11)
ax[0, 0].axis('off')
# (b) reconstructed depth
im = ax[0, 1].imshow(np.where(D > 0, D, np.nan), cmap='turbo', vmin=0.8, vmax=2.8)
ax[0, 1].set_title('(b) 平面重建深度 D_rec（近层+背景层）', fontsize=11); ax[0, 1].axis('off')
plt.colorbar(im, ax=ax[0, 1], fraction=0.035, pad=0.02)
# (c) labels
ax[0, 2].imshow(L, cmap='tab20', vmin=0, vmax=max(9, int(L.max())))
ax[0, 2].set_title(f'(c) 融合后平面标签（{len(np.unique(L))} labels）', fontsize=11); ax[0, 2].axis('off')
# (d) edges on RGB
ax[1, 0].imshow(trgb, extent=[0, W, H, 0]); ax[1, 0].axis('off')
draw_edges(ax[1, 0])
ax[1, 0].set_title('(d) 关键结构边 B/C/P + 角点 J（target RGB 仅作背景）', fontsize=11)
ax[1, 0].legend(handles=legend_handles, loc='upper left', fontsize=8.2, framealpha=0.72,
                facecolor='black', labelcolor='white', edgecolor='white')
# (e) zoom chair/table
ax[1, 1].imshow(trgb, extent=[0, W, H, 0]); ax[1, 1].set_xlim(120, 480); ax[1, 1].set_ylim(430, 250); ax[1, 1].axis('off')
draw_edges(ax[1, 1], lw_scale=1.25)
ax[1, 1].set_title('(e) 木桌 / 椅背 局部放大（B 轮廓 + J 角点）', fontsize=11)
# (f) edges on reconstructed depth
ax[1, 2].imshow(np.where(D > 0, D, np.nan), cmap='turbo', vmin=0.8, vmax=2.8, extent=[0, W, H, 0]); ax[1, 2].axis('off')
draw_edges(ax[1, 2], lw_scale=0.85)
ax[1, 2].set_title('(f) 重建深度图上的结构边', fontsize=11)
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/depth_plane_target_edges.png', dpi=155, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_code_cell(r"""# ---------- combined figure: source SAM3 + target depth-plane edges ----------
import cv2
src_out = ROOT / 'output/freereg_biedge/sam3_pair1_keyedges'
src_meta = json.load(open(src_out / 'sam3_meta.json'))
masks_all = np.load(src_out / 'sam3_masks.npz')['masks']; det = src_meta['detections']
order = np.argsort([-d['score'] for d in det]); keep = []
for i in order:
    mi = masks_all[i]
    if mi.sum() == 0: continue
    dup = False
    for j in keep:
        mj = masks_all[j]; inter = (mi & mj).sum(); union = (mi | mj).sum()
        if inter / max(union, 1) > 0.6: dup = True; break
    if not dup: keep.append(int(i))
keep = sorted(keep); masks = masks_all[keep]; det = [det[i] for i in keep]
srgb = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
objs, regs = [], []
for m, d in zip(masks, det):
    u8 = (m.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts: continue
    c = max(cnts, key=cv2.contourArea); per = cv2.arcLength(c, True)
    ap = cv2.approxPolyDP(c, max(3, 0.025 * per), True).reshape(-1, 2)
    (regs if d['prompt'] in ('wall', 'floor') else objs).append((c.reshape(-1, 2), ap, d['prompt']))
fig, ax = plt.subplots(1, 2, figsize=(18.5, 8.2))
ax[0].imshow(srgb); ax[0].axis('off')
ax[0].set_title('A. source RGB：SAM3 + GPT 关键结构边缘词表（B 轮廓 / 区域 C 候选 / J）', fontsize=11)
for cont, ap, t in regs:
    ax[0].plot(cont[:, 0], cont[:, 1], ls=(0, (5, 3)), color=C_COL, lw=1.6, zorder=4)
for cont, ap, t in objs:
    ax[0].plot(cont[:, 0], cont[:, 1], color=B_COL, lw=2.0, zorder=5)
    ax[0].scatter(ap[:, 0], ap[:, 1], s=42, c=J_COL, edgecolors='black', linewidths=0.6, zorder=8)
ax[1].imshow(trgb, extent=[0, W, H, 0]); ax[1].axis('off')
draw_edges(ax[1])
ax[1].set_title('B. target（仅用 raw depth + K，无训练；RGB 仅作可视化背景）：两层平面重建 → B/C 边 + 角点 J', fontsize=11)
ax[1].legend(handles=legend_handles, loc='upper left', fontsize=8.6, framealpha=0.72,
             facecolor='black', labelcolor='white', edgecolor='white')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/key_structure_edges_result_v2.png', dpi=155, bbox_inches='tight')
plt.show()
"""))

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, NB)
print('written', NB)
