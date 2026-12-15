"""Build the structural-edge visualization notebook (ipynb).

The notebook is the deliverable: it extracts and draws source/target structural
edges, separates crease vs occlusion edges, extracts finite creases, and shows
the target 3D edges in plotly.  It caches the slow plane segmentation so a
re-run is fast.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'idea-stage/edge_extraction_vis.ipynb'

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# 关键结构边缘提取可视化

这个 notebook 直接回答一个问题：**我们的“关键结构边缘”到底提取出了什么？**

包含：

1. 源图（单目 DA3 深度）的平面分割、标签边界、二面角过滤；
2. 目标米制深度的平面分割与边界，并按**深度跳变**区分为折线（crease）与遮挡边（occlusion）；
3. 目标点云 + 3D 结构边的 plotly 交互图；
4. 有限折棱（连通面片 + 共享边界 + 两侧支撑）；
5. 源/目标边统计与在 A 位姿下的投影对齐（解释为什么 6° 时边对不上）。

所有量都来自冻结模型/几何，不使用 GT 或标注；GT 只在最后评位姿时出现。
"""))

cells.append(nbf.v4.new_code_cell("""import os
os.chdir('/home/data/return/paper_exam/FreeReg')
import sys, pickle, json
from pathlib import Path
sys.path.insert(0, '.')

import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
from scipy import ndimage as ndi

from experiments.freereg_creasepnp import common as C
from experiments.freereg_creasepnp.p0_connected_creases import segment_components, adjacent_pairs
from experiments.freereg_creasepnp.p4_generative_view import arm_A, render_target_at_source

pio.renderers.default = 'notebook'
plt.rcParams['figure.dpi'] = 110

ROOT = Path('.').resolve()
OUT = ROOT / 'output/freereg_creasepnp/edgeviz'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'

PAIR_INDEX = 23
data = pickle.load(open(CACHE, 'rb'))['scannet']
e = data[PAIR_INDEX]
scene, src, tgt = e['pair']
A = C.load_assets(scene, src, tgt)
rgb, Dt = A['rgb'], A['Dt']
H, W = rgb.shape[:2]
Ht, Wt = Dt.shape

# DA3 source depth (cached, metric-scale but only relative shape is used)
dsrc = np.load(ROOT / 'output/freereg_da3/strict-full-scannet' / scene /
               'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
dsrc[~np.isfinite(dsrc) | (dsrc <= 0)] = 0

print('pair', PAIR_INDEX, scene, src, '->', tgt)
print('source RGB', rgb.shape, 'target depth', Dt.shape)
print('source depth range', float(np.percentile(dsrc[dsrc > 0], [5, 95])[0]),
      float(np.percentile(dsrc[dsrc > 0], [5, 95])[1]))


def backproject(D, K):
    H, W = D.shape
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    z = D
    return np.stack([(u - K[0,2]) / K[0,0] * z,
                     (v - K[1,2]) / K[1,1] * z, z], -1)
"""))

cells.append(nbf.v4.new_markdown_cell("""### 源边在 3D（单目深度，仅形状）

源单目深度没有米制尺度，所以这张 3D 图只用于看**边是否落在几何折线上**，不能与目标点云直接量测对齐。
灰点是源点云，红点是结构边像素反投影。
"""))

cells.append(nbf.v4.new_code_cell("""Xs = backproject(dsrc, C.K_S)
vs = dsrc > 0.05
subs = np.zeros_like(vs); subs[::4, ::4] = True; subs &= vs
Ps = Xs[subs]
ys_e, xs_e = np.nonzero(em_s > 0)
Pe = Xs[ys_e, xs_e]
Pe = Pe[np.isfinite(Pe).all(1)]

fig = go.Figure()
fig.add_trace(go.Scatter3d(x=Ps[:,0], y=Ps[:,1], z=Ps[:,2], mode='markers',
                           marker=dict(size=1.2, color='#b9b6ad', opacity=0.35), name='source cloud'))
fig.add_trace(go.Scatter3d(x=Pe[:,0], y=Pe[:,1], z=Pe[:,2], mode='markers',
                           marker=dict(size=1.8, color='#d62728'), name='source edges'))
fig.update_layout(height=600, scene=dict(aspectmode='data', xaxis_title='x (relative)',
                  yaxis_title='y (relative)', zaxis_title='z (relative)'),
                  margin=dict(l=0, r=0, t=30, b=0))
fig.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. 源图：平面 + 标签边界

源侧只有单目深度。我们在**相对尺度**下做平面分割（`proto_planes` 用相对阈值），
取相邻平面标签的边界，并只保留二面角 ≥20° 的边界。这样得到的边是尺度不变的。
"""))

cells.append(nbf.v4.new_code_cell("""def edges_from_labels(D, L, N, min_angle=20.0):
    H, W = L.shape
    mask = np.zeros((H, W), np.uint8)
    for dy, dx in ((0, 1), (1, 0)):
        a = L[:H-dy, :W-dx]; b = L[dy:, dx:]
        sel = (a >= 0) & (b >= 0) & (a != b)
        ys, xs = np.nonzero(sel)
        if len(ys) == 0: continue
        ia = a[ys, xs].astype(int); ib = b[ys, xs].astype(int)
        ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(N[ia]*N[ib], 1)), -1, 1)))
        keep = ang >= min_angle
        ys, xs = ys[keep], xs[keep]
        mask[ys, xs] = 1
        mask[ys+dy, xs+dx] = 1
    return mask

# Cache the slow source plane segmentation; edges are derived from the labels.
cache_p = OUT / f'src_edges_{scene}_{src}.npz'
if cache_p.exists():
    z = np.load(cache_p)
    Ls, em_s = z['L'], z['em_s'].astype(np.uint8)
    Ns = z['N']
else:
    Ls, Ns, planes_s = C.source_plane_labels(dsrc, C.K_S)
    em_s = edges_from_labels(dsrc, Ls, Ns, min_angle=20.0)
    np.savez_compressed(cache_p, L=Ls, N=Ns, em_s=em_s)

rng = np.random.default_rng(3)
palette = rng.integers(40, 250, size=(max(Ls.max() + 1, 1), 3)).astype(np.uint8)
lab_rgb = np.zeros((*Ls.shape, 3), np.uint8)
lab_rgb[Ls >= 0] = palette[Ls[Ls >= 0]]

ov_s = rgb.copy()
ov_s[em_s > 0] = [255, 40, 40]

fig, ax = plt.subplots(1, 4, figsize=(22, 4.6))
ax[0].imshow(rgb); ax[0].set_title('source RGB')
ax[1].imshow(dsrc, cmap='turbo'); ax[1].set_title('DA3 source depth (relative shape)')
ax[2].imshow(lab_rgb); ax[2].set_title(f'plane labels: {len(np.unique(Ls[Ls>=0]))} planes')
ax[3].imshow(ov_s); ax[3].set_title(f'structural edges (dihedral>=20): {int((em_s>0).sum())} px')
for a in ax: a.axis('off')
plt.tight_layout(); plt.savefig(OUT / 'source_edges.png', bbox_inches='tight'); plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. 目标：平面边界 + 折线 / 遮挡边分离

目标有米制深度，因此可以在**米制阈值**下区分两类边：

- **折线（crease）**：边界两侧深度连续（|ΔD| ≤ 5 cm），两个平面真实相接；
- **遮挡边（occlusion）**：边界两侧深度跳变（|ΔD| > 5 cm），是视角相关的遮挡轮廓，不能默认在源视角仍对应。

这一步是第六轮评审要求的“边分层”。之前把所有标签边界混成一种“结构边”，是身份不可辨识的原因之一。
"""))

cells.append(nbf.v4.new_code_cell("""def boundary_split(D, L, min_angle=20.0, jump=0.05):
    \"\"\"Return crease mask, occlusion mask, and per-pixel dihedral angle.\"\"\"
    H, W = D.shape
    mc = np.zeros((H, W), np.uint8); mo = np.zeros((H, W), np.uint8)
    ang_map = np.zeros((H, W), np.float32)
    for dy, dx in ((0, 1), (1, 0)):
        a = L[:H-dy, :W-dx]; b = L[dy:, dx:]
        sel = (a >= 0) & (b >= 0) & (a != b)
        ys, xs = np.nonzero(sel)
        if len(ys) == 0: continue
        ia = a[ys, xs].astype(int); ib = b[ys, xs].astype(int)
        n1 = Ns_target[ia]; n2 = Ns_target[ib]
        ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(n1*n2, 1)), -1, 1)))
        keep = ang >= min_angle
        ys, xs, ang = ys[keep], xs[keep], ang[keep]
        d1 = D[ys, xs]; d2 = D[ys+dy, xs+dx]
        occ = np.abs(d1 - d2) > jump
        for y, x, aa, o in zip(ys, xs, ang, occ):
            (mo if o else mc)[y, x] = 1
        ang_map[ys, xs] = ang
    return mc, mo, ang_map

# target plane labels + normals (reuse source_plane_labels; it is dataset-agnostic)
Lt, Ns_target, planes_t = C.source_plane_labels(Dt, C.K_T)
mc_t, mo_t, ang_t = boundary_split(Dt, Lt, min_angle=20.0, jump=0.05)

pal_t = rng.integers(40, 250, size=(max(Lt.max()+1, 1), 3)).astype(np.uint8)
lab_t = np.zeros((*Lt.shape, 3), np.uint8)
lab_t[Lt >= 0] = pal_t[Lt[Lt >= 0]]

ov_t = np.stack([(Dt / max(Dt.max(), 1e-6) * 255).astype(np.uint8)]*3, -1)
ov_t[mc_t > 0] = [255, 60, 60]
ov_t[mo_t > 0] = [60, 160, 255]

fig, ax = plt.subplots(1, 4, figsize=(22, 4.6))
ax[0].imshow(Dt, cmap='turbo'); ax[0].set_title('target metric depth (m)')
ax[1].imshow(lab_t); ax[1].set_title(f'target planes: {len(np.unique(Lt[Lt>=0]))}')
ax[2].imshow(ov_t); ax[2].set_title(f'red=crease {int(mc_t.sum())}, blue=occlusion {int(mo_t.sum())}')
ax[3].hist(ang_t[ang_t > 0], bins=30, color='#0d6b66')
ax[3].set_title('dihedral angle (deg)'); ax[3].set_xlabel('deg')
plt.tight_layout(); plt.savefig(OUT / 'target_edges_split.png', bbox_inches='tight'); plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. 目标点云 + 3D 结构边（plotly）

灰色是目标米制点云（下采样），红色是折线边点，蓝色是遮挡边点。
旋转/缩放可以检查：折线是否贴在两个面的交线上，遮挡边是否落在轮廓上。
"""))

cells.append(nbf.v4.new_code_cell("""Xt = backproject(Dt, C.K_T)
valid = Dt > 0.05
step = 3
sub = np.zeros_like(valid); sub[::step, ::step] = True
sub &= valid
P = Xt[sub]
ys, xs = np.nonzero(mc_t)
Pc = Xt[ys, xs]
ys2, xs2 = np.nonzero(mo_t)
Po = Xt[ys2, xs2]

fig = go.Figure()
fig.add_trace(go.Scatter3d(x=P[:,0], y=P[:,1], z=P[:,2], mode='markers',
                           marker=dict(size=1.2, color='#b9b6ad', opacity=0.35),
                           name='target cloud'))
fig.add_trace(go.Scatter3d(x=Pc[:,0], y=Pc[:,1], z=Pc[:,2], mode='markers',
                           marker=dict(size=2.2, color='#d62728'), name='crease edges'))
fig.add_trace(go.Scatter3d(x=Po[:,0], y=Po[:,1], z=Po[:,2], mode='markers',
                           marker=dict(size=2.2, color='#1f77b4'), name='occlusion edges'))
fig.update_layout(height=620, scene=dict(xaxis_title='x (m)', yaxis_title='y (m)', zaxis_title='z (m)',
                  aspectmode='data'), margin=dict(l=0, r=0, t=30, b=0))
fig.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. 有限折棱：连通面片 + 共享边界 + 两侧支撑

全局平面 RANSAC 会把不相连的共面表面合成一个标签，也会产生“无限平面相交”的假折棱。
这里改成：每个全局标签拆成 4-连通面片 → 只取相邻面片 → 在共享边界像素上拟合 3D 直线 →
要求二面角 ≥20°、长度 ≥0.3 m、两侧各 ≥20 点。黄线是提取出的有限折棱。
"""))

cells.append(nbf.v4.new_code_cell("""def finite_crease_segments(D, K, min_comp_px=400):
    Cmap, comps, planes = segment_components(D, K)
    X = backproject(D, K)
    pairs = adjacent_pairs(Cmap)
    out = []
    for (ia, ib), pix in pairs.items():
        if len(pix) < 25: continue
        a, b = comps[ia], comps[ib]
        ang = np.degrees(np.arccos(np.clip(abs(a['n'] @ b['n']), -1, 1)))
        if ang < 20: continue
        pts = []
        for y0, x0, y1, x1 in pix:
            for y, x in ((y0, x0), (y1, x1)):
                if np.isfinite(X[y, x]).all(): pts.append(X[y, x])
        P = np.asarray(pts)
        if len(P) < 25: continue
        c0 = P.mean(0)
        _, _, vt = np.linalg.svd(P - c0, full_matrices=False)
        d = vt[0]
        t = (P - c0) @ d
        t5, t95 = np.percentile(t, [5, 95])
        length = float(t95 - t5)
        if length < 0.30: continue
        Q = X[np.nonzero(a['mask'] | b['mask'])]
        Q = Q[np.isfinite(Q).all(1)]
        tq = (Q - c0) @ d
        perp = np.linalg.norm((Q - c0) - np.outer(tq, d), axis=1)
        near = perp < 0.02
        da = np.abs(Q @ a['n'] - a['d']); db = np.abs(Q @ b['n'] - b['d'])
        na = int((near & (da < 0.03) & (da < db)).sum())
        nb = int((near & (db < 0.03) & (db <= da)).sum())
        if min(na, nb) < 20: continue
        out.append(dict(ang=float(ang), length=length, c=c0, d=d, t5=t5, t95=t95,
                        side_a=na, side_b=nb))
    return out, comps, Cmap

cre, comps_t, Cmap = finite_crease_segments(Dt, C.K_T)
print(f'finite creases: {len(cre)}')
for k, c in enumerate(cre):
    print(f\"  #{k}: dihedral {c['ang']:.1f} deg, length {c['length']:.2f} m, sides {c['side_a']}/{c['side_b']}\")

fig = go.Figure()
fig.add_trace(go.Scatter3d(x=P[:,0], y=P[:,1], z=P[:,2], mode='markers',
                           marker=dict(size=1.0, color='#c9c6bd', opacity=0.25), name='cloud'))
for k, c in enumerate(cre):
    p0 = c['c'] + c['t5'] * c['d']; p1 = c['c'] + c['t95'] * c['d']
    fig.add_trace(go.Scatter3d(x=[p0[0], p1[0]], y=[p0[1], p1[1]], z=[p0[2], p1[2]],
                               mode='lines', line=dict(color='#f2b705', width=7),
                               name=f'crease {k} ({c["ang"]:.0f} deg)'))
fig.update_layout(height=620, scene=dict(aspectmode='data', xaxis_title='x', yaxis_title='y', zaxis_title='z'),
                  margin=dict(l=0, r=0, t=30, b=0))
fig.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. 源 / 目标边统计：数量、方向、二面角

如果目标侧折线边只占标签边界的一小部分，说明“结构边”里混入了大量遮挡边；
方向直方图则告诉我们边的主方向是否集中在少数轴（退化的风险）。
"""))

cells.append(nbf.v4.new_code_cell("""def edge_orientation(mask):
    ys, xs = np.nonzero(mask)
    gx = cv2.Sobel(mask.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mask.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    ang = (np.degrees(np.arctan2(gy[ys, xs], gx[ys, xs])) + 180) % 180
    return ang

fig, ax = plt.subplots(1, 3, figsize=(18, 4.2))
ax[0].bar(['source edges', 'target crease', 'target occlusion'],
          [int((em_s>0).sum()), int(mc_t.sum()), int(mo_t.sum())],
          color=['#0d6b66', '#d62728', '#1f77b4'])
ax[0].set_title('edge pixel counts')
for mask, name, col in ((em_s > 0, 'source', '#0d6b66'), (mc_t > 0, 'target crease', '#d62728')):
    a = edge_orientation(mask.astype(np.uint8))
    ax[1].hist(a, bins=18, range=(0, 180), alpha=0.6, label=name, color=col)
ax[1].set_title('edge orientation (deg)'); ax[1].legend()
ax[2].hist(ang_t[ang_t > 0], bins=30, color='#5f6b6b')
ax[2].set_title('target dihedral angle (deg)')
plt.tight_layout(); plt.savefig(OUT / 'edge_stats.png', bbox_inches='tight'); plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. 在 A 位姿下把目标边投影到源图：为什么 6° 时边对不上

把目标 3D 折线边点用 A（点匹配粗位姿）投影到源图，绿点是投影，红是源边。
pair23 的 A 只有 1.33°，投影还能看出大致贴合；pair0 的 A 是 6.19°，
主点附近 yaw 6° 约 122 px，最近边已经不可分辨——这正是 P9d 在 pair0 失效的原因。
"""))

cells.append(nbf.v4.new_code_cell("""T_A = arm_A(e)
# project target crease 3D points with A (source->target is A; use inverse for target->source)
T_ts = np.linalg.inv(T_A)
R, t = T_ts[:3,:3], T_ts[:3,3]
Y = Pc @ R.T + t
z = Y[:,2]; ok = z > 0.2
u = C.K_S[0,0]*Y[:,0]/np.maximum(z,1e-6) + C.K_S[0,2]
v = C.K_S[1,1]*Y[:,1]/np.maximum(z,1e-6) + C.K_S[1,2]
ok &= (u>=0)&(u<W)&(v>=0)&(v<H)
u, v = u[ok], v[ok]

ov = rgb.copy(); ov[em_s>0] = [255,40,40]
for uu, vv in zip(u[::2], v[::2]):
    cv2.circle(ov, (int(round(uu)), int(round(vv))), 1, (40,255,80), -1)

rre, rte = C.pose_err(e['gt'], T_A)
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
ax[0].imshow(rgb); ax[0].set_title(f'source RGB | A RRE {rre:.2f} deg, RTE {rte:.3f} m')
ax[1].imshow(ov); ax[1].set_title('red = source edges, green = target crease projected at A')
for a in ax: a.axis('off')
plt.tight_layout(); plt.savefig(OUT / f'projection_at_A_pair{PAIR_INDEX}.png', bbox_inches='tight'); plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 7. 结论（这一页要能直接看出来）

- 源侧结构边是**平面标签边界 + 二面角过滤**，数量约 1.2 万像素；
- 目标侧必须把**折线**和**遮挡边**分开：只有折线是跨视角稳定的，遮挡边视角依赖；
- 有限折棱需要连通面片 + 共享边界 + 两侧支撑，数量远少于全部标签边界；
- 在 A 位姿下投影可以直观看边是否贴合；6° 时偏移约 122 px，最近边不可分辨，
  这解释了为什么边 DT 只在 RRE≲1.3° 时有效。

下一步（按第六轮评审）：边分层后重跑仅边 tx/ty/tz、完整边段 shuffle、20–30 个新 pair。
"""))

nb.cells = cells
# The source-3D cell was authored before the source-edge cell; move the pair
# after the 2D source-edge visualization so `em_s` exists when it runs.
idx_md = next(i for i, c in enumerate(nb.cells)
              if c.cell_type == 'markdown' and '源边在 3D' in c.source)
pair = [nb.cells.pop(idx_md), nb.cells.pop(idx_md)]
idx_after = next(i for i, c in enumerate(nb.cells)
                 if c.cell_type == 'code' and 'source_edges.png' in c.source)
nb.cells[idx_after + 1:idx_after + 1] = pair
nb.metadata.kernelspec = {"display_name": "return-freereg", "language": "python", "name": "return-freereg"}
nb.metadata.language_info = {"name": "python"}
nbf.write(nb, str(OUT))
print('wrote', OUT)
