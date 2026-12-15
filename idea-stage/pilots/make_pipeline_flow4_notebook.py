"""Build idea-stage/pilots/pipeline_flow_4.ipynb — the FULL pipeline, end to end.

Stages:
  1 data (RGB / DA3 / sensor depth / cloud native plane)
  2 image maps (grey, DA3, 25-px normals, gated normals, labels, boundaries)
  3 structural edges (old skeleton / label edges / typed edges / oriented NMS)
  4 cloud side (native plane, cldn, rotation views)
  5 elements & corners (detected 8 corners, correspondence)
  6 coarse pose (E14 centroid)
  7 fine pose (frozen scale + point-to-plane ICP)  <- best
  8 summary / limits
"""
import json
from pathlib import Path

OUT = Path('idea-stage/pilots/pipeline_flow_4.ipynb')
cells = []


def md(s):
    cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))


def code(s):
    cells.append(dict(cell_type='code', metadata={}, execution_count=None,
                      outputs=[], source=s.strip('\n')))


md(r"""
# FreeReg 完整流程可视化（pair 0 mit76）

> 本 notebook 不进入 git（`*.ipynb` 已 ignore）。标注只作参考观测，不是真值。
>
> ★ **最佳链路**：质心粗位姿 7.24°/0.257 m → 冻结尺度 s=0.703 → 点-面 ICP（逆不确定度）
> **2.51°/0.116 m**。详见 `research-wiki/BEST_PIPELINE.md`。

流程：数据 → 图像/点云成图 → 结构边 → 元素/角点 → 粗位姿 → 精位姿。
""")

code(r"""import os, sys
from pathlib import Path
root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'idea-stage/pilots'))
_ma = Path('/home/data/return/paper_exam/MatchAnything')
if _ma.exists(): sys.path.insert(0, str(_ma))

import numpy as np, cv2, time
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt

from experiments.freereg_multiedge.common import load_pair, backproject
from experiments.freereg_multiedge.structedge import structural_edges, da3_normals
from experiments.freereg_multiedge.e64_clean import label_edges, visible_gate, prune_spurs
from experiments.freereg_multiedge.e65f_visibility import normals_gated, oriented_nms
from experiments.freereg_elemgraph import e14_nodes as N
from experiments.freereg_elemgraph import e14_mit76 as E14, e14_match as M
from experiments.freereg_e65_corners.e65_corner_pnp import detect_box, room_frame
from experiments.freereg_e65_corners.e65g_fine_ablation import render, icp_point_plane, pose_err

def _show(fig):
    from io import BytesIO
    from IPython.display import display, Image
    buf = BytesIO(); fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig); display(Image(data=buf.getvalue()))

P = load_pair(0); img, K, cloud = P['image'], P['K'], P['cloud']
H, W = img.shape[:2]
S = structural_edges(P); D = P['da3']; Dsen = P['depth']
P2 = N.ann_image(); A = N.ann_cloud(); E = N.ELEMENTS
print('pair 0:', P['tag'], ' cloud', cloud.shape, ' labels', len(S['planes']))
""")

md(r"""## ① 数据

RGB（color_295）、DA3 单目深度、传感器深度（只作评测参考）、点云在自己的相机平面里的投影。""")

code(r"""zc = cloud[:, 2]
uc = K[0, 0] * cloud[:, 0] / np.maximum(zc, 1e-6) + K[0, 2]
vc = K[1, 1] * cloud[:, 1] / np.maximum(zc, 1e-6) + K[1, 2]
okp = (zc > 0.1) & (uc >= 0) & (uc < W) & (vc >= 0) & (vc < H)
fig, ax = plt.subplots(2, 2, figsize=(15, 9))
ax[0,0].imshow(img); ax[0,0].set_title('RGB (frame 295)')
ax[0,1].imshow(D, cmap='turbo'); ax[0,1].set_title('DA3 depth')
ax[1,0].imshow(Dsen, cmap='turbo'); ax[1,0].set_title('sensor depth (evaluation only)')
ax[1,1].scatter(uc[okp], vc[okp], c=zc[okp], s=0.5, cmap='turbo')
ax[1,1].set_xlim(0, W); ax[1,1].set_ylim(H, 0); ax[1,1].set_aspect('equal')
ax[1,1].set_title('cloud in its OWN camera plane (no GT)')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); _show(fig)
print('cloud in-frustum %.1f%%' % (okp.mean() * 100))
""")

md(r"""## ② 图像侧成图

灰度、DA3 深度、25px 法向、**深度门控 25px 法向**、平面标签、标签边界分数、25px 侧平面角。
门控法向在轮廓 7px 带内与无门控中位差 28°、内部只差 0.08°——修掉“轮廓附近一小片别的颜色”。""")

code(r"""t0 = time.time(); Ng, plan_g, cnt, fb = normals_gated(D, K)
print('gated normals %.1fs, fallback %.3f' % (time.time() - t0, float(fb.mean())))
def _lab_rgb(L):
    rng = np.random.default_rng(7); pal = rng.integers(40, 255, size=(max(L.max() + 2, 2), 3), dtype=np.uint8)
    out = np.zeros(L.shape + (3,), np.uint8); m = L >= 0; out[m] = pal[L[m]]; return out
panels = [
    ('RGB', img, None), ('grey', cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB), None),
    ('DA3 depth', D, 'turbo'), ('25px normals', (S['N'] * 0.5 + 0.5), None),
    ('gated normals', (Ng * 0.5 + 0.5), None), ('plane labels', _lab_rgb(S['L']), None),
    ('label-boundary score', S['label_score'], 'inferno'), ('25px side angle', S['side'], 'viridis')]
fig, ax = plt.subplots(2, 4, figsize=(19, 8))
for a, (t, im, cm) in zip(ax.ravel(), panels):
    a.imshow(im, cmap=cm); a.set_title(t, fontsize=10); a.axis('off')
plt.tight_layout(); _show(fig)
""")

md(r"""## ③ 结构边：旧骨架 / 标签边界 / 类型化边 / 定向 NMS

- 旧骨架：25px 带（17px 宽）骨架化，盖沿完整但毛刺多；
- 标签边界：1px 干净，但盖沿短边缺失（盖顶与盖侧同标签）；
- 类型化：折棱（两侧有效）+ 轮廓（前景有效），盖沿恢复但会卷曲；
- 定向 NMS：按类型选方向 + 滞后，带宽压到 ~2px。""")

code(r"""sk_old = S['skeleton']
sk_lab = label_edges(S, Dsen)
jump = np.abs(D - ndi.minimum_filter(np.where(D > 0, D, np.inf), size=5)) > np.maximum(0.05, 0.05 * D)
sil = S['side_mask'] & (jump > 0)
cre = S['side_mask'] & ~sil
edge_typed = (sil & (D > 0)) | (cre & visible_gate(cre, Dsen))
sk_t = skeletonize(edge_typed)
sk_nms, theta, sil_m = oriented_nms(S['score'], S['N'], D)
uvL = P2[E['LB']['img']]
fig, ax = plt.subplots(1, 4, figsize=(22, 5))
for a, (t, sk, c) in zip(ax, (('old skeleton', sk_old, '#ff4444'), ('label boundary', sk_lab, '#ffcc00'),
                              ('typed crease+silhouette', sk_t, '#00ff66'), ('oriented NMS', sk_nms, '#00ccff'))):
    ov = img.copy(); ov[sk] = [int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
    a.imshow(ov); a.set_title('%s (%d px)' % (t, int(sk.sum())), fontsize=9); a.axis('off')
plt.tight_layout(); _show(fig)
ys_, xs_ = np.nonzero(sk_nms); tr_ = cKDTree(np.stack([xs_, ys_], 1))
for nm, (a_, b_) in (('left', (0, 1)), ('back', (1, 2)), ('right', (2, 3)), ('front', (3, 0))):
    ts = np.linspace(0, 1, 40); pts = uvL[a_] + ts[:, None] * (uvL[b_] - uvL[a_])
    dd, _ = tr_.query(pts)
    print('LB lid %-5s oriented-NMS coverage <=3px %.2f' % (nm, (dd <= 3).mean()))
""")

md(r"""## ④ 点云侧：原生平面、法向不连续、旋转观察

点云在原生相机帧；cldn 给法向不连续；绕 ROI 转 4 个方位可把掠射面变正面（旋转的价值）。""")

code(r"""from experiments.freereg_multiedge.channels import cloud_channels
Pnat = dict(cloud=cloud, K=K, T=np.eye(4), depth=np.zeros((H, W), np.float32), image=np.zeros((H, W, 3), np.uint8))
CH = cloud_channels(Pnat)
fig, ax = plt.subplots(1, 3, figsize=(19, 5))
ax[0].imshow(img); ax[0].set_title('RGB (reference)'); ax[0].axis('off')
ax[1].scatter(uc[okp], vc[okp], c=zc[okp], s=0.5, cmap='turbo'); ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0)
ax[1].set_title('cloud native plane'); ax[1].axis('off')
ax[2].imshow(CH['cldn'], cmap='inferno'); ax[2].set_title('cldn: normal discontinuity'); ax[2].axis('off')
plt.tight_layout(); _show(fig)
""")

md(r"""## ⑤ 元素与角点

顶面 = ROI 内最高的水平 RANSAC 平面 → 平面矫正矩形 → 4 顶角；底角按锥台先验落到地面。
下图左：图像检测的盖角点；右：点云 8 角点（实心检测 vs 空心参考）。""")

code(r"""up2, dfl2, e1b, e2b = room_frame(cloud)
def lid_quad(code):
    uv0 = P2[E[code]['img']]; cu, cv = int(uv0[:, 0].mean()), int(uv0[:, 1].mean())
    n0 = S['N'][cv, cu]; z0 = D[cv, cu]
    m = (np.abs(S['N'] @ n0) > 0.92) & (np.abs(D - z0) < 0.12) & (D > 0)
    li, _ = ndi.label(m, structure=np.ones((3, 3))); reg = li == li[cv, cu]
    er = ndi.binary_erosion(reg, np.ones((3, 3))); ys, xs = np.nonzero(reg & ~er)
    xy = np.stack([xs, ys], 1).astype(float)
    (cx, cy), (w, h), th = cv2.minAreaRect(xy.astype(np.float32))
    c_, s_ = np.cos(np.radians(th)), np.sin(np.radians(th))
    return np.array([[cx + c_ * a - s_ * b, cy + s_ * a + c_ * b]
                     for a, b in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]])

img_corners = {}; cloud_corners = {}
fig, ax = plt.subplots(1, 2, figsize=(17, 6))
ax[0].imshow(img); ax[1].scatter(uc[okp], vc[okp], s=0.5, c='#c8c8c8')
ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0); ax[1].set_aspect('equal')
for code, base, col in (('LB', 'LW', '#e6194b'), ('RB', 'RW', '#3cb44b')):
    img_corners[code] = lid_quad(code)
    c0 = A[E[code]['cld']].mean(0)
    t3, b3, _, _, _ = detect_box(cloud, c0, up2, dfl2, e1b, e2b)
    cloud_corners[code] = (t3, b3)
    ax[0].plot(img_corners[code][:, 0], img_corners[code][:, 1], 'o', color=col, ms=8)
    for X, mk in ((t3, 'o'), (b3, 's')):
        uu = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]; vv = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        ax[1].plot(uu, vv, mk, color=col, ms=8)
    for X, mk in ((A[E[code]['cld']], 'o'), (A[E[base]['cld']], 's')):
        uu = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]; vv = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        ax[1].plot(uu, vv, mk, color=col, ms=10, mfc='none')
ax[0].set_title('image: detected lid corners'); ax[0].axis('off')
ax[1].set_title('cloud native: detected 8 corners (filled) vs reference (open)'); ax[1].axis('off')
plt.tight_layout(); _show(fig)
""")

md(r"""## ⑥ 粗位姿（E14 质心）

质心 3D–3D + Umeyama（含尺度）。左图绿=解出位姿投影，红=GT（只作对照）。""")

code(r"""CODES = ['LB', 'RB', 'LW', 'RW', 'WC']
ni, nc, _, _, _ = E14.build('render', 0)
asg = M.match(ni, nc, CODES)
s0, R0, t0 = E14.fit_nodes(ni, nc, asg, CODES)
rre0, rte0, _ = M.pose_err(R0, t0, P['T'], s0)
def overlay(ax, s, R, t, title):
    Y = s * (cloud @ R.T) + t
    uu = K[0, 0] * Y[:, 0] / np.maximum(Y[:, 2], 1e-6) + K[0, 2]
    vv = K[1, 1] * Y[:, 1] / np.maximum(Y[:, 2], 1e-6) + K[1, 2]
    ok = (Y[:, 2] > 0.1) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    ax.imshow(img); ax.scatter(uu[ok], vv[ok], s=1.2, c='#00ff66', alpha=0.7)
    ax.set_title(title, fontsize=10); ax.axis('off')
fig, ax = plt.subplots(1, 2, figsize=(16, 5.4))
overlay(ax[0], s0, R0, t0, 'coarse: centroid  RRE %.2f  RTE %.3f' % (rre0, rte0))
Yg = cloud @ P['T'][:3, :3].T + P['T'][:3, 3]
ug = K[0, 0] * Yg[:, 0] / Yg[:, 2] + K[0, 2]; vg = K[1, 1] * Yg[:, 1] / Yg[:, 2] + K[1, 2]
ax[1].imshow(img); ax[1].scatter(ug, vg, s=1.2, c='#ff3355', alpha=0.6)
ax[1].set_title('GT pose (reference only)'); ax[1].axis('off')
plt.tight_layout(); _show(fig)
print('coarse: RRE %.2f  RTE %.3f' % (rre0, rte0))
""")

md(r"""## ⑦ 精位姿：冻结尺度 + 点-面 ICP（★ 最佳）

1. 粗位姿下取共同有效像素（排除深度跳变），`s = exp(median(log z_da3 − log z_cloud))` 冻结；
2. DA3 归一到米制，点-面 ICP 只优化 SE(3)，权重 = 1/z²（逆不确定度）。""")

code(r"""Dc0 = render(cloud, s0, R0, t0, K)
ok0 = (Dc0 > 0) & (D > 0)
jump0 = ndi.maximum_filter(D, 5) - ndi.minimum_filter(np.where(D > 0, D, np.inf), 5)
sel0 = ok0 & (jump0 <= 0.10)
s_fr = float(np.exp(np.median(np.log(D[sel0]) - np.log(Dc0[sel0]))))
print('frozen s = %.3f (n=%d)' % (s_fr, int(sel0.sum())))
Dm = D / s_fr
Nm, _, _ = da3_normals(Dm, K, win=13)
w = 1.0 / np.maximum(cloud[:, 2], 0.3) ** 2
Rf, tf = icp_point_plane(cloud, s0, R0, t0, Dm, Nm, K, iters=6, weights=w)
rre_f, rte_f, _ = M.pose_err(Rf, tf, P['T'], s0)
fig, ax = plt.subplots(1, 2, figsize=(16, 5.4))
overlay(ax[0], s0, R0, t0, 'coarse  %.2f deg / %.3f m' % (rre0, rte0))
overlay(ax[1], s0, Rf, tf, 'fine: frozen s + ICP  %.2f deg / %.3f m' % (rre_f, rte_f))
plt.tight_layout(); _show(fig)
print('fine: RRE %.2f  RTE %.3f' % (rre_f, rte_f))
""")

md(r"""## ⑧ 汇总

| 阶段 | RRE | RTE |
|---|---|---|
| 质心粗位姿（E14） | 7.24° | 0.257 m |
| **冻结尺度 + 点-面 ICP** | **2.51°** | **0.116 m** |
| 多初值 + 无 GT 选解 | 2.58° | 0.118 m |

限制：pair0 单对；元素节点来自人工标注（E14 条件基线）；0.116 m 仍高于 0.10 m 目标；
OBB 尺寸不优于平面矩形角点（E66），角点 split-half 重复性 8–15 mm 可用于加权。
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='return-freereg',
                                                     display_name='return-freereg',
                                                     language='python'),
                                     language_info=dict(name='python')),
          nbformat=4, nbformat_minor=5)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print('written', OUT, len(cells), 'cells')
