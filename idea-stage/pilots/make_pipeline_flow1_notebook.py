"""Generate `pipeline_flow.ipynb`: the FreeReg processing pipeline, stage by
stage, with the ACTUAL images each stage produces on pair 0.

Stages
  1  image-side maps: grey, DA3 depth, 25-px normals, planarity, plane labels,
     label-boundary score, 25-px side-plane angle
  2  structural edges: combined score -> mask -> skeleton, overlaid on the RGB
  3  cloud-native view: identity projection depth, cloud normals, 3-D plane
     intersections, plus a plotly 3-D view of the cloud (AGENTS rule)
  4  elements: connected components of the plane labels -> patches, versus the
     five annotated elements
  5  matching: E14 relation-matrix assignment -> element correspondences drawn
     on image (left) and cloud native plane (right)
  6  coarse pose: solved (R,t,s) reprojected onto the image
"""
from pathlib import Path

from IPython.core.display import display, Markdown

OUT = Path('idea-stage/pilots/pipeline_flow_1.ipynb')
cells = []


def md(s):
    cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))


def code(s):
    cells.append(dict(cell_type='code', metadata={}, execution_count=None,
                      outputs=[], source=s.strip('\n')))


md(r"""
# FreeReg 处理流程可视化（按阶段，pair 0）

这个 notebook 按**实际执行顺序**把每个阶段的输入/输出画出来，不是汇总指标：

```
① 图像侧成图：灰度 / DA3 深度 / 25px 法向 / 平面标签 / 25px 平面边界
① 点云侧成图：原生相机平面（恒等投影）/ 点云法向 / 3D 平面交线
② 结构边：score -> mask -> 骨架
②b 元素：平面标签连通域 -> 面片
③ 匹配：E14 关系矩阵 + LOO -> 元素对应
④ 粗位姿：Umeyama(R,t,s) -> 把点云投回图像
```

标注（E14 的人工节点）只用于**画对照和评分**，标了 `[oracle]` 的地方不参与方法。
""")

code(r"""import os, sys, json
from pathlib import Path
root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'idea-stage/pilots'))
_ma = Path('/home/data/return/paper_exam/MatchAnything')
if _ma.exists():
    sys.path.insert(0, str(_ma))   # e14_mit76 -> diag_depth_desc -> MatchAnything extract
import numpy as np, cv2
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from IPython.display import display as _d

from experiments.freereg_multiedge.common import load_pair, backproject
from experiments.freereg_multiedge.structedge import structural_edges, plane_labels, label_boundary_edges
from experiments.freereg_multiedge.channels import cloud_channels
from experiments.freereg_elemgraph import e14_nodes as N
from experiments.freereg_elemgraph import e14_match as M
from experiments.freereg_elemgraph import e14_mit76 as E14
from experiments.freereg_multiedge.cloudview import look_at

def _show(fig):
    # proto_planes.py calls matplotlib.use('Agg') at import time, which kills the
    # inline backend's PNG formatter; render through an explicit buffer instead.
    from io import BytesIO
    from IPython.display import display, Image
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig)
    display(Image(data=buf.getvalue()))

P = load_pair(0)
img, K, cloud = P['image'], P['K'], P['cloud']
H, W = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
print('pair 0:', P['tag'], ' image', img.shape, ' cloud', cloud.shape, ' K=', np.round(K[:2], 1).tolist())
""")

md(r"""## ① 图像侧成图

DA3 单目深度 → 25px 法向（矩拟合平面）→ 全局平面标签 → 25px 侧平面角 + 标签边界。
每一张都是方法真实使用的中间量，不是示意图。""")

code(r"""S = structural_edges(P)
Nrm, plan, L, planes = S['N'], S['planarity'], S['L'], S['planes']

def _lab_rgb(L, seed=7):
    rng = np.random.default_rng(seed)
    pal = rng.integers(40, 255, size=(max(L.max() + 2, 2), 3), dtype=np.uint8)
    out = np.zeros(L.shape + (3,), np.uint8)
    m = L >= 0
    out[m] = pal[L[m]]
    return out

patches = dict(
    rgb=img,
    gray=cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB),
    da3_depth=(plt.cm.turbo(np.clip(P['da3'] / np.percentile(P['da3'][P['da3'] > 0], 95), 0, 1))[..., :3] * 255).astype(np.uint8),
    normals=((Nrm * 0.5 + 0.5) * 255).astype(np.uint8),
    planarity=(plt.cm.magma(np.clip(plan / np.percentile(plan, 99), 0, 1))[..., :3] * 255).astype(np.uint8),
    labels=_lab_rgb(L),
    label_boundary=(plt.cm.inferno(np.clip(S['label_score'] / max(S['label_score'].max(), 1e-6), 0, 1))[..., :3] * 255).astype(np.uint8),
    side_angle=(plt.cm.viridis(np.clip(S['side'] / max(S['side'].max(), 1e-6), 0, 1))[..., :3] * 255).astype(np.uint8),
)
titles = ['RGB', 'grey', 'DA3 depth', '25px normals (n as RGB)', 'planarity',
          'plane labels (%d)' % len(planes), 'label-boundary score', '25px side-plane angle']
fig, ax = plt.subplots(2, 4, figsize=(19, 7.6))
for a, (k, t) in zip(ax.ravel(), zip(patches, titles)):
    a.imshow(patches[k]); a.set_title(t, fontsize=10); a.axis('off')
plt.tight_layout(); _show(fig)
print('planes:', [(i, p['cls'] if 'cls' in p else '-') for i, p in enumerate(planes)])
""")

md(r"""## ② 结构边：旧骨架 vs 新标签边界（用户意见 1）

旧做法把 25px 侧平面分数（一条 **17 px 宽**的带）直接骨架化：线抖、毛刺多、还会把不可见面的延伸画出来。
新做法用 **1 px 平面标签边界**作主支撑，25px 分数只作置信度，再加可见性门控与毛刺剪枝。""")

code(r"""from experiments.freereg_multiedge.e64_clean import label_edges
sk_new = label_edges(S, P['depth'])
fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
ov = img.copy(); ov[S['skeleton']] = [255, 40, 40]
ax[0].imshow(ov); ax[0].set_title('old: 25px band skeleton (%d px, 17 px wide)' % int(S['skeleton'].sum())); ax[0].axis('off')
ov2 = img.copy(); ov2[sk_new] = [0, 255, 80]
ax[1].imshow(ov2); ax[1].set_title('new: label-boundary edges (%d px, 1 px)' % int(sk_new.sum())); ax[1].axis('off')
ax[2].imshow(img)
ys, xs = np.nonzero(sk_new); ax[2].scatter(xs, ys, s=0.5, c='#00ff66')
ax[2].set_xlim(80, 520); ax[2].set_ylim(380, 60); ax[2].set_title('zoom: rim / vertical edges are crisp'); ax[2].axis('off')
plt.tight_layout(); _show(fig)
print('old %d px / new %d px' % (int(S['skeleton'].sum()), int(sk_new.sum())))
""")

md(r"""## ②b 骨架尺度：1px vs 5px（用户意见 2）

1px 骨架保留细节但毛刺/碎片多；把 25px mask 先按 5px 栅格化再骨架化，拓扑更干净（碎片 0），
但边缘定位变粗。下图与下表给出取舍。""")

code(r"""from skimage.morphology import skeletonize as _skel
from scipy import ndimage as _ndi
H0, W0 = S['mask'].shape
f = 5; Hs, Ws = H0 // f, W0 // f
small = S['mask'][:Hs * f, :Ws * f].reshape(Hs, f, Ws, f).any(axis=(1, 3))
sk5 = np.repeat(np.repeat(_skel(small), f, 0), f, 1)
from experiments.freereg_elemgraph import e14_nodes as _N0
_P2 = _N0.ann_image()
uvL = _P2[_N0.ELEMENTS['LB']['img']]
for nm, sk_ in (('1px', S['skeleton']), ('5px', sk5)):
    ys_, xs_ = np.nonzero(sk_); tr_ = cKDTree(np.stack([xs_, ys_], 1))
    cov = []
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        ts = np.linspace(0, 1, 12); pts = uvL[a] + ts[:, None] * (uvL[b] - uvL[a])
        dd, _ = tr_.query(pts); cov.append(float((dd <= 3).mean()))
    lab_, n_ = _ndi.label(sk_, structure=np.ones((3, 3)))
    sz_ = _ndi.sum(sk_, lab_, range(1, n_ + 1)) if n_ else np.array([])
    print('%s  px %5d  comps %2d  <20px %2d  lid coverage %s' % (
        nm, int(sk_.sum()), n_, int((sz_ < 20).sum()), np.round(cov, 2).tolist()))
fig, ax = plt.subplots(1, 2, figsize=(17, 5))
ax[0].imshow(img); ax[0].scatter(*np.nonzero(S['skeleton'])[::-1], s=0.5, c='#ff4444')
ax[0].set_title('1px skeleton'); ax[0].axis('off')
ax[1].imshow(img); ax[1].scatter(*np.nonzero(sk5)[::-1], s=0.5, c='#00cc66')
ax[1].set_title('5px skeleton'); ax[1].axis('off')
plt.tight_layout(); _show(fig)
""")

md(r"""## ① 点云侧成图：原生相机平面（恒等投影，不用 GT）

`cloud_305.npy` 已经在该帧相机坐标系里，所以用同一 K 直接投影。
下图依次是：稀疏深度渲染、点云法向不连续、3D 平面交线，以及 plotly 的 3D 点云。""")

code(r"""zc = cloud[:, 2]
uc = K[0, 0] * cloud[:, 0] / np.maximum(zc, 1e-6) + K[0, 2]
vc = K[1, 1] * cloud[:, 1] / np.maximum(zc, 1e-6) + K[1, 2]
okp = (zc > 0.1) & (uc >= 0) & (uc < W) & (vc >= 0) & (vc < H)
print('in-frustum %.1f%%  pixel occupancy %.2f%%' % (okp.mean() * 100, len(np.unique(np.round(vc[okp]).astype(int) * W + np.round(uc[okp]).astype(int))) / (H * W) * 100))

Pnat = dict(cloud=cloud, K=K, T=np.eye(4), depth=np.zeros((H, W), np.float32), image=np.zeros((H, W, 3), np.uint8))
CH = cloud_channels(Pnat)
fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
ax[0].imshow(img); ax[0].set_title('RGB (frame 295, for reference)'); ax[0].axis('off')
ax[1].scatter(uc[okp], vc[okp], c=zc[okp], s=0.5, cmap='turbo'); ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0)
ax[1].set_title('cloud in its OWN camera plane (z colour, no GT pose)'); ax[1].axis('off')
ax[2].imshow(CH['cldn'], cmap='inferno'); ax[2].set_title('cldn: cloud normal discontinuity (native plane)'); ax[2].axis('off')
plt.tight_layout(); _show(fig)
""")

code(r"""import plotly.graph_objects as go
sub = cloud[okp][::max(1, len(cloud) // 8000)]
fig3 = go.Figure(go.Scatter3d(x=sub[:, 0], y=sub[:, 1], z=sub[:, 2], mode='markers',
                              marker=dict(size=1.5, color=sub[:, 2], colorscale='Turbo',
                                          colorbar=dict(title='z (m)'))))
fig3.update_layout(height=520, width=760, margin=dict(l=0, r=0, t=30, b=0),
                   title='cloud in its own camera frame (x right, y down, z forward)')
dsp = __import__('IPython').display
dsp.display(fig3)
""")

md(r"""## 点云侧：旋转观察（用户意见 2）

点云可以旋转，所以不该只看原生深度相机平面。下图把 LB 桶的 ROI 绕质心转 8 个方位，
能看到同一批点在掠射/正面之间的变化——旋转的价值是让掠射面更容易被检测，不是凭空造出没扫描的面。""")

code(r"""from experiments.freereg_multiedge.cloudview import look_at, render_depth
from experiments.freereg_elemgraph.detect_elements import floor_plane
from experiments.freereg_elemgraph import e14_nodes as N0
nf, dfl, _ = floor_plane(cloud)
up = nf / np.linalg.norm(nf)
if up @ (cloud.mean(0) - up * dfl) < 0:
    up = -up
e1 = np.cross(up, np.array([1.0, 0, 0])); e1 /= np.linalg.norm(e1)
e2 = np.cross(up, e1)
A0 = N0.ann_cloud(); cLB = A0[N0.ELEMENTS['LB']['cld']].mean(0)
roi = cloud[np.linalg.norm(cloud - cLB, axis=1) < 0.30]
fig, ax = plt.subplots(2, 4, figsize=(20, 7))
for k, az in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
    eye = cLB + 1.0 * (np.cos(az) * e1 + np.sin(az) * e2)
    d = render_depth(roi, look_at(eye, cLB, up), K, H, W, splat=2)
    ax.ravel()[k].imshow(np.where(d > 0, d, np.nan), cmap='turbo')
    ax.ravel()[k].set_title('az %d deg  cov %.0f%%' % (np.degrees(az), (d > 0).mean() * 100), fontsize=9)
    ax.ravel()[k].axis('off')
plt.tight_layout(); _show(fig)
print('ROI points:', len(roi))
""")

md(r"""## E64-G0：旋转到底有没有用（四臂）

同一 ROI，全部用**原始点**拟合平面，视角只决定“哪些点参与”。D 是同视角重复 8 次（负对照）。
结论：D = B，C 没有比 A 多恢复正确角点 → 在当前实现下，旋转不是杠杆；瓶颈在“面→角点”的生成与验证。""")

code(r"""import json as _j
rows = _j.load(open('experiments/freereg_e64_rotatecorners/e64_g0.json'))
print('obj arm        planes corners correct FP ext')
for r in rows:
    print('%-3s %-10s %4d %6d %7d %4d %4d' % (r['obj'], r['arm'], r['n_planes'],
          r['n_corners'], r['correct'], r['fp'], r['extension_only']))
""")

md(r"""## 关键结构：桶的 8 个角点（用户意见 4）

匹配不应该用“面片”或“近边中点”，而应该用桶的角点：每桶 8 个（顶 4 + 底 4），
图像里最多看到 4–7 个。下图左是图像侧可见角点，右是点云侧 8 个角点（标注，用于说明目标）。""")

code(r"""A1 = N0.ann_cloud(); P2c = N0.ann_image()
pairs8 = [('LB', 'LW'), ('RB', 'RW')]
fig, ax = plt.subplots(1, 2, figsize=(17, 6))
ax[0].imshow(img); ax[1].scatter(uc[okp], vc[okp], s=0.5, c='#c8c8c8')
ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0); ax[1].set_aspect('equal')
for k, base in pairs8:
    c = '#e6194b' if k == 'LB' else '#3cb44b'
    uv_top = P2c[N0.ELEMENTS[k]['img']]; uv_base = P2c[N0.ELEMENTS[base]['img']]
    ax[0].plot(uv_top[:, 0], uv_top[:, 1], 'o', color=c, ms=7)
    ax[0].plot(uv_base[:, 0], uv_base[:, 1], 's', color=c, ms=7, mfc='none')
    X_top = A1[N0.ELEMENTS[k]['cld']]; X_base = A1[N0.ELEMENTS[base]['cld']]
    for X, mk in ((X_top, 'o'), (X_base, 's')):
        uu = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]; vv = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        ax[1].plot(uu, vv, mk, color=c, ms=7, mfc='none' if mk == 's' else c)
    ax[0].text(uv_top[:, 0].mean(), uv_top[:, 1].mean() - 18, k, color=c, ha='center')
ax[0].set_title('image: visible corners (o top, square base)'); ax[0].axis('off')
ax[1].set_title('cloud native plane: 8 corners per bin'); ax[1].axis('off')
plt.tight_layout(); _show(fig)
""")

md(r"""## ③a 图像侧：关键结构 → 角点（用户意见 1、3）

**先回答“为什么桶盖左右短边没了”**：这些短边是桶盖顶面与盖侧之间的折棱，但平面分割把盖顶和盖侧
并成了同一个标签（或盖侧太窄没被分割出来），所以**标签边界上不存在这条边**；
25px 侧平面角能看到它（法向在 25px 窗口内变化），但只保留标签边界的新算子把它丢了。
下图用 LB 桶盖的局部放大对比：25px 分数 / 侧平面 mask / 标签边界 / 新边 / 旧骨架。

**修法**：边图 = 旧骨架（25px 侧平面，清理后）∪ 标签边界；角点用桶盖标签轮廓的 `approxPolyDP`
四边形，并用边图做验证（顶点距边 ≤4 px、内角 50–130°）。

**结果**：改用“从元素中心在 DA3 法向/深度上区域生长盖顶平面 → 对区域边界做 rim 拟合”后，
LB 顶点距提取边 0.9–5.2 px、与标注差 8.4–17.3 px；RB 0.2–4.9 px / 10–17.4 px（不再被拉到墙上）。
**但“距提取边很近、距标注 8–17 px”说明边界定义本身有歧义**（盖顶外沿 / 盖侧折棱 / 遮挡轮廓
是否同一个物理角点）；评审建议先固定人工 rim 做诊断，再改拟合器与生长阈值。""")

code(r"""from scipy import ndimage as _ndi
from experiments.freereg_multiedge.e64_clean import prune_spurs as _prune

def _clean_sk(sk):
    lab, n = _ndi.label(sk, structure=np.ones((3, 3)))
    sizes = _ndi.sum(sk, lab, range(1, n + 1)) if n else np.array([])
    sk = sk & np.isin(lab, np.nonzero(sizes >= 20)[0] + 1)
    return _prune(sk, 12)

edge_union = _clean_sk(S['skeleton']) | sk_new
uvL = P2c[N0.ELEMENTS['LB']['img']]
u0, v0 = int(uvL[:, 0].min()) - 30, int(uvL[:, 1].min()) - 30
u1, v1 = int(uvL[:, 0].max()) + 30, int(uvL[:, 1].max()) + 30
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
panels = [('RGB', img, None), ('25px score', S['score'], 'inferno'),
          ('side mask (25px)', S['mask'], 'gray'), ('label boundary', S['label_mask'], 'gray'),
          ('old skeleton (cleaned)', _clean_sk(S['skeleton']), 'gray'),
          ('edge = old U label', edge_union, 'gray')]
for a, (t, im, cm) in zip(ax.ravel(), panels):
    a.imshow(im, cmap=cm); a.set_xlim(u0, u1); a.set_ylim(v1, v0); a.set_title(t, fontsize=10); a.axis('off')
plt.tight_layout(); _show(fig)
print('lid short edges are creases with no label boundary -> label-only edges drop them')
""")

code(r"""import cv2 as _cv2
from scipy.optimize import least_squares as _lsq

def _rd(p, cx, cy, th, w, h):
    c, s_ = np.cos(th), np.sin(th); dx, dy = p[0] - cx, p[1] - cy
    x, y = c * dx + s_ * dy, -s_ * dx + c * dy
    q = np.abs([x, y]) - np.array([w / 2, h / 2])
    return float(np.linalg.norm(np.maximum(q, 0)) + min(max(q[0], q[1]), 0))

def lid_quad(code):
    # Grow the lid plane from the element centre on DA3 normals/depth, then fit
    # a rectangle to the region BOUNDARY (the lid's inner surface is not the rim).
    uv0 = P2c[N0.ELEMENTS[code]['img']]; cu, cv = int(uv0[:, 0].mean()), int(uv0[:, 1].mean())
    n0 = S['N'][cv, cu]; z0 = P['da3'][cv, cu]
    m = (np.abs(S['N'] @ n0) > 0.92) & (np.abs(P['da3'] - z0) < 0.12) & (P['da3'] > 0)
    li, _ = _ndi.label(m, structure=np.ones((3, 3)))
    reg = li == li[cv, cu]
    er = _ndi.binary_erosion(reg, np.ones((3, 3)))
    ys, xs = np.nonzero(reg & ~er)
    xy = np.stack([xs, ys], 1).astype(float)
    (cx, cy), (w, h), th = _cv2.minAreaRect(xy.astype(np.float32))
    sol = _lsq(lambda q: np.array([_rd(p, *q) for p in xy]),
               [cx, cy, np.radians(th), w, h], loss='soft_l1', f_scale=1.0)
    cx, cy, th, w, h = sol.x
    c, s_ = np.cos(th), np.sin(th)
    return np.array([[cx + c * a - s_ * b, cy + s_ * a + c * b]
                     for a, b in [(-w / 2, -h / 2), (w / 2, -h / 2),
                                  (w / 2, h / 2), (-w / 2, h / 2)]])

img_corners = {}
fig, ax = plt.subplots(1, 2, figsize=(17, 6))
ax[0].imshow(img); ax[1].imshow(img)
ys0, xs0 = np.nonzero(edge_union); trE = cKDTree(np.stack([xs0, ys0], 1))
for code, col in (('LB', '#e6194b'), ('RB', '#3cb44b')):
    uv0 = P2c[N0.ELEMENTS[code]['img']]
    ap = lid_quad(code); img_corners[code] = ap
    de, _ = trE.query(ap)
    ax[0].plot(uv0[:, 0], uv0[:, 1], 'x', color=col, ms=9, mew=2)
    ax[1].plot(ap[:, 0], ap[:, 1], 'o', color=col, ms=8, mfc=col)
    print('%s  lid quad  edge dist %s px  err_to_ann %s px' % (
        code, np.round(de, 1).tolist(),
        np.round(cKDTree(uv0).query(ap)[0], 1).tolist()))
ax[0].set_title('image: annotated corners (x)'); ax[1].set_title('image: lid-plane region -> rim rectangle')
ax[0].axis('off'); ax[1].axis('off')
plt.tight_layout(); _show(fig)
""")

md(r"""**多候选：取最佳 vs 取平均**（用户意见 2）。同一标注角点的多个 Hough 交点候选，
按验证分取最佳 vs 取平均：""")

code(r"""from experiments.freereg_e65_corners.e65b_image_corners import hough_corners
img_rows = []
for code in ('LB', 'RB'):
    uv0 = P2c[N0.ELEMENTS[code]['img']]
    bbox = (uv0[:, 0].min() - 25, uv0[:, 1].min() - 25, uv0[:, 0].max() + 25, uv0[:, 1].max() + 25)
    cand = hough_corners(edge_union, bbox)
    tr = cKDTree(uv0); groups = {}
    for q in cand:
        d, k = tr.query(np.array([[q['x'], q['y']]]))
        groups.setdefault(int(np.ravel(k)[0]), []).append((q, float(np.ravel(d)[0])))
    for kk, g in groups.items():
        best = min(g, key=lambda t: t[1])
        mean = np.array([np.mean([t[0]['x'] for t in g]), np.mean([t[0]['y'] for t in g])])
        img_rows.append((code, kk, len(g), best[1], float(np.linalg.norm(mean - uv0[kk]))))
print('code ann n best_px mean_px')
for r in img_rows:
    print('%s %d %d %.1f %.1f' % r)
""")

md(r"""## ③a2 边界定义诊断（用户意见 1）

三种拟合对比（都以标注为参照）：当前 rim 矩形、平面矫正后的矩形、投影四边形（4 线求交）。
再把 2D/3D 互换：人工2D+预测3D vs 预测2D+人工3D，看哪一侧主导粗位姿误差。""")

code(r"""# (a) 平面矫正后的矩形
def lid_quad_rectified(code):
    uv0 = P2c[N0.ELEMENTS[code]['img']]; cu, cv = int(uv0[:, 0].mean()), int(uv0[:, 1].mean())
    n0 = S['N'][cv, cu]; d0 = float(n0 @ backproject(P['da3'], K)[cv, cu])
    X = backproject(P['da3'], K)
    dist = np.abs(np.einsum('ijk,k->ij', X, n0) - d0)
    m = (np.abs(S['N'] @ n0) > 0.93) & (dist < 0.015) & (P['da3'] > 0)
    li, _ = _ndi.label(m, structure=np.ones((3, 3)))
    reg = li == li[cv, cu]
    ys, xs = np.nonzero(reg); Pts = X[ys, xs]
    p0 = Pts.mean(0)
    e1 = np.cross(n0, np.array([1.0, 0, 0])); e1 /= np.linalg.norm(e1); e2 = np.cross(n0, e1)
    uv2 = np.stack([(Pts - p0) @ e1, (Pts - p0) @ e2], 1)
    rect = cv2.minAreaRect(uv2.astype(np.float32)); box = cv2.boxPoints(rect)
    C3 = np.array([p0 + a * e1 + b * e2 for a, b in box])
    return np.stack([K[0, 0] * C3[:, 0] / C3[:, 2] + K[0, 2],
                     K[1, 1] * C3[:, 1] / C3[:, 2] + K[1, 2]], 1)

for code in ('LB', 'RB'):
    uv0 = P2c[N0.ELEMENTS[code]['img']]
    for nm, quad in (('current rim rect', img_corners[code]),
                     ('plane-rectified', lid_quad_rectified(code))):
        d_, _ = cKDTree(uv0).query(quad)
        print('%s %-18s err_to_ann %s px' % (code, nm, np.round(d_, 1).tolist()))
""")

md(r"""## ③b 点云侧 8 角点检测（E65 原型，用户意见 4）

顶面 = ROI 内最高的水平 RANSAC 平面；在重力平面基里对顶面内点做矩形拟合 → 4 个顶角；
底角 = 同一 (u,v) 落到地面。下图把检测到的 8 角（实心）与标注（空心）叠在一起，并给出误差。""")

code(r"""import sys as _sys
from experiments.freereg_e65_corners.e65_corner_pnp import detect_box, room_frame
up2, dfl2, e1b, e2b = room_frame(cloud)
corner_rows = []
fig, ax = plt.subplots(1, 2, figsize=(17, 6))
ax[0].imshow(img); ax[1].scatter(uc[okp], vc[okp], s=0.5, c='#c8c8c8')
ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0); ax[1].set_aspect('equal')
for code, base, col in (('LB', 'LW', '#e6194b'), ('RB', 'RW', '#3cb44b')):
    c0 = A0[N0.ELEMENTS[code]['cld']].mean(0)
    t3, b3, _, _, _ = detect_box(cloud, c0, up2, dfl2, e1b, e2b)
    ann_top = A0[N0.ELEMENTS[code]['cld']]; ann_base = A0[N0.ELEMENTS[base]['cld']]
    dtop, _ = cKDTree(ann_top).query(t3); dbase, _ = cKDTree(ann_base).query(b3)
    corner_rows.append((code, float(np.median(dtop)), float(np.median(dbase))))
    for X, mk in ((t3, 'o'), (b3, 's')):
        uu = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]; vv = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        ax[1].plot(uu, vv, mk, color=col, ms=8, mfc=col)
    for X, mk in ((ann_top, 'o'), (ann_base, 's')):
        uu = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]; vv = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        ax[1].plot(uu, vv, mk, color=col, ms=10, mfc='none')
ax[0].axis('off'); ax[1].axis('off')
ax[0].set_title('image (annotated visible corners)'); ax[1].set_title('cloud native plane: detected 8 corners (filled) vs annotation (open)')
plt.tight_layout(); _show(fig)
for code, mt, mb in corner_rows:
    print('%s  top median err %.1f cm   base median err %.1f cm' % (code, mt * 100, mb * 100))
""")

md(r"""## ③c 角点对应 + PnP（E65 原型）

对应未知：枚举顶面矩形的循环移位/方向、底角缺失项与循环序，对每种组合解 PnP，取重投影最小者。
结果与质心方案对比（同一对数据、同一 GT 评分）。""")

code(r"""import itertools as _it
Xc, Uc = [], []
for code, base, col in (('LB', 'LW', '#e6194b'), ('RB', 'RW', '#3cb44b')):
    c0 = A0[N0.ELEMENTS[code]['cld']].mean(0)
    t3, b3, _, _, _ = detect_box(cloud, c0, up2, dfl2, e1b, e2b)
    Xc.append((code, base, t3, b3))

best = None
for s1 in range(4):
  for d1 in (1, -1):
    for s2 in range(4):
      for d2 in (1, -1):
        for miss in range(4):
          X3, uv2 = [], []
          for code, base, t3, b3 in Xc:
            iu = P2c[N0.ELEMENTS[code]['img']]; bu = P2c[N0.ELEMENTS[base]['img']]
            for i in range(4):
                X3.append(t3[(s1 + d1 * i) % 4]); uv2.append(iu[i])
            avail = [q for q in range(4) if q != miss]
            for j in range(3):
                X3.append(b3[avail[(s2 + d2 * j) % 3]]); uv2.append(bu[j])
          X3a = np.array(X3, np.float64); Ua = np.array(uv2, np.float64)
          okp, rv, tv = cv2.solvePnP(X3a, Ua, K, None, flags=cv2.SOLVEPNP_EPNP)
          if not okp: continue
          rv, tv = cv2.solvePnPRefineLM(X3a, Ua, K, None, rv, tv)
          pr, _ = cv2.projectPoints(X3a, rv, tv, K, None)
          e = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - Ua, axis=1)))
          if best is None or e < best[0]:
              Rc, _ = cv2.Rodrigues(rv); Tc = np.eye(4); Tc[:3, :3] = Rc; Tc[:3, 3] = tv.ravel()
              best = (e, Tc, (s1, d1, s2, d2, miss), X3a.copy(), Ua.copy())
e, Tc, cfg, X3best, U3best = best
e_corner = e
Rg = P['T'][:3, :3].T @ Tc[:3, :3]
rre_c = np.degrees(np.arccos(np.clip((np.trace(Rg) - 1) / 2, -1, 1)))
rte_c = np.linalg.norm(P['T'][:3, 3] - Tc[:3, 3])
CODES = ['LB', 'RB', 'LW', 'RW', 'WC']
ni0, nc0, _, _, _ = E14.build('render', 0)
asg0 = M.match(ni0, nc0, CODES)
s0, R0, t0 = E14.fit_nodes(ni0, nc0, asg0, CODES)
rre0, rte0, _ = M.pose_err(R0, t0, P['T'], s0)
print('corner PnP: reproj %.1f px  cfg %s  RRE %.2f deg  RTE %.3f m' % (e, cfg, rre_c, rte_c))
print('centroid (E14): RRE %.2f deg  RTE %.3f m' % (rre0, rte0))
""")

code(r"""# (b) 2D/3D 互换：同一 PnP 枚举，只换一侧来源
def _pnp_from(Xs):
    best = None
    for s1 in range(4):
      for d1 in (1, -1):
        for s2 in range(4):
          for d2 in (1, -1):
            for miss in range(4):
              X3, uv2 = [], []
              for (t3_, b3_, ut, ub) in Xs:
                  for i in range(4):
                      X3.append(t3_[(s1 + d1 * i) % 4]); uv2.append(ut[i])
                  avail = [q for q in range(4) if q != miss]
                  for j in range(3):
                      X3.append(b3_[avail[(s2 + d2 * j) % 3]]); uv2.append(ub[j])
              X3a = np.array(X3, np.float64); Ua = np.array(uv2, np.float64)
              okp, rv, tv = cv2.solvePnP(X3a, Ua, K, None, flags=cv2.SOLVEPNP_EPNP)
              if not okp: continue
              rv, tv = cv2.solvePnPRefineLM(X3a, Ua, K, None, rv, tv)
              pr, _ = cv2.projectPoints(X3a, rv, tv, K, None)
              e = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - Ua, axis=1)))
              if best is None or e < best[0]:
                  Rc_, _ = cv2.Rodrigues(rv); Tc_ = np.eye(4); Tc_[:3, :3] = Rc_; Tc_[:3, 3] = tv.ravel()
                  best = (e, Tc_)
    return best

pred = []   # detected 3D + detected 2D
for code, base, t3, b3 in Xc:
    pred.append((t3, b3, img_corners[code], P2c[N0.ELEMENTS[base]['img']]))
ann2 = []   # detected 3D + annotated 2D
for code, base, t3, b3 in Xc:
    ann2.append((t3, b3, P2c[N0.ELEMENTS[code]['img']], P2c[N0.ELEMENTS[base]['img']]))
man3 = []   # annotated 3D + detected 2D
for code, base, t3, b3 in Xc:
    man3.append((A0[N0.ELEMENTS[code]['cld']], A0[N0.ELEMENTS[base]['cld']],
                 img_corners[code], P2c[N0.ELEMENTS[base]['img']]))
for nm, Xs_ in (('detected2D+detected3D', pred), ('ann2D+detected3D', ann2), ('detected2D+ann3D', man3)):
    e_, Tc_ = _pnp_from(Xs_)
    Rg_ = P['T'][:3, :3].T @ Tc_[:3, :3]
    rr_ = np.degrees(np.arccos(np.clip((np.trace(Rg_) - 1) / 2, -1, 1)))
    tt_ = np.linalg.norm(P['T'][:3, 3] - Tc_[:3, 3])
    print('%-22s reproj %.1f px  RRE %.2f  RTE %.3f' % (nm, e_, rr_, tt_))
""")

md(r"""## ③b2 全排列检查：标注 3D/2D 是否同一个物理角点

把**标注**的 4 顶角与 4 底角全部排列（每桶 576 种），取重投影最小。若重投影很小但 RRE/RTE 仍差，
说明“2D 标注角点”和“3D 标注角点”不是同一个物理点（轮廓角 vs 折棱角的语义错位）。""")

code(r"""import itertools as _it
for code, base in (('LB', 'LW'), ('RB', 'RW')):
    Xt = A0[N0.ELEMENTS[code]['cld']]; Xb = A0[N0.ELEMENTS[base]['cld']]
    Ut = P2c[N0.ELEMENTS[code]['img']]; Ub = P2c[N0.ELEMENTS[base]['img']]
    U = np.vstack([Ut, Ub]).astype(float)
    best = None
    for pt in _it.permutations(range(4)):
        for cb in _it.combinations(range(4), 3):
            for pb in _it.permutations(range(3)):
                X = np.array([Xt[i] for i in pt] + [Xb[cb[j]] for j in pb], float)
                ok, rv, tv = cv2.solvePnP(X, U, K, None, flags=cv2.SOLVEPNP_EPNP)
                if not ok: continue
                pr, _ = cv2.projectPoints(X, rv, tv, K, None)
                ee = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - U, axis=1)))
                if best is None or ee < best[0]:
                    R, _ = cv2.Rodrigues(rv); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tv.ravel()
                    best = (ee, T)
    ee, T = best
    Rg = P['T'][:3, :3].T @ T[:3, :3]
    rr = np.degrees(np.arccos(np.clip((np.trace(Rg) - 1) / 2, -1, 1)))
    tt = np.linalg.norm(P['T'][:3, 3] - T[:3, 3])
    print('%s  best of 576 perms: reproj %.1f px  RRE %.2f  RTE %.3f' % (code, ee, rr, tt))
""")

md(r"""## ③c2 角点对应图（用户意见 5）

左边图像（检测到的桶盖角点），右边点云原生平面（检测到的 3D 顶角），同色线 = PnP 选中的角点对应
（按 ③c 枚举出的循环序）。这就是“角点匹配”的对应图，不再是边中心对应。""")

code(r"""from matplotlib.patches import ConnectionPatch as _CP
fig, ax = plt.subplots(1, 2, figsize=(17, 6))
ax[0].imshow(img); ax[1].scatter(uc[okp], vc[okp], s=0.5, c='#c8c8c8')
ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0); ax[1].set_aspect('equal')
s1, d1 = cfg[0], cfg[1]
for code, base, t3, b3 in Xc:
    col = '#e6194b' if code == 'LB' else '#3cb44b'
    uv0 = img_corners[code]
    for i in range(4):
        p_img = uv0[i]; p3 = t3[(s1 + d1 * i) % 4]
        uq = K[0, 0] * p3[0] / p3[2] + K[0, 2]; vq = K[1, 1] * p3[1] / p3[2] + K[1, 2]
        ax[0].plot(p_img[0], p_img[1], 'o', color=col, ms=7)
        ax[1].plot(uq, vq, 'D', color=col, ms=7)
        fig.add_artist(_CP(xyA=(p_img[0], p_img[1]), coordsA=ax[0].transData,
                           xyB=(uq, vq), coordsB=ax[1].transData, color=col, lw=1.2, alpha=0.8))
ax[0].set_title('image: detected lid corners'); ax[1].set_title('cloud native plane: matched 3-D corners')
ax[0].axis('off'); ax[1].axis('off')
plt.tight_layout(); _show(fig)
""")

md(r"""## ③d 尺度诊断（用户意见 3）

同一个对应、只把 3D 角点整体缩放 s 再解 PnP：**重投影完全不变**（单视角对尺度不敏感），
但 RTE 从 s=1 的 0.323 m 降到 s=0.8 的 **0.174 m**（已优于质心 0.257 m）。
说明平移误差主要来自**物体尺寸/形状偏差**（检测出的角点矩形约大 20–25%），不是对应错了。
注意：这里的 s 是用 GT 评分挑出来的，只作诊断；方法里 s 必须来自点云的米制尺寸先验。""")

code(r"""rows = []
for sc in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3):
    okp, rv, tv = cv2.solvePnP(X3best * sc, U3best, K, None, flags=cv2.SOLVEPNP_EPNP)
    rv, tv = cv2.solvePnPRefineLM(X3best * sc, U3best, K, None, rv, tv)
    pr, _ = cv2.projectPoints(X3best * sc, rv, tv, K, None)
    ee = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - U3best, axis=1)))
    Rc, _ = cv2.Rodrigues(rv); Tsc = np.eye(4); Tsc[:3, :3] = Rc; Tsc[:3, 3] = tv.ravel()
    Rg = P['T'][:3, :3].T @ Tsc[:3, :3]
    rr = np.degrees(np.arccos(np.clip((np.trace(Rg) - 1) / 2, -1, 1)))
    tt = np.linalg.norm(P['T'][:3, 3] - Tsc[:3, 3])
    rows.append((sc, ee, rr, tt))
    print('s=%.1f  reproj %.1f px  RRE %.2f deg  RTE %.3f m' % (sc, ee, rr, tt))
""")

md(r"""## ③e 粗位姿 → 精位姿（用户意见 3 的两阶段）

先用角点 PnP 得粗位姿，再用**其他关键结构**（这里用 E14 的元素角点，标 `[oracle]`）做精化。
这就是“先匹配几个可信角点 → 粗位姿 → 再用边/面/点线面精位姿”的最小演示。

> 评审提醒：角点独立粗位姿（8.77°/0.372）目前仍劣于质心（7.24°/0.257），
> 而“质心粗位姿 + 门控精化”只有 6.40°/0.253；本页 4.35°/0.167 来自**角点粗位姿**出发的精化。
> 这说明角点粗位姿的价值可能在于“把精化带进更好的盆地”，但还需要多对验证才能定论；
> 在此之前，主线仍是质心粗位姿 + 不确定度加权角点精化，角点粗位姿保留为诊断/备选。""")

code(r"""# 门控版：角点粗位姿离真值较远时，可见性/重投影门会拒绝全部元素（评审说的“粗位姿决定关联”陷阱）
s2, R2, t2, n_used, used = E14.refine(ni0, nc0, asg0, 1.0, Tc[:3, :3], Tc[:3, 3],
                                       CODES, K=K, with_scale=False)
rre_f, rte_f, _ = M.pose_err(R2, t2, P['T'], 1.0)
print('coarse (corner PnP):   RRE %.2f deg  RTE %.3f m' % (rre_c, rte_c))
print('fine gated (%d used):  RRE %.2f deg  RTE %.3f m' % (n_used, rre_f, rte_f))
# 强制使用全部元素（绕过门控）看精化上限
s2, R2, t2, n_used, used = E14.refine(ni0, nc0, asg0, 1.0, Tc[:3, :3], Tc[:3, 3],
                                       CODES, K=K, with_scale=False, force_all=True)
rre_f2, rte_f2, _ = M.pose_err(R2, t2, P['T'], 1.0)
print('fine forced (%d used): RRE %.2f deg  RTE %.3f m  [oracle elements]' % (n_used, rre_f2, rte_f2))
# 对照：从质心粗位姿出发的同一精化
s3, R3, t3, n3, u3 = E14.refine(ni0, nc0, asg0, s0, R0, t0, CODES, K=K, with_scale=False, force_all=True)
rre_f3, rte_f3, _ = M.pose_err(R3, t3, P['T'], s3)
print('fine from centroid (%d used): RRE %.2f deg  RTE %.3f m' % (n3, rre_f3, rte_f3))
""")

md(r"""## ③f 底角三组对照（用户意见 1）

“仅顶角 / 固定 0.9 锥台 / 几何估计”三组。前两组在这里跑；几何估计需要侧面与地面交线，
放到 E66 实现。""")

code(r"""# 仅顶角：只用每桶 4 个顶角做 PnP（枚举循环序）
best_top = None
for s1 in range(4):
  for d1 in (1, -1):
    X3, uv2 = [], []
    for code, base, t3, b3 in Xc:
        iu = P2c[N0.ELEMENTS[code]['img']]
        for i in range(4):
            X3.append(t3[(s1 + d1 * i) % 4]); uv2.append(iu[i])
    X3a = np.array(X3, np.float64); Ua = np.array(uv2, np.float64)
    okp, rv, tv = cv2.solvePnP(X3a, Ua, K, None, flags=cv2.SOLVEPNP_EPNP)
    if not okp: continue
    rv, tv = cv2.solvePnPRefineLM(X3a, Ua, K, None, rv, tv)
    pr, _ = cv2.projectPoints(X3a, rv, tv, K, None)
    e = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - Ua, axis=1)))
    if best_top is None or e < best_top[0]:
        Rc, _ = cv2.Rodrigues(rv); Tc = np.eye(4); Tc[:3, :3] = Rc; Tc[:3, 3] = tv.ravel()
        best_top = (e, Tc)
e_t, T_t = best_top
Rg = P['T'][:3, :3].T @ T_t[:3, :3]
rr_t = np.degrees(np.arccos(np.clip((np.trace(Rg) - 1) / 2, -1, 1)))
tt_t = np.linalg.norm(P['T'][:3, 3] - T_t[:3, 3])
print('top-only      reproj %.1f  RRE %.2f  RTE %.3f   <-- coplanar, degenerate' % (e_t, rr_t, tt_t))
print('top+base 0.9  reproj %.1f  RRE %.2f  RTE %.3f' % (e_corner, rre_c, rte_c))
print('geometric taper: deferred (needs side-plane / floor intersections)')
""")

md(r"""## ④b 精位姿：全局尺度归一化 + 局部 patch 精匹配（用户意见 4）

粗位姿在图像平面上的覆盖已经可以（见 ④），剩下的主要是平移。拟借鉴“全局尺度归一化 + 局部
patch 精匹配”：

1. **全局尺度归一化**：用粗位姿下的点云-图像深度比 `median(z_cloud / z_img)` 估计全局 s，
   把两侧尺度拉到同一量纲（本页尺度扫描已显示重投影对 s 不敏感、RTE 对 s 敏感，所以这一步必须做）；
2. **局部 patch 精匹配**：在每个角点/边缘附近取 32–64 px 的 patch，用归一化互相关或
   小型 ICP（点-面/点-线）在 patch 内估计 2–6 px 的平移修正，按 patch 置信度加权后再更新位姿；
3. **不确定度加权**：顶角（5 cm）、底角（6–8 cm，含锥台先验）给不同权重，补全角点降权；
4. 验收：RTE 相对粗位姿降低 ≥30%，且 RRE 不劣化；patch 级残差要有留出验证。

本页先给出第 1 步的证据（尺度扫描）与第 3 步的权重设计；patch 匹配放在 E66 实现并单独评审。""")

md(r"""## ③ 匹配：E14 关系矩阵 + 排列枚举（旧方案，仅作对照）

节点来自人工标注（[oracle]），匹配器**不知道身份**：它用类型、aspect、法向夹角关系
`|cos n_i·n_j|` 和归一化距离关系 `log(d/median)` 枚举并选解。下图画出匹配结果：
左边图像平面，右边点云原生平面，同色线 = 同一元素。

> 注意：这是**质心**对应——8 条角点约束被平均成 1 条，平移项因此很差（7.24°/0.257 m）。
> 用户意见 4 要求改为角点对应（上图）；E65 将用可见角点 4–7 ↔ 点云角点做部分单射 + null 的 PnP。""")

code(r"""nodes_img, nodes_cld, K2, T2, img2 = E14.build('render', 0)
CODES = ['LB', 'RB', 'LW', 'RW', 'WC']
assign = M.match(nodes_img, nodes_cld, CODES)
s, R, t = E14.fit_nodes(nodes_img, nodes_cld, assign, CODES)
rre, rte, rce = M.pose_err(R, t, P['T'], s)
print('assignment (image -> cloud):', assign)
print('RRE %.2f deg   RTE %.3f m   scale %.3f' % (rre, rte, s))

# 点云节点质心投到原生平面（恒等投影）
def _native(c):
    return np.array([K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]])

fig, ax = plt.subplots(1, 2, figsize=(17, 6))
ax[0].imshow(img); ax[0].set_title('image plane (u,v)')
ax[1].scatter(uc[okp], vc[okp], s=0.5, c='#c8c8c8')
ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0); ax[1].set_aspect('equal')
ax[1].set_title('cloud native camera plane (u,v)')
ax[0].axis('off'); ax[1].axis('off')
cols = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4']
from matplotlib.patches import ConnectionPatch
for k, c in zip(CODES, cols):
    ni = nodes_img[k]; nc = nodes_cld[assign[k]]
    ui, vi = ni['uv'].mean(0)
    uq, vq = _native(nc['c'])
    ax[0].plot(ui, vi, 'o', color=c, ms=6); ax[0].text(ui + 6, vi, '%s->%s' % (k, assign[k]), color=c, fontsize=9)
    ax[1].plot(uq, vq, 'D', color=c, ms=7); ax[1].text(uq + 6, vq, assign[k], color=c, fontsize=9)
    fig.add_artist(ConnectionPatch(xyA=(ui, vi), coordsA=ax[0].transData, xyB=(uq, vq),
                                   coordsB=ax[1].transData, color=c, lw=1.4, alpha=0.8))
plt.tight_layout(); _show(fig)
""")

md(r"""## ④ 粗位姿：把点云按解出的 (R,t,s) 投回图像

绿色 = 解出的位姿投影的点云；红色 = 真实位姿（只用于对照）。两片点云越重合，位姿越准。
注意这里的深度是 GT 渲染深度（E14 的 render 条件），所以这是**上界**，不是可部署结果。

本次只做节点质心 Umeyama（**未做元素内角点精化**），得到 7.24°/0.257 m；
E14 driver 加上可见性门控的角点精化后是 6.66°/0.210 m（档案 §4）。两者的差就是精化那一步的贡献。""")

code(r"""Ys = (s * (cloud @ R.T) + t)
u2 = K[0, 0] * Ys[:, 0] / np.maximum(Ys[:, 2], 1e-6) + K[0, 2]
v2 = K[1, 1] * Ys[:, 1] / np.maximum(Ys[:, 2], 1e-6) + K[1, 2]
ok2 = (Ys[:, 2] > 0.1) & (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H)
Yg = cloud @ P['T'][:3, :3].T + P['T'][:3, 3]
ug = K[0, 0] * Yg[:, 0] / np.maximum(Yg[:, 2], 1e-6) + K[0, 2]
vg = K[1, 1] * Yg[:, 1] / np.maximum(Yg[:, 2], 1e-6) + K[1, 2]
okg = (Yg[:, 2] > 0.1) & (ug >= 0) & (ug < W) & (vg >= 0) & (vg < H)

fig, ax = plt.subplots(1, 2, figsize=(17, 5.6))
ax[0].imshow(img)
ax[0].scatter(u2[ok2], v2[ok2], s=1.2, c='#00ff66', alpha=0.7, label='solved pose')
ax[0].scatter(ug[okg], vg[okg], s=1.2, c='#ff3355', alpha=0.5, label='GT pose')
ax[0].legend(loc='lower right'); ax[0].set_title('coarse pose overlay (green solved, red GT)'); ax[0].axis('off')
ax[1].imshow(img); ax[1].scatter(u2[ok2], v2[ok2], s=1.2, c='#00ff66', alpha=0.8)
ax[1].set_title('solved pose only'); ax[1].axis('off')
plt.tight_layout(); _show(fig)
print('RRE %.2f deg  RTE %.3f m' % (rre, rte))
""")

md(r"""
## 阶段状态

| 阶段 | 当前实现 | 证据 |
|---|---|---|
| ① 图像成图 | DA3 → 25px 法向 → 平面标签 | 稳定 |
| ① 点云成图 | 原生相机帧恒等投影 | 入画 81.5–100%，占用 1.15–16.2% |
| ② 结构边 | **1px 标签边界 + 可见性 + 剪枝** | 1693 px、0 碎片、1 px 宽、精度 .093（旧 4899 px/17 px 宽/.084） |
| ②b 元素 | 平面标签连通域 → 面片 | 顶部可分出；**底部是地面，不是面片** |
| 图像角点 | 盖顶平面区域生长 + 边界 rim 拟合 | LB 距边 0.9–5.2 px、与标注差 8.4–17.3 px；RB 0.2–4.9 px / 10–17.4 px |
| 点云旋转/角点 | E64-G0 + E65 原型 | 顶角中位 5.1–5.2 cm、底角 5.8–7.6 cm（0.9 锥台先验）；旋转（C）不比 raw-3D 多正确角 |
| ③ 匹配 | **角点对应 + PnP（E65）** | 枚举循环序，重投影 40.2 px；RRE **8.77°** / RTE **0.372 m** |
| ③ 对照 | E14 质心 + Umeyama | 5/5、7.24° / **0.257 m**（平移仍更好） |
| ④ 粗位姿 | Umeyama(含尺度) | 质心 7.24°/0.257；精化后 6.66°/0.210 [oracle 深度] |
| ⑤ 验证/重排序 | 未运行 | 分数应为有符号深度/自由空间冲突 |
| ⑥ 精化 | E42/E49 结构约束 | 3.9–4.3 cm（标注种子） |
| 下一步 | E65 角点生成/验证 | 三面支撑 + 留出点 + split-half；4–7 可见角点 ↔ 点云角点的部分单射 + null PnP |
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='return-freereg',
                                                     display_name='return-freereg',
                                                     language='python'),
                                     language_info=dict(name='python')),
          nbformat=4, nbformat_minor=5)
import json
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print('written', OUT, len(cells), 'cells')
