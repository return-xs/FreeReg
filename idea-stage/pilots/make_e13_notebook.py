"""Build the E13 mit76 notebook (image side + cloud-canvas failure analysis)."""
import json

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
from PIL import Image

import experiments.freereg_sparse_match.e13_elements as E

ann = json.load(open('idea-stage/pilots/mit76_annotation.json'))
paths = {'image': 'idea-stage/pilots/mit76_annot_canvas0.png',
         'cloud': 'idea-stage/pilots/mit76_annot_canvas1.png'}


def overlay(side, out):
    img = np.array(Image.open(paths[side]))
    a = ann[side]
    segs = E.lsd_multichannel(img) if side == 'image' else E.lsd_segments(img, side)
    merged = E.merge_segments(segs)
    nodes, edges = E.build_graph(merged)
    match, dist = E.match_points(nodes, a['points'])
    P = np.array([[p['x'], p['y']] for p in a['points']], float)
    cov = [E.edge_covered(P[u], P[v], merged) for u, v in a['edges']]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(img); ax.axis('off')
    for s in merged:
        ax.plot([s[0], s[2]], [s[1], s[3]], '-', color='#94a3b8', lw=0.8, alpha=0.7)
    for k, (u, v) in enumerate(a['edges']):
        col = '#22c55e' if cov[k] else '#ef4444'
        ax.plot([P[u, 0], P[v, 0]], [P[u, 1], P[v, 1]], '-', color=col, lw=2)
    for i, p in enumerate(P):
        ok = i in match
        ax.plot(p[0], p[1], 'o', ms=7, mfc='#22c55e' if ok else '#ef4444',
                mec='white', mew=1.2)
        ax.text(p[0] + 6, p[1] - 6, str(i), color='yellow', fontsize=9)
    n_pt = len(match); n_ed = int(np.sum(cov))
    ax.set_title(f'{side}: matched points {n_pt}/{len(P)}, covered edges {n_ed}/{len(a["edges"])}')
    plt.tight_layout(); plt.savefig(out, dpi=150, bbox_inches='tight'); plt.close()
    return dict(pts=n_pt, n_pts=len(P), edges=n_ed, n_edges=len(a['edges']),
                dist=[round(float(v), 1) for v in dist],
                cov=[bool(v) for v in cov])


img_stats = overlay('image', 'idea-stage/figures/e13_image_overlay.png')
cld_stats = overlay('cloud', 'idea-stage/figures/e13_cloud_overlay.png')
print(json.dumps({'image': img_stats, 'cloud': cld_stats}, indent=1))
json.dump({'image': img_stats, 'cloud': cld_stats},
          open('experiments/freereg_sparse_match/e13_mit76_overlay.json', 'w'), indent=2)

nb = nbf.v4.new_notebook()
cells = []
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells.append(md("""# E13 · mit_76 结构性元素检测 vs 人工标注

目标：在 `mit76_annotation.json` 的两张画布上，检测结构性元素图（点=角点/交点，边=元素边），
与人工标注比对。标注本身是"元素假设"：两个垃圾桶顶部矩形（左桶 + 套黑垃圾袋的右桶）、
桶身边、踢脚线、门框、墙转角。

判据：点匹配半径 12 px（贪心一对一）；边覆盖=沿标注边采样 25 点，≥70% 在检测线 4 px 内。
"""))

cells.append(code("""import os, sys
ROOT = '/home/data/return/paper_exam/FreeReg'
os.chdir(ROOT); sys.path.insert(0, ROOT)
import json
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import experiments.freereg_sparse_match.e13_elements as E

ann = json.load(open('idea-stage/pilots/mit76_annotation.json'))
paths = {'image': 'idea-stage/pilots/mit76_annot_canvas0.png',
         'cloud': 'idea-stage/pilots/mit76_annot_canvas1.png'}
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
for k, side in enumerate(('image', 'cloud')):
    im = np.array(Image.open(paths[side])); axs[k].imshow(im); axs[k].axis('off')
    P = ann[side]['points']
    for a, b in ann[side]['edges']:
        axs[k].plot([P[a]['x'], P[b]['x']], [P[a]['y'], P[b]['y']], '-', color='#00e5ff', lw=1.5)
    for i, p in enumerate(P):
        axs[k].plot(p['x'], p['y'], 'o', ms=4, color='#ff2d55')
        axs[k].text(p['x'] + 5, p['y'] - 5, str(i), color='yellow', fontsize=8)
    axs[k].set_title(f'{side}: {len(P)} pts, {len(ann[side]["edges"])} edges')
plt.tight_layout(); plt.show()
"""))

cells.append(md("""## 图像侧：多通道 LSD（gray / value / saturation / blue）

黑垃圾袋的桶口只在 **value/saturation** 通道上形成强边；单纯灰度会漏掉它。
所以检测器对四个通道各跑 LSD，合并去重后再做共线合并与交点建图。
"""))

cells.append(code("""def run(side, out):
    img = np.array(Image.open(paths[side])); a = ann[side]
    segs = E.lsd_multichannel(img) if side == 'image' else E.lsd_segments(img, side)
    merged = E.merge_segments(segs)
    nodes, edges = E.build_graph(merged)
    match, dist = E.match_points(nodes, a['points'])
    P = np.array([[p['x'], p['y']] for p in a['points']], float)
    cov = [E.edge_covered(P[u], P[v], merged) for u, v in a['edges']]
    fig, ax = plt.subplots(figsize=(10, 7.5)); ax.imshow(img); ax.axis('off')
    for s in merged: ax.plot([s[0], s[2]], [s[1], s[3]], '-', color='#94a3b8', lw=0.8, alpha=.7)
    for k, (u, v) in enumerate(a['edges']):
        ax.plot([P[u,0], P[v,0]], [P[u,1], P[v,1]], '-', color='#22c55e' if cov[k] else '#ef4444', lw=2)
    for i, p in enumerate(P):
        ax.plot(p[0], p[1], 'o', ms=7, mfc='#22c55e' if i in match else '#ef4444', mec='white')
        ax.text(p[0]+6, p[1]-6, str(i), color='yellow', fontsize=9)
    ax.set_title(f'{side}: points {len(match)}/{len(P)}, edges {int(np.sum(cov))}/{len(a["edges"])}')
    plt.show()
    return dict(points=f'{len(match)}/{len(P)}', edges=f'{int(np.sum(cov))}/{len(a["edges"])}',
                dist=[round(float(d),1) for d in dist], cov=cov)

res = {}
for side in ('image', 'cloud'):
    res[side] = run(side, side)
res
"""))

cells.append(md("""## 黑垃圾袋桶口的通道消融

右下桶（套黑袋）的 `13-12`、`11-10` 边在灰度下覆盖为 0；换 value/saturation 后恢复。
这是"元素没被定位出来"的直接原因，不是匹配器的问题。
"""))

cells.append(code("""img = np.array(Image.open(paths['image']))
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
chans = {'gray': cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 'value': hsv[:,:,2], 'sat': hsv[:,:,1]}
lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
P = np.array([[p['x'], p['y']] for p in ann['image']['points']])
def cov_edge(a, b, segs):
    A, B = P[a], P[b]; Q = A + np.linspace(.05,.95,25)[:,None]*(B-A)
    return float(np.mean([min(E.seg_dist(p, s) for s in segs) < 4 for p in Q]))
for name, g in chans.items():
    g = cv2.createCLAHE(2.0, (8,8)).apply(g)
    l = lsd.detect(g)[0]; segs = [] if l is None else [s for s in l[:,0,:] if np.linalg.norm(s[2:]-s[:2])>=20]
    print(name, 'segs', len(segs), '13-12', round(cov_edge(13,12,segs),2),
          '11-10', round(cov_edge(11,10,segs),2))
"""))

cells.append(md("""## 点云画布（已被 3D 标注取代）

`mit76_annotation.json` 的 cloud 侧是画在一张**点阵渲染图**上的，相机位姿没有保存；
用户随后提供了 `mit76_cloud3d_annotation.json`（3D 点，排除 7/9 号），下面的评测改用 3D 标注。保留这段作为负结果：

- 点阵纹理让 LSD/密度/Hough 都只能得到碎片（20 条合并线段，1/14 个点命中）；
- 用图像标注的两个桶顶四边形反投影到云上再解 PnP，反投影误差 41 px（桶顶在云里被遮挡/稀疏，平面拟合失败）；
- 对点阵做 ICP/网格搜索的相机恢复是退化的（点阵处处密集，Chamfer 无法区分视角）。

因此 cloud 侧本轮只作为失败分析，不作为"检测正确"。要完成它，需要要么提供这张画布的渲染脚本/相机，
要么在一张**位姿已知**的云渲染图上重新标注。
"""))

cells.append(code("""from IPython.display import Image as I
I('idea-stage/figures/e13_image_overlay.png')
"""))


cells.append(code("""d0 = np.load('idea-stage/pilots/e5v4/0.npz', allow_pickle=True)
img0, cloud, K, T = d0['image'], d0['cloud'], d0['K'], d0['T']
H, W = img0.shape[:2]
segs0 = E.lsd_multichannel(img0); merged0 = E.merge_segments(segs0); nodes, edges = E.build_graph(merged0)
print('nodes', len(nodes), 'edges', len(edges))
"""))
cells.append(md("""## 点云侧改为 3D 标注（`mit76_cloud3d_annotation.json`）

用户在点云上直接标了 **18** 个 3D 点（修正版新增 17 号）；按指示排除误标的 **7、9** 号，其余 16 个作为参照。平面一致性：[0,1,2,3] 6 mm、[0,1,2,3,17] 9 mm、[4,5,6,8] 1 mm、[11,12,13,16] 4 mm → 修正标注内部一致。
点阵 2D 画布不再作为评测输入（相机未保存）。评测方式：把 3D 标注投影到 RGB，
找最近的检测节点（≤18 px），用渲染深度（无值则用对齐尺度后的 DA3）反投影回 3D，
与标注点比欧氏距离。
"""))

cells.append(code("""ann3 = np.array(json.load(open('idea-stage/pilots/mit76_cloud3d_annotation.json'))['cloud3d']['points'])
valid = [i for i in range(len(ann3)) if i not in (7, 9)]
R, t = T[:3,:3], T[:3,3]
Y3 = ann3 @ R.T + t
u3 = K[0,0]*Y3[:,0]/Y3[:,2] + K[0,2]
v3 = K[1,1]*Y3[:,1]/Y3[:,2] + K[1,2]
from experiments.freereg_sparse_match.diag_depth_desc import fill_depth
from cn_crossmodal_pilot import render_depth
da3 = np.load('idea-stage/pilots/da3_depth/0.npy').astype(float)
da3 = fill_depth(np.where(np.isfinite(da3), da3, np.nan))
zb = render_depth(cloud, K, T, H, W, splat=1)
ratios = [Y3[i,2]/da3[int(round(v3[i])),int(round(u3[i]))] for i in valid
          if np.isfinite(da3[int(round(v3[i])),int(round(u3[i]))])]
scale = float(np.median(ratios))
rows = []
for i in valid:
    p2 = np.array([u3[i], v3[i]])
    dist = np.linalg.norm(nodes - p2, axis=1); k = int(np.argmin(dist))
    if dist[k] > 18:
        rows.append((i, round(float(dist[k]),1), None)); continue
    un, vn = nodes[k]; ui, vi = int(round(un)), int(round(vn))
    z = zb[vi, ui] if np.isfinite(zb[vi, ui]) else scale*da3[vi, ui]
    Xc = np.array([(un-K[0,2])/K[0,0]*z, (vn-K[1,2])/K[1,1]*z, z])
    Xw = R.T @ (Xc - t)
    rows.append((i, round(float(dist[k]),1), round(float(np.linalg.norm(Xw-ann3[i])),3)))
print('DA3 scale', round(scale,2))
for r in rows: print(f'point {r[0]}: 2D {r[1]} px, 3D {r[2] if r[2] is not None else "MISS"} m')
errs = [r[2] for r in rows if r[2] is not None]
print(f'matched {len(errs)}/{len(valid)}  median {np.median(errs):.3f} m  '
      f'<=5cm {np.mean(np.array(errs)<=0.05):.2f}  <=10cm {np.mean(np.array(errs)<=0.10):.2f}')
"""))

cells.append(code("""from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(9,7)); ax = fig.add_subplot(111, projection='3d')
sub = cloud[np.random.default_rng(0).choice(len(cloud), 4000, replace=False)]
ax.scatter(sub[:,0], sub[:,1], sub[:,2], s=1, c='#cbd5e1', alpha=.5)
ax.scatter(ann3[valid,0], ann3[valid,1], ann3[valid,2], s=40, c='#22c55e', label='3D annotation')
ax.scatter(ann3[[7,9],0], ann3[[7,9],1], ann3[[7,9],2], s=40, c='#ef4444', label='excluded (7,9)')
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z'); ax.legend()
plt.show()
"""))


cells.append(md("""## 3D 锚定改进：平面交会 vs 像素深度

像素深度在桶盖/黑袋处会落到错误的表面（p16 远角 18.8 cm）。改用"角点邻域平面 + 视线交会"
（平面拟合残差/入射角给出不确定度，与深度不确定度比较后择优）：
中位 3D 误差 5.4 → **4.3 cm**，≤5 cm 43% → 57%，≤10 cm 保持 86%。
p10/p16 仍差是因为 2D 节点本身偏了 15 px；下一步是角点的亚像素线交会精化。
"""))

cells.append(code("""from experiments.freereg_sparse_match.diag_depth_desc import fill_depth
from cn_crossmodal_pilot import render_depth
da3b = fill_depth(np.where(np.isfinite(np.load('idea-stage/pilots/da3_depth/0.npy')), np.load('idea-stage/pilots/da3_depth/0.npy'), np.nan))
zb = render_depth(cloud, K, T, H, W, splat=1)
R, t = T[:3,:3], T[:3,3]; C = -R.T @ t
Yc = cloud @ R.T + t; zc = Yc[:,2]
uc = K[0,0]*Yc[:,0]/np.maximum(zc,1e-6)+K[0,2]; vc = K[1,1]*Yc[:,1]/np.maximum(zc,1e-6)+K[1,2]
okc = zc > 0.1
scale = 1.49
errs, rows2 = [], []
for i in valid:
    dd = np.linalg.norm(nodes - np.array([u3[i], v3[i]]), axis=1); k = int(np.argmin(dd))
    if dd[k] > 18: rows2.append((i,'MISS',None)); continue
    pu, pv = nodes[k]
    near = okc & ((uc-pu)**2 + (vc-pv)**2 < 25**2); Xn = cloud[near]; pl = None
    if len(Xn) >= 60:
        m = Xn.mean(0); _,_,vt = np.linalg.svd(Xn-m, full_matrices=False); n = vt[-1]; d0 = -n@m
        r = np.abs(Xn@n+d0); Xi = Xn[r < max(3*np.median(r),0.01)]
        if len(Xi) >= 40:
            m = Xi.mean(0); _,_,vt = np.linalg.svd(Xi-m, full_matrices=False); n = vt[-1]; d0 = -n@m
            rms = float(np.sqrt(np.mean((Xi@n+d0)**2)))
            dr = R.T @ np.array([(pu-K[0,2])/K[0,0], (pv-K[1,2])/K[1,1], 1.0]); dr /= np.linalg.norm(dr)
            den = abs(n@dr)
            if den > 1e-3:
                lam = -(n@C + d0)/(n@dr)
                if lam > 0: pl = (C + lam*dr, rms/max(den,1e-3))
    ui, vi = int(round(pu)), int(round(pv))
    z = zb[vi,ui] if np.isfinite(zb[vi,ui]) else scale*da3b[vi,ui]
    Xd = R.T @ (np.array([(pu-K[0,2])/K[0,0]*z, (pv-K[1,2])/K[1,1]*z, z]) - t)
    sd = 0.03 if np.isfinite(zb[vi,ui]) else 0.12
    Xa, tag = (pl[0], 'plane') if (pl is not None and pl[1] < sd) else (Xd, 'depth')
    e = float(np.linalg.norm(Xa - ann3[i])); errs.append(e)
    rows2.append((i, tag, round(e,3)))
for r in rows2: print(f'point {r[0]}: {r[1]}, 3D {r[2]}')
print(f'median {np.median(errs):.3f} m, <=5cm {np.mean(np.array(errs)<=0.05):.2f}, <=10cm {np.mean(np.array(errs)<=0.10):.2f}')
"""))

nb['cells'] = cells
nbf.write(nb, 'e13_elements_notebooks/mit76.ipynb')
print('notebook written')
