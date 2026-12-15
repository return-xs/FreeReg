"""Per-pair notebooks for E10 (LoFTR vs RoMa on sparse rendered targets)."""
import os

import nbformat as nbf

ROOT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots'
OUT = f'{ROOT}/e10_sparse_notebooks'
os.makedirs(OUT, exist_ok=True)

for pi in range(7):
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(
            f"# E10 sparse-target matching — pair {pi}\n\n"
            "Same v4.3 anchors, same 3D association, same PnP; the only change "
            "is the frozen front-end: **A = EfficientLoFTR coarse features** "
            "(E9) vs **B = RoMa** (DINOv2 dense matcher). `+R` = soft-L1 "
            "reprojection refit; `+L` = refit plus E9 point-line residuals. "
            "Candidate views: gt / rotx5 / roty5 / t0.1."),
        nbf.v4.new_markdown_cell(
            "## 图例（先读这一格）\n\n"
            "- **crease（法向折痕）**：相邻点法向夹角大的点；**junction（平面交界）**：同时贴近两个平面交线的点。"
            "pair_02 里墙面上成片的 crease 是法向噪声造成的**假折痕**，不是真结构，这也是对应图里大片蓝点的来源。\n"
            "- **gt / rotx5 / roty5 / t0_0.1**：候选位姿。`gt` = 用数据集 GT 位姿渲染（最有利视图；GT 只用于构造候选与事后评分，不参与求解）；"
            "`rotx5/roty5` = 绕相机 x/y 轴加 5°；`t0_0.1` = 沿相机 x 平移 0.1 m。\n"
            "- **red = LoFTR**：EfficientLoFTR 粗层特征的基线匹配；**cyan = RoMa**：换成 RoMa 前端后的匹配。"
            "连线从**左（点云渲染视图 = target）跨到右（RGB = source）**。\n"
            "- **edge-anchored（青）/ lifted（橙）**：该匹配的三维点来自 3 px 内可见云边点，还是用米制渲染深度抬升。"
            "pair_02 的青点大片在墙上，是因为假折痕本身就在墙上。\n"
            "- **+R / +L**：`+R` = soft-L1 重投影精化；`+L` = 再加 E9 图像线残差。"),
        nbf.v4.new_code_cell(f'''
import numpy as np, json, sys, os, cv2
import matplotlib.pyplot as plt
import plotly.graph_objects as go
REPO = '/home/data/return/paper_exam/FreeReg'
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, '{ROOT}')
pi = {pi}
d = np.load('{ROOT}/e5v4/%d.npz' % pi, allow_pickle=True)
m = np.load('experiments/freereg_sparse_match/e10_matches_pair%d_seed0_mixed.npz' % pi,
            allow_pickle=True)
rows = json.load(open('experiments/freereg_sparse_match/e10_pair%d_seed0_mixed.json' % pi))
img = d['image']; cloud = d['cloud']; K, T = d['K'], d['T']
H, W = img.shape[:2]
print('views', sorted({{k.split('_')[0] for k in m.files}}))
print('seconds per view (LoFTR+RoMa):',
      [round(r['seconds'], 2) for r in rows if r['cfg'] == 'B_RoMa'])
'''),
        nbf.v4.new_code_cell('''
from cn_crossmodal_pilot import render_depth

def rot_axis(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    th = np.deg2rad(deg)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)

views = {'gt': T}
for ax, axis in (('x', (1,0,0)), ('y', (0,1,0))):
    Rc = rot_axis(axis, 5)
    Tc = np.eye(4); Tc[:3,:3] = Rc @ T[:3,:3]; Tc[:3,3] = Rc @ T[:3,3]
    views['rot%s5' % ax] = Tc
Tc = T.copy(); Tc[0,3] += 0.1; views['t0_0.1'] = Tc
'''),
        nbf.v4.new_code_cell('''
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
ax[1].imshow(img); ax[1].set_title('structural image edges (v4.3)'); ax[1].axis('off')
ys, xs = np.nonzero(d['edge_img'])
ax[1].scatter(xs, ys, s=0.5, c='lime')
plt.tight_layout(); plt.show()
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::3,0], y=cloud[::3,1], z=cloud[::3,2],
    mode='markers', marker=dict(size=1, color='#777'), name='cloud'))
C = cloud[d['cloud_crease']]; J = cloud[d['cloud_junction']]
fig.add_trace(go.Scatter3d(x=C[:,0], y=C[:,1], z=C[:,2], mode='markers',
    marker=dict(size=2.5, color='red'), name='crease'))
fig.add_trace(go.Scatter3d(x=J[:,0], y=J[:,1], z=J[:,2], mode='markers',
    marker=dict(size=2.5, color='orange'), name='junction'))
fig.update_layout(height=600, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / crease red / junction orange')
fig.show()
'''),
        nbf.v4.new_code_cell('''
# correspondence canvas: left = rendered cloud view (target), right = RGB (source);
# every line crosses the gap so the pairing is readable on both sides.
gap = 24
for v, Tc in views.items():
    if (v + '_r_suv') not in m.files:
        print(v, 'missing'); continue
    dr = render_depth(cloud, K, Tc, H, W, splat=2)
    valid = np.isfinite(dr); lo, hi = np.percentile(dr[valid], [2, 98])
    tg = (np.clip((np.where(valid, dr, hi) - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    canvas = np.full((H, 2 * W + gap, 3), 255, np.uint8)
    canvas[:, :W] = np.stack([tg] * 3, -1)
    canvas[:, W + gap:] = img
    fig, ax = plt.subplots(figsize=(18, 5.6))
    ax.imshow(canvas); ax.axis('off')
    lsuv, ltuv = m[v + '_l_suv'], m[v + '_l_tuv']
    for p, q in zip(lsuv, ltuv):
        ax.plot([q[0], W + gap + p[0]], [q[1], p[1]], c='crimson', lw=0.5, alpha=0.5)
    if len(ltuv):
        ax.scatter(ltuv[:, 0], ltuv[:, 1], s=5, c='crimson')
        ax.scatter(W + gap + lsuv[:, 0], lsuv[:, 1], s=5, c='crimson')
    suv, tuv = m[v + '_r_suv'], m[v + '_r_tuv']
    idx = (np.arange(len(suv)) if len(suv) <= 300 else
           np.random.default_rng(0).choice(len(suv), 300, replace=False))
    for p, q in zip(suv[idx], tuv[idx]):
        ax.plot([q[0], W + gap + p[0]], [q[1], p[1]], c='deepskyblue', lw=0.3, alpha=0.45)
    if len(idx):
        ax.scatter(tuv[idx, 0], tuv[idx, 1], s=4, c='deepskyblue')
        ax.scatter(W + gap + suv[idx, 0], suv[idx, 1], s=4, c='deepskyblue')
    ax.set_title(f'{v}: left = rendered cloud (target) | right = RGB (source)   '
                 f'red = LoFTR ({len(lsuv)})   cyan = RoMa ({len(suv)}, shown {len(idx)})')
    plt.tight_layout(); plt.show()
'''),
        nbf.v4.new_code_cell('''
# 3D support actually fed to PnP: cyan = matched to a visible cloud edge
# (<=3 px), orange = metric-depth lift (mixed protocol only).
for v in views:
    kX = v + '_r_X'
    if kX not in m.files:
        continue
    X = m[kX]; ef = m[v + '_r_edge']
    good = np.isfinite(X).all(1)
    X, ef = X[good], ef[good]
    idx = np.arange(len(X))
    if len(idx) > 1500:
        idx = np.random.default_rng(0).choice(len(idx), 1500, replace=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=cloud[::6,0], y=cloud[::6,1], z=cloud[::6,2],
        mode='markers', marker=dict(size=1, color='#777'), name='cloud'))
    for sel, col, name in ((ef[idx], 'cyan', 'edge-anchored'),
                           (~ef[idx], 'orange', 'depth-lifted')):
        fig.add_trace(go.Scatter3d(x=X[idx][sel,0], y=X[idx][sel,1], z=X[idx][sel,2],
            mode='markers', marker=dict(size=4, color=col), name=name))
    fig.update_layout(height=520, scene=dict(bgcolor='black',
        xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
        paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
        title=f'{v}: 3D points used by PnP ({int(ef.sum())} edge / {int((~ef).sum())} lifted)')
    fig.show()
'''),
        nbf.v4.new_code_cell('''
def s(r, key):
    if r is None or r.get(key) is None:
        return 'n/a'
    return f"{r[key]:.2f}/{r.get('rte_t' + key[3:] if key == 'rre' else 'rte_t', float('nan')):.3f}"

print('view      cfg      n_match  inliers  RRE      RTE(t)   pass   | +R: refit        | +L: refit+line')
for r in rows:
    base = f"{r['view']:9s} {r['cfg']:8s} {r.get('nmatch',0):7d}"
    if r.get('rre') is None:
        print(base + "    --       --        no     |   --")
        continue
    ok = r['rre'] <= 5 and r.get('rte_t', 9) <= 0.1
    def fmt(rk, tk):
        if r.get(rk) is None:
            return 'n/a'
        return (f"{r[rk]:.2f}/{r[tk]:.3f}"
                + (' pass' if (r[rk] <= 5 and r[tk] <= 0.1) else ' fail'))
    print(base + f" {r['inliers']:7d} {r['rre']:8.2f} {r['rte_t']:8.3f}   "
          f"{'yes' if ok else 'no '}     | {fmt('rre_ref','rte_t_ref'):16s} | {fmt('rre_L','rte_t_L')}")
'''),
        nbf.v4.new_markdown_cell(
            "**Reading the numbers.** A pass needs RRE ≤ 5° and t-vector RTE ≤ "
            "0.1 m. `A_LoFTR` reproduces E9's A; `B_RoMa` swaps only the frozen "
            "front-end. RoMa reports far more matches on the sparse pairs, but "
            "a high match count with a wrong consensus is still a failure — "
            "compare the inlier count with the pass column, not the match "
            "count. `+R` re-fits the pose by soft-L1 reprojection only; `+L` "
            "adds the E9 point-line residuals. On this data the gain comes from "
            "the refit; the line term adds no net gain here (16/28 → 15/28) and "
            "hurts some pairs, because only 3-9% of RoMa matches land on "
            "validated segments. Pair 5 (scene0457_023) has no usable "
            "EfficientLoFTR signal (best correct source at the 51st similarity "
            "percentile); RoMa gives it a pose but still misses translation. The "
            "correspondence canvas draws each match as a line from the rendered "
            "cloud view (left) to the RGB (right)."
            "\n\n**Across three RoMa-sampling seeds** (2/3 pass = stable, mixed "
            "3D support): A 10/28, A+refit 13/28, B 11/28, **B+refit 16/28** "
            "(median 2.66°/0.088 m), B+refit+line 15/28. Under the strict edge "
            "protocol B+refit is 14/28. The sparse pairs still fail on the GT "
            "view (scene0457_022 7.8°/0.35 m, scene0457_023 54.0°/1.96 m)."),
    ]
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    nbf.write(nb, f'{OUT}/pair_{pi:02d}.ipynb')
    print('wrote', f'{OUT}/pair_{pi:02d}.ipynb')
