"""Per-pair notebooks for the point-line constraint experiment.

Each notebook walks the same steps as the e5v4 notebooks, then the E9 process:

  1. structural image edges (both sides are shown in the e5v4 language)
  2. cloud structural edges: normal crease + plane junction
  3. cloud edges projected into the image, coloured by distance to image edge
  4. 3D view: cloud edges + DA3-lifted image edges
  5. validated image segments + junctions (the line framework)
  6. fitted cloud 3D segments
  7. matches per view, cyan = match constrained by a point-line residual
  8. matched 3D points per view
  9. pose table A vs A+L
"""
import os

import nbformat as nbf

ROOT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots'
OUT = f'{ROOT}/e9_pointline_notebooks'
os.makedirs(OUT, exist_ok=True)

for pi in range(7):
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(
            f"# E9 point-line constraint — pair {pi}\n\n"
            "Steps 1-4 reproduce the e5v4 structural-edge view (note: steps 3-4 "
            "use the **GT pose** and are alignment diagnostics, not predicted "
            "registrations). 5-6 add the validated line framework (cloud 3D "
            "segments are an auxiliary diagnostic; E9's line residuals use the "
            "image segments only). 7-8 show, per candidate view, the matches "
            "left on the RGB and right on the rendered target (cyan = match "
            "that contributes a point-to-line residual, using the same 3 px rule "
            "as the solver); 9 gives the pose table. Views with fewer than 6 "
            "matches are reported as `fail=match`."),
        nbf.v4.new_code_cell(f'''
import numpy as np, json, sys, os
import matplotlib.pyplot as plt
import plotly.graph_objects as go
REPO = '/home/data/return/paper_exam/FreeReg'
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, '{ROOT}')
pi = {pi}
d = np.load('{ROOT}/e5v4/%d.npz' % pi, allow_pickle=True)
m = np.load('{ROOT}/e9_fj_matches_pair%d.npz' % pi, allow_pickle=True)
rows = json.load(open('{ROOT}/e9_pointline_pair%d.json' % pi))
img = d['image']; cloud = d['cloud']; K, T = d['K'], d['T']
H, W = img.shape[:2]
E = cloud[d['cloud_edge']]; C = cloud[d['cloud_crease']]; J = cloud[d['cloud_junction']]
e_img = d['edge_img']; uv = d['proj_uv']; vis = d['proj_vis']; dist = d['proj_dist']
da3 = np.load('{ROOT}/da3_depth/%d.npy' % pi)
print('image structural edge px', int(e_img.sum()), '| cloud edges', int(len(E)),
      '= crease', int(len(C)), '+ junction', int(len(J)), '| visible projected', int(vis.sum()))
print('align <=5px', round(float(np.mean(dist[vis] <= 5)), 3),
      '| <=10px', round(float(np.mean(dist[vis] <= 10)), 3))
print('saved match views:', sorted({{k.split('_')[0] for k in m.files}}))
print('pose rows:', len(rows))
'''),
        nbf.v4.new_code_cell('''
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
ax[1].imshow(img); ax[1].set_title('structural image edges'); ax[1].axis('off')
ys, xs = np.nonzero(e_img)
ax[1].scatter(xs, ys, s=0.5, c='lime', alpha=0.8)
plt.tight_layout(); plt.show()
'''),
        nbf.v4.new_code_cell('''
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::3,0], y=cloud[::3,1], z=cloud[::3,2], mode='markers',
    marker=dict(size=1, color='#777'), name='cloud'))
fig.add_trace(go.Scatter3d(x=C[:,0], y=C[:,1], z=C[:,2], mode='markers',
    marker=dict(size=2.5, color='red'), name='normal crease'))
fig.add_trace(go.Scatter3d(x=J[:,0], y=J[:,1], z=J[:,2], mode='markers',
    marker=dict(size=2.5, color='orange'), name='plane junction'))
fig.update_layout(height=620, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / creases red / plane junctions orange')
fig.show()
'''),
        nbf.v4.new_code_cell('''
fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(img)
ax.set_title('cloud structural edges projected with the GT pose '
             '(diagnostic; not a predicted registration); '
             'colour = distance to the image structural edge, px, clipped at 20')
sc = ax.scatter(uv[vis,0], uv[vis,1], s=6, c=np.clip(dist[vis],0,20), cmap='turbo')
cb = plt.colorbar(sc, ax=ax, fraction=0.03); cb.set_label('distance to image edge (px), >=20 clipped')
ax.axis('off'); plt.show()
'''),
        nbf.v4.new_code_cell('''
ys, xs = np.nonzero(e_img)
step = max(1, len(xs)//4000)
xs, ys = xs[::step], ys[::step]
z = da3[ys, xs]
Xc = np.stack([(xs-K[0,2])/K[0,0]*z, (ys-K[1,2])/K[1,1]*z, z], 1)
Xw = (Xc - T[:3,3]) @ T[:3,:3]
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::6,0], y=cloud[::6,1], z=cloud[::6,2],
    mode='markers', marker=dict(size=1, color='lightgray'), name='cloud'))
fig.add_trace(go.Scatter3d(x=E[:,0], y=E[:,1], z=E[:,2], mode='markers',
    marker=dict(size=3, color='red'), name='cloud structural edges'))
fig.add_trace(go.Scatter3d(x=Xw[:,0], y=Xw[:,1], z=Xw[:,2], mode='markers',
    marker=dict(size=2, color='cyan'), name='image edges (DA3 lifted)'))
fig.update_layout(height=620, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='GT-alignment diagnostic: cloud edges red / DA3-lifted image edges cyan')
fig.show()
'''),
        nbf.v4.new_code_cell('''
from scipy.spatial import cKDTree
S = m['gt_segsI'] if 'gt_segsI' in m.files else np.zeros((0, 4))
fig, ax = plt.subplots(figsize=(10, 7))
ax.imshow(img); ax.axis('off')
ax.set_title(f'validated image segments ({len(S)}) green; red x = segment endpoints '
             f'with a neighbour within 5 px (candidate junctions)')
for x1, y1, x2, y2 in S:
    ax.plot([x1, x2], [y1, y2], c='lime', lw=1.4)
if len(S):
    ep = np.concatenate([S[:, :2], S[:, 2:]], 0); tr = cKDTree(ep)
    for i in range(len(ep)):
        if len(tr.query_ball_point(ep[i], 5)) >= 2:
            ax.scatter(*ep[i], s=40, c='red', marker='x')
plt.tight_layout(); plt.show()
'''),
        nbf.v4.new_code_cell('''
C3 = m['gt_segsC'] if 'gt_segsC' in m.files else np.zeros((0, 2, 3))
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::6,0], y=cloud[::6,1], z=cloud[::6,2],
    mode='markers', marker=dict(size=1, color='#777'), name='cloud'))
for p0, p1 in C3:
    fig.add_trace(go.Scatter3d(x=[p0[0], p1[0]], y=[p0[1], p1[1]],
        z=[p0[2], p1[2]], mode='lines', line=dict(color='red', width=5),
        showlegend=False))
fig.update_layout(height=600, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title=f'cloud grey / fitted 3D segments red ({len(C3)}) — auxiliary diagnostic; '
          f'E9 line residuals use the image segments only')
fig.show()
'''),
        nbf.v4.new_code_cell('''
from cn_crossmodal_pilot import render_depth

def rot_axis(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    th = np.deg2rad(deg)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)

def target_gray(cloud, K, T, H, W):
    dr = render_depth(cloud, K, T, H, W, splat=2)
    valid = np.isfinite(dr)
    lo, hi = np.percentile(dr[valid], [2, 98])
    g = (np.clip((np.where(valid, dr, hi) - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    return dr, g

views = {'gt': T}
for ax, axis in (('x', (1,0,0)), ('y', (0,1,0))):
    Rc = rot_axis(axis, 5)
    Tc = np.eye(4); Tc[:3,:3] = Rc @ T[:3,:3]; Tc[:3,3] = Rc @ T[:3,3]
    views['rot%s5' % ax] = Tc
Tc = T.copy(); Tc[0,3] += 0.1; views['t0_0.1'] = Tc
print('views', list(views))
'''),
        nbf.v4.new_code_cell('''
def on_seg(pts, segs, maxd=3.0):
    """same rule as e9_pointline: image endpoint within 3 px of a segment"""
    hit = np.zeros(len(pts), bool)
    for x1, y1, x2, y2 in segs:
        p0 = np.array([x1, y1], float); p1 = np.array([x2, y2], float)
        dd = p1 - p0; L = np.linalg.norm(dd)
        if L < 1e-6: continue
        dd = dd / L
        t = (pts - p0) @ dd
        proj = p0 + np.outer(t, dd)
        dist = np.linalg.norm(pts - proj, axis=1)
        hit |= (dist < maxd) & (t > -1) & (t < L + 1)
    return hit

for v in views:
    if (v + '_suv') not in m.files:
        print(v, ': no saved matches'); continue
    suv = m[v + '_suv']; tuv = m[v + '_tuv']
    kl = on_seg(suv, S)
    dr_v, tgt_g = target_gray(cloud, K, views[v], H, W)
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.5))
    ax[0].imshow(img); ax[0].axis('off')
    ax[1].imshow(tgt_g, cmap='gray'); ax[1].axis('off')
    ax[1].set_title('rendered target at this candidate view')
    for j in range(len(suv)):
        ax[0].plot([suv[j,0], tuv[j,0]], [suv[j,1], tuv[j,1]], c='gray', lw=0.8)
        ax[0].scatter(*suv[j], s=8, c='red')
    for j in np.nonzero(kl)[0]:
        ax[0].plot([suv[j,0], tuv[j,0]], [suv[j,1], tuv[j,1]], c='cyan', lw=1.8)
        ax[0].scatter(*suv[j], s=14, c='cyan')
    ax[1].scatter(tuv[kl,0], tuv[kl,1], s=14, c='cyan')
    ax[1].scatter(tuv[~kl,0], tuv[~kl,1], s=10, c='red')
    A = [r for r in rows if r['view'] == v and r['cfg'] == 'A']
    L = [r for r in rows if r['view'] == v and r['cfg'] == 'A+L']
    def s(r):
        if not r or r[0].get('rre') is None: return 'n/a (too few matches)'
        r = r[0]; return f"{r['rre']:.2f} deg / {r['rte_t']:.3f} m"
    ax[0].set_title(f"{v}  left: suv -> tuv on RGB   right: tuv on the rendered target  "
                    f"(cyan = line residual, {int(kl.sum())}/{len(suv)})\\n"
                    f"A: {s(A)}   A+L: {s(L)}")
    plt.tight_layout(); plt.show()
'''),
        nbf.v4.new_code_cell('''
# exact 3D points used by the solver: target anchors are the projected cloud
# edge points that pass the visibility test, so a match's 3D point is that
# cloud edge point (not a rendered-depth lift).
for v, Tc in views.items():
    if (v + '_tuv') not in m.files:
        continue
    tuv = m[v + '_tuv']; kl = on_seg(m[v + '_suv'], S)
    dr, _ = target_gray(cloud, K, Tc, H, W)
    Xe = cloud[d['cloud_edge']]
    Y = Xe @ Tc[:3,:3].T + Tc[:3,3]
    z = Y[:,2]; zz = np.maximum(z, 1e-6)
    u = K[0,0]*Y[:,0]/zz + K[0,2]; w = K[1,1]*Y[:,1]/zz + K[1,2]
    ok = (z > 0.1) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
    ui = np.clip(np.round(u).astype(int), 0, W-1)
    vi = np.clip(np.round(w).astype(int), 0, H-1)
    ok &= np.isfinite(dr[vi, ui]) & ~(z > dr[vi, ui] + 0.03)
    tgtA = np.stack([u[ok], w[ok]], 1); XwA = Xe[ok]
    dq, iq = cKDTree(tgtA).query(tuv)
    assert np.all(dq < 1e-6), 'cached tuv no longer match the reconstructed target anchors'
    Xw = XwA[iq]; good = np.ones(len(tuv), bool)
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=cloud[::6,0], y=cloud[::6,1], z=cloud[::6,2],
        mode='markers', marker=dict(size=1, color='#777'), name='cloud'))
    fig.add_trace(go.Scatter3d(x=Xw[good,0], y=Xw[good,1], z=Xw[good,2], mode='markers',
        marker=dict(size=4, color=np.where(kl[good], 'cyan', 'red')), name='matched 3D'))
    fig.update_layout(height=550, scene=dict(bgcolor='black',
        xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
        paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
        title=f'{v}: matched 3D points (cyan = line-constrained)')
    fig.show()
'''),
        nbf.v4.new_code_cell('''
print('view      cfg   n_match  inl(A 8px)  inl(A+L 5px)  RRE      RTE(t)   pass')
for r in rows:
    if r.get('rre') is None:
        print(f"{r['view']:9s} {r['cfg']:5s} {r.get('nmatch',0):7d}"
              f"          -            -        --       --       no"
              f"  ({r.get('fail','fail')})")
        continue
    ok = r['rre'] <= 5 and r.get('rte_t', 9) <= 0.1
    inlA = f"{r['inliers']:10d}" if r['cfg'] == 'A' else ' ' * 10
    inlL = f"{r['inliers']:13d}" if r['cfg'] == 'A+L' else ' ' * 13
    print(f"{r['view']:9s} {r['cfg']:5s} {r['nmatch']:7d}{inlA}{inlL}"
          f"{r['rre']:9.2f}{r['rte_t']:10.3f}   {'yes' if ok else 'no'}")
'''),
        nbf.v4.new_markdown_cell(
            "**How to read the table.** `A` = RANSAC PnP on the matches "
            "(8 px reprojection threshold); `A+L` = joint refinement that "
            "re-runs RANSAC PnP with the same configuration (so the initial "
            "pose is not guaranteed identical) and then minimises soft-L1 "
            "reprojection residuals **plus** "
            "one point-to-line residual for every match whose image endpoint "
            "lies within 3 px of a validated image segment. So the A→A+L "
            "difference is the gain of *joint refinement with line residuals*, "
            "not of the line term alone. The two `inliers` columns use "
            "different definitions (A: 8 px RANSAC consensus; A+L: ≤5 px "
            "reprojection after refinement) and must not be compared as a "
            "count change. Views with fewer than 6 matches are marked "
            "`fail=match`; they have no pose and are excluded from the median "
            "statistics reported in IDEA_REPORT §3.38 (23 of 28 views have a "
            "pose)."),
    ]
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    nbf.write(nb, f'{OUT}/pair_{pi:02d}.ipynb')
    print('wrote', f'{OUT}/pair_{pi:02d}.ipynb')
