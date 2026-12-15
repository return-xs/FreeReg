"""Per-pair notebooks for the post-match F/J experiment.

Shows each processing step: structural edges, validated image segments and
junctions, cloud 3D segments and junctions, matches before/after F, before/
after J, and the pose table.
"""
import json
import os

import nbformat as nbf

ROOT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots'
OUT = f'{ROOT}/e9_fj_notebooks'
os.makedirs(OUT, exist_ok=True)

for pi in range(7):
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(
            f"# E9 post-match F/J — pair {pi}\n\n"
            "Step 1 structural edges; step 2 validated segments + junctions; "
            "step 3 cloud 3D segments; step 4 matches before filtering; "
            "step 5 F filter (both endpoints on line support); step 6 J filter "
            "(direction agreement <= 15 deg); step 7 pose table."),
        nbf.v4.new_code_cell(f'''
import numpy as np, json, sys
import matplotlib.pyplot as plt
import plotly.graph_objects as go
sys.path.insert(0, '{ROOT}')
pi = {pi}
d = np.load('{ROOT}/e5v4/%d.npz' % pi, allow_pickle=True)
m = np.load('{ROOT}/e9_fj_matches_pair%d.npz' % pi, allow_pickle=True)
rows = json.load(open('{ROOT}/e9_fj_post_pair%d.json' % pi))
img = d['image']; cloud = d['cloud']; K, T = d['K'], d['T']
H, W = img.shape[:2]
E = cloud[d['cloud_edge']]
print('keys', [k for k in m.files][:8], '...')
'''),
        nbf.v4.new_code_cell('''
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].imshow(img); ax[0].set_title('structural image edges'); ax[0].axis('off')
ys, xs = np.nonzero(d['edge_img']); ax[0].scatter(xs, ys, s=1, c='lime')
ax[1].imshow(img); ax[1].set_title('validated segments (green) + junctions (red)')
ax[1].axis('off')
S = m['gt_segsI'] if 'gt_segsI' in m.files else np.zeros((0,4))
for x1, y1, x2, y2 in S:
    ax[1].plot([x1, x2], [y1, y2], c='lime', lw=1.2)
# junctions = endpoints of segments that meet within 5 px
from scipy.spatial import cKDTree
if len(S):
    ep = np.concatenate([S[:, :2], S[:, 2:]], 0)
    tr = cKDTree(ep)
    for i in range(len(ep)):
        if len(tr.query_ball_point(ep[i], 5)) >= 2:
            ax[1].scatter(*ep[i], s=25, c='red', marker='x')
plt.tight_layout(); plt.show()
'''),
        nbf.v4.new_code_cell('''
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::4,0], y=cloud[::4,1], z=cloud[::4,2],
    mode='markers', marker=dict(size=1, color='#777'), name='cloud'))
C = m['gt_segsC'] if 'gt_segsC' in m.files else np.zeros((0,2,3))
for p0, p1 in C:
    fig.add_trace(go.Scatter3d(x=[p0[0], p1[0]], y=[p0[1], p1[1]],
        z=[p0[2], p1[2]], mode='lines', line=dict(color='red', width=4),
        showlegend=False))
fig.update_layout(height=600, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / fitted 3D segments red')
fig.show()
'''),
        nbf.v4.new_code_cell('''
suv = m['gt_suv'] if 'gt_suv' in m.files else np.zeros((0,2))
tuv = m['gt_tuv'] if 'gt_tuv' in m.files else np.zeros((0,2))
kF = m['gt_keepF'] if 'gt_keepF' in m.files else np.zeros(len(suv), bool)
kJ = m['gt_keepJ'] if 'gt_keepJ' in m.files else np.zeros(len(suv), bool)
fig, ax = plt.subplots(1, 3, figsize=(20, 5.5))
for a, sel, title, col in (
        (ax[0], np.ones(len(suv), bool), 'matches before filtering', 'gray'),
        (ax[1], kF, 'after F (both ends on line support)', 'lime'),
        (ax[2], kJ, 'after J (direction agreement)', 'cyan')):
    a.imshow(img); a.set_title(f'{title} ({int(sel.sum())}/{len(suv)})'); a.axis('off')
    for k in np.nonzero(sel)[0]:
        a.plot([suv[k,0], tuv[k,0]], [suv[k,1], tuv[k,1]], c=col, lw=1)
        a.scatter(*suv[k], s=8, c='red')
plt.tight_layout(); plt.show()
'''),
        nbf.v4.new_code_cell('''
print('view  cfg      n_match  inliers  RRE      RTE(t-vec)  pass')
for r in rows:
    if r.get('rre') is None:
        print(f"{r['view']:8s} {r['cfg']:6s} {r.get('nmatch',0):6d}  --       --       --          no")
    else:
        ok = r['rre'] <= 5 and r.get('rte_t', 9) <= 0.1
        print(f"{r['view']:8s} {r['cfg']:6s} {r['nmatch']:6d} {r['inliers']:7d} "
              f"{r['rre']:7.2f}  {r['rte_t']:9.3f}   {'yes' if ok else 'no'}")
'''),
    ]
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    nbf.write(nb, f'{OUT}/pair_{pi:02d}.ipynb')
    print('wrote', f'{OUT}/pair_{pi:02d}.ipynb')
