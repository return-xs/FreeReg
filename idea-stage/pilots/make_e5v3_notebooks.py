"""Generate per-pair notebooks for E5 v3 (object-only image edges + cloud creases)."""
import json
import os

import nbformat as nbf

ROOT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e5v3'
OUT = f'{ROOT}/notebooks'
os.makedirs(OUT, exist_ok=True)
rows = json.load(open(f'{ROOT}/summary.json'))

HEAD = r'''import numpy as np, json
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from PIL import Image

pi = {pi}
d = np.load('{npz}', allow_pickle=True)
img = d['image']; cloud = d['cloud']
edge = d['cloud_edge']; e_img = d['edge_img']
uv, dist = d['proj_uv'], d['proj_dist']
ok = d['proj_vis'] if 'proj_vis' in d else d['proj_ok']
K, T = d['K'], d['T']; fallback = bool(d['fallback'])
da3 = np.load('/home/data/return/paper_exam/FreeReg/idea-stage/pilots/da3_depth/%d.npy' % pi)
print('image edge px', int(e_img.sum()), '| cloud crease pts', int(edge.sum()),
      '| projected', int(ok.sum()), '| fallback(no object mask)', fallback)
print('align <=5px', round(float(np.mean(dist[ok] <= 5)), 3),
      '| <=10px', round(float(np.mean(dist[ok] <= 10)), 3))
'''

CELL_IMG = r'''fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
ax[1].imshow(img); ax[1].set_title('object-only image edges (no scene edges)'); ax[1].axis('off')
ys, xs = np.nonzero(e_img)
ax[1].scatter(xs[::1], ys[::1], s=0.4, c='lime', alpha=0.8)
plt.tight_layout(); plt.show()
'''

CELL_CLOUD = r'''# 3D: cloud + normal-crease points (pose-free, no image input)
E = cloud[edge]
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::2,0], y=cloud[::2,1], z=cloud[::2,2], mode='markers',
    marker=dict(size=1, color='#777'), name='cloud'))
fig.add_trace(go.Scatter3d(x=E[:,0], y=E[:,1], z=E[:,2], mode='markers',
    marker=dict(size=2.5, color='red'), name='normal creases'))
fig.update_layout(height=650, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / crease points red (bins appear as top rims + corners)')
fig.show()
'''

CELL_ANN = r'''import json
from scipy.spatial import cKDTree
ann = json.load(open('/home/data/return/paper_exam/FreeReg/idea-stage/pilots/mit76_annotation.json'))
pts = ann['image']['points']; ed = ann['image']['edges']
tree = cKDTree(np.stack(np.nonzero(e_img)[::-1], 1))
fig, ax = plt.subplots(figsize=(10, 7)); ax.imshow(img)
covs = []
for k, (i, j) in enumerate(ed):
    p = np.array([pts[i]['x'], pts[i]['y']]); q = np.array([pts[j]['x'], pts[j]['y']])
    T = np.linspace(0, 1, 30); S = p[None]*(1-T[:,None]) + q[None]*T[:,None]
    dd, _ = tree.query(S); m = float(np.mean(dd <= 3)); covs.append((k, i, j, m))
    col = 'lime' if m > 0.7 else ('orange' if m > 0.3 else 'red')
    ax.plot(S[:,0], S[:,1], c=col, lw=1.8)
    ax.text(*(S[len(S)//2]+[3,-3]), f'{k}', color=col, fontsize=8)
ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0); ax.axis('off')
ax.set_title('user annotation, colour = coverage by our object edges (<=3px)')
plt.tight_layout(); plt.show()
obj_edges = [m for (_, i, j, m) in covs if i < 17 and j < 17]
print('bin edges: n=%d, mean coverage<=3px = %.3f' % (len(obj_edges), np.mean(obj_edges)))
print('scene edges (floor/wall/whiteboard/corner):',
      [(k, round(m,2)) for (k, i, j, m) in covs if not (i < 17 and j < 17)])
'''

CELL_PROJ = r'''fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(img); ax.set_title('cloud crease points projected (GT pose), colour = distance to image edge (px)')
sc = ax.scatter(uv[ok,0], uv[ok,1], s=5, c=np.clip(dist[ok],0,20), cmap='turbo')
plt.colorbar(sc, ax=ax, fraction=0.03)
ax.axis('off'); plt.show()
'''

CELL_3D = r'''# 3D: cloud + cloud creases + image edges lifted by DA3 (GT pose, diagnostic)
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
    marker=dict(size=3, color='red'), name='cloud creases'))
fig.add_trace(go.Scatter3d(x=Xw[:,0], y=Xw[:,1], z=Xw[:,2], mode='markers',
    marker=dict(size=2, color='cyan'), name='image edges (DA3 lifted)'))
fig.update_layout(height=650, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / cloud creases red / DA3-lifted image edges cyan')
fig.show()
'''

for r in rows:
    pi = r['pair']
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(
            f"# E5 v3 pair {pi}: {r['tag']}\n\n"
            "**Image edges** = contours of object instances only (scene edges such as "
            "floor/wall/whiteboard/door are dropped), plus photometric/depth edges within "
            "15 px of the instance contour and long face-crease lines anchored on it. "
            "This is what makes the bin TOP appear.\n\n"
            "**Cloud edges** = normal-deviation creases (max angle between a point normal "
            "and its neighbours), pose-free and image-free. Bin top rims, vertical corners "
            "and face folds light up; the previous plane-based extractor lost the bins."),
        nbf.v4.new_code_cell(HEAD.format(pi=pi, npz=f'{ROOT}/{pi}.npz')),
        nbf.v4.new_code_cell(CELL_IMG),
        nbf.v4.new_code_cell(CELL_CLOUD),
        nbf.v4.new_code_cell(CELL_PROJ),
        nbf.v4.new_code_cell(CELL_3D),
        nbf.v4.new_markdown_cell(
            f"**Metrics**: image edge px {r['n_img_edge']}, cloud crease pts "
            f"{r['n_cloud_edge']}, visible {r.get('n_vis', 'n/a')}, on object {r.get('n_obj', 'n/a')}; "
            f"align(all visible)@5px {r['align5']:.3f}, @10px {r['align10']:.3f}; "
            f"align(on object)@5px {r.get('align5_obj', float('nan')):.3f}, "
            f"@10px {r.get('align10_obj', float('nan')):.3f}."),
    ]
    if pi == 0:
        nb['cells'].append(nbf.v4.new_code_cell(CELL_ANN))
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    path = f'{OUT}/pair_{pi:02d}.ipynb'
    nbf.write(nb, path)
    print('wrote', path)
