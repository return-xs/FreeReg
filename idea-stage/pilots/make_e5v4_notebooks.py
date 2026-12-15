"""Per-pair notebooks for E5 v4: structural (spatial-anchor) edges on both sides."""
import json
import os

import nbformat as nbf

ROOT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e5v4'
OUT = f'{ROOT}/notebooks'
os.makedirs(OUT, exist_ok=True)
rows = json.load(open(f'{ROOT}/summary.json'))

HEAD = r'''import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

pi = {pi}
d = np.load('{npz}', allow_pickle=True)
img = d['image']; cloud = d['cloud']
E = cloud[d['cloud_edge']]; C = cloud[d['cloud_crease']]; J = cloud[d['cloud_junction']]
e_img = d['edge_img']; uv = d['proj_uv']; vis = d['proj_vis']; dist = d['proj_dist']
K, T = d['K'], d['T']
da3 = np.load('/home/data/return/paper_exam/FreeReg/idea-stage/pilots/da3_depth/%d.npy' % pi)
print('image structural edge px', int(e_img.sum()), '| cloud edges', int(len(E)),
      '= crease', int(len(C)), '+ junction', int(len(J)), '| visible projected', int(vis.sum()))
print('align <=5px', round(float(np.mean(dist[vis] <= 5)), 3),
      '| <=10px', round(float(np.mean(dist[vis] <= 10)), 3))
'''

CELL_IMG = r'''fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
ax[1].imshow(img); ax[1].set_title('structural image edges (walls / corners / objects)'); ax[1].axis('off')
ys, xs = np.nonzero(e_img)
ax[1].scatter(xs, ys, s=0.4, c='lime', alpha=0.8)
plt.tight_layout(); plt.show()
'''

CELL_CLOUD = r'''fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::2,0], y=cloud[::2,1], z=cloud[::2,2], mode='markers',
    marker=dict(size=1, color='#777'), name='cloud'))
fig.add_trace(go.Scatter3d(x=C[:,0], y=C[:,1], z=C[:,2], mode='markers',
    marker=dict(size=2.5, color='red'), name='normal crease'))
fig.add_trace(go.Scatter3d(x=J[:,0], y=J[:,1], z=J[:,2], mode='markers',
    marker=dict(size=2.5, color='orange'), name='plane junction'))
fig.update_layout(height=650, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / creases red / plane junctions orange')
fig.show()
'''

CELL_PROJ = r'''fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(img); ax.set_title('cloud structural edges projected (GT), colour = distance to image edge (px)')
sc = ax.scatter(uv[vis,0], uv[vis,1], s=5, c=np.clip(dist[vis],0,20), cmap='turbo')
plt.colorbar(sc, ax=ax, fraction=0.03); ax.axis('off'); plt.show()
'''

CELL_3D = r'''ys, xs = np.nonzero(e_img)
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
fig.update_layout(height=650, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / cloud structural edges red / DA3-lifted image edges cyan')
fig.show()
'''

for r in rows:
    pi = r['pair']
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(
            f"# E5 v4 pair {pi}: {r['tag']}\n\n"
            "**Structural edges for spatial anchoring** (user directive): both sides use the same "
            "language - surface junctions, creases, long structural lines, stable silhouettes. "
            "Image side keeps walls / floor / door frames (no longer object-only), and drops "
            "print, logos and fabric texture (sigma=2 blur + long lines). Cloud side combines "
            "normal creases with plane junctions (wall corners, floor-wall lines)."),
        nbf.v4.new_code_cell(HEAD.format(pi=pi, npz=f'{ROOT}/{pi}.npz')),
        nbf.v4.new_code_cell(CELL_IMG),
        nbf.v4.new_code_cell(CELL_CLOUD),
        nbf.v4.new_code_cell(CELL_PROJ),
        nbf.v4.new_code_cell(CELL_3D),
        nbf.v4.new_markdown_cell(
            f"**Metrics**: image edge px {r['n_img_edge']}, cloud edges {r['n_cloud_edge']} "
            f"(crease {r['n_crease']}, junction {r['n_junction']}), visible {r['n_vis']}; "
            f"align@5px {r['align5']:.3f}, align@10px {r['align10']:.3f}."),
    ]
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    path = f'{OUT}/pair_{pi:02d}.ipynb'
    nbf.write(nb, path)
    print('wrote', path)
