"""Generate per-pair notebooks for E5 v2 (instance edges + surface-patch edges)."""
import json
import os

import nbformat as nbf

ROOT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e5v2'
OUT = f'{ROOT}/notebooks'
os.makedirs(OUT, exist_ok=True)
rows = json.load(open(f'{ROOT}/summary.json'))

HEAD = r'''import numpy as np, json
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from PIL import Image

pi = {pi}
d = np.load('{npz}', allow_pickle=True)
img = d['image']; cloud = d['cloud']; Pc = d['cloud_pts']
patch = d['patch']; edge = d['edge_cloud']
e_img = d['edge_img']
u, v, ok, dist = d['proj_uv'][:,0], d['proj_uv'][:,1], d['proj_ok'], d['proj_dist']
K, T = d['K'], d['T']
da3 = np.load('/home/data/return/paper_exam/FreeReg/idea-stage/pilots/da3_depth/%d.npy' % pi)
print('instances', int(d['n_inst']), '| image edge px', int(e_img.sum()),
      '| cloud edge pts', int(edge.sum()))
print('align <=5px', round(float(np.mean(dist[ok] <= 5)), 3),
      '| <=10px', round(float(np.mean(dist[ok] <= 10)), 3))
'''

CELL_IMG = r'''fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(img); ax[0].set_title('RGB (edges come from instance masks)'); ax[0].axis('off')
ys, xs = np.nonzero(e_img)
ax[1].imshow(img); ax[1].set_title('instance-boundary edges'); ax[1].axis('off')
ax[1].scatter(xs[::2], ys[::2], s=0.3, c='lime', alpha=0.7)
plt.tight_layout(); plt.show()
'''

CELL_CLOUD = r'''# 3D: surface patches (colour) + surface-junction/boundary edges (red)
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=Pc[:,0], y=Pc[:,1], z=Pc[:,2], mode='markers',
    marker=dict(size=1.5, color=patch, colorscale='Turbo'), name='surface patches'))
E = Pc[edge]
fig.add_trace(go.Scatter3d(x=E[:,0], y=E[:,1], z=E[:,2], mode='markers',
    marker=dict(size=2.5, color='red'), name='surface edges'))
OE = d['obj_edge_3d'] if 'obj_edge_3d' in d else np.zeros((0,3))
if len(OE):
    fig.add_trace(go.Scatter3d(x=OE[:,0], y=OE[:,1], z=OE[:,2], mode='markers',
        marker=dict(size=3, color='magenta'), name='lifted object boundary'))
fig.update_layout(height=650, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud coloured by surface patch; red = patch junctions / boundaries')
fig.show()
'''

CELL_PROJ = r'''fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(img); ax.set_title('projected cloud edges, colour = distance to image edge (px)')
sel = ok
sc = ax.scatter(u[sel], v[sel], s=4, c=np.clip(dist[sel], 0, 20), cmap='turbo')
if 'obj_edge_uv' in d and len(d['obj_edge_uv']):
    ou = d['obj_edge_uv'][:,0]; ov = d['obj_edge_uv'][:,1]; oo = d['obj_edge_ok']
    ax.scatter(ou[oo], ov[oo], s=6, c='magenta', label='lifted object boundary')
    ax.legend()
plt.colorbar(sc, ax=ax, fraction=0.03)
ax.axis('off'); plt.show()
'''

CELL_3D = r'''# 3D: cloud + cloud edges + image edges lifted by DA3 (GT pose, diagnostic)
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
    marker=dict(size=3, color='red'), name='cloud surface edges'))
fig.add_trace(go.Scatter3d(x=Xw[:,0], y=Xw[:,1], z=Xw[:,2], mode='markers',
    marker=dict(size=2, color='cyan'), name='image edges (DA3 lifted)'))
if 'obj_edge_3d' in d and len(d['obj_edge_3d']):
    O = d['obj_edge_3d']
    fig.add_trace(go.Scatter3d(x=O[:,0], y=O[:,1], z=O[:,2], mode='markers',
        marker=dict(size=3, color='magenta'), name='lifted object boundary'))
fig.update_layout(height=650, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / surface edges red / DA3-lifted image edges cyan')
fig.show()
'''

for r in rows:
    pi = r['pair']
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(
            f"# E5 v2 pair {pi}: {r['tag']}\n\n"
            "Image edges = SAM 3 instance boundaries (no texture edges). "
            "Cloud edges = plane junctions + planar surface boundaries (no z-buffer holes)."),
        nbf.v4.new_code_cell(HEAD.format(pi=pi, npz=f'{ROOT}/{pi}.npz')),
        nbf.v4.new_code_cell(CELL_IMG),
        nbf.v4.new_code_cell(CELL_CLOUD),
        nbf.v4.new_code_cell(CELL_PROJ),
        nbf.v4.new_code_cell(CELL_3D),
        nbf.v4.new_markdown_cell(
            f"**Metrics**: instances {r['n_inst']}, image edge px {r['n_img_edge']}, "
            f"cloud edge pts {r['n_cloud_edge']}, align@5px {r['align5']:.3f}, "
            f"align@10px {r['align10']:.3f}."),
    ]
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    path = f'{OUT}/pair_{pi:02d}.ipynb'
    nbf.write(nb, path)
    print('wrote', path)
