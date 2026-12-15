"""Generate one interactive notebook per pair for E5 (edges + 3D relation view).

Each notebook loads `idea-stage/pilots/e5/<pi>.npz` and shows, in order:
  1. the RGB image with image edges and projected cloud edges;
  2. DA3 depth next to the GT-pose rendered (inpainted) depth;
  3. an interactive plotly 3D scene: point cloud, cloud edges, image edges
     lifted by DA3, so the two modalities can be rotated together;
  4. the edge metrics for this pair.
"""
import json
import os

import nbformat as nbf

ROOT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e5'
OUT = f'{ROOT}/notebooks'
os.makedirs(OUT, exist_ok=True)
rows = json.load(open('idea-stage/pilots/e5_artifacts.json'))

HEAD = r'''import numpy as np, json
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from PIL import Image

pi = {pi}
d = np.load('{npz}')
img, da3, dr = d['image'], d['da3'], d['render_depth']
e_img, e_cl = d['edge_img'], d['edge_cloud']
u, v, ok, dist = d['proj_uv'][:,0], d['proj_uv'][:,1], d['proj_ok'], d['proj_dist']
K, T = d['K'], d['T']
cloud = d['cloud']; ce3 = d['cloud_edge_3d']
print('image edges', int(e_img.sum()), '| cloud edges', int(e_cl.sum()))
print('align <=5px', round(float(np.mean(dist[ok] <= 5)), 3),
      '| <=10px', round(float(np.mean(dist[ok] <= 10)), 3))
'''

CELL_IMG = r'''fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(img); ax[0].set_title('RGB + image edges'); ax[0].axis('off')
ys, xs = np.nonzero(e_img)
ax[0].scatter(xs[::3], ys[::3], s=0.4, c='lime', alpha=0.6)
ax[1].imshow(img); ax[1].set_title('projected cloud edges (GT pose), color = distance'); ax[1].axis('off')
sel = ok
sc = ax[1].scatter(u[sel], v[sel], s=2, c=np.clip(dist[sel], 0, 20), cmap='turbo')
plt.colorbar(sc, ax=ax[1], fraction=0.03, label='px to nearest image edge')
plt.tight_layout(); plt.show()
'''

CELL_DEPTH = r'''fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(da3, cmap='inferno'); ax[0].set_title('DA3 monocular depth (m)'); ax[0].axis('off')
ax[1].imshow(dr, cmap='inferno'); ax[1].set_title('rendered cloud depth, inpainted (m)'); ax[1].axis('off')
plt.tight_layout(); plt.show()
'''

CELL_3D = r'''# lift image edges with DA3 into the cloud frame (GT pose, diagnostic)
ys, xs = np.nonzero(e_img)
step = max(1, len(xs)//4000)
xs, ys = xs[::step], ys[::step]
z = da3[ys, xs]
Xc = np.stack([(xs-K[0,2])/K[0,0]*z, (ys-K[1,2])/K[1,1]*z, z], 1)
Xw = (Xc - T[:3,3]) @ T[:3,:3]

fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::6,0], y=cloud[::6,1], z=cloud[::6,2],
                           mode='markers', marker=dict(size=1, color='lightgray'),
                           name='cloud'))
fig.add_trace(go.Scatter3d(x=ce3[:,0], y=ce3[:,1], z=ce3[:,2], mode='markers',
                           marker=dict(size=3, color='red'), name='cloud edges'))
fig.add_trace(go.Scatter3d(x=Xw[:,0], y=Xw[:,1], z=Xw[:,2], mode='markers',
                           marker=dict(size=2, color='cyan'), name='image edges (DA3 lifted)'))
fig.update_layout(height=650, scene=dict(bgcolor='black',
                  xaxis=dict(visible=False), yaxis=dict(visible=False),
                  zaxis=dict(visible=False)),
                  paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
                  title='cloud (gray) / cloud edges (red) / image edges lifted (cyan)')
fig.show()
'''

for r in rows:
    pi = r['pair']
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(
            f"# E5 pair {pi}: {r['tag']}\n\n"
            "Steps: image edges → projected cloud edges → DA3 vs rendered depth → "
            "interactive 3D of cloud edges and DA3-lifted image edges."),
        nbf.v4.new_code_cell(HEAD.format(pi=pi, npz=f'{ROOT}/{pi}.npz')),
        nbf.v4.new_code_cell(CELL_IMG),
        nbf.v4.new_code_cell(CELL_DEPTH),
        nbf.v4.new_code_cell(CELL_3D),
        nbf.v4.new_markdown_cell(
            f"**Metrics**: image edges {r['n_img_edge']}, cloud edges {r['n_cloud_edge']}, "
            f"align@5px {r['align5']:.3f}, align@10px {r['align10']:.3f}, "
            f"near/far sign agreement {r['relation_agree']:.3f}."),
    ]
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    path = f'{OUT}/pair_{pi:02d}.ipynb'
    nbf.write(nb, path)
    print('wrote', path)
