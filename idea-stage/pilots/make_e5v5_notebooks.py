"""Per-pair notebooks for E5 v5: structural LINE segments on both sides."""
import json
import os

import nbformat as nbf

ROOT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e5v5'
OUT = f'{ROOT}/notebooks'
os.makedirs(OUT, exist_ok=True)
rows = json.load(open(f'{ROOT}/summary.json'))

HEAD = r'''import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

pi = {pi}
d = np.load('{npz}', allow_pickle=True)
img = d['image']; cloud = d['cloud']
E = cloud[d['cloud_edge']]
e_img = d['edge_img']; uv = d['proj_uv']; ok = d['proj_ok']; dist = d['proj_dist']
K, T = d['K'], d['T']
da3 = np.load('/home/data/return/paper_exam/FreeReg/idea-stage/pilots/da3_depth/%d.npy' % pi)
print('image segments', int(d['n_img_seg']), 'px', int(e_img.sum()),
      '| cloud segments', int(d['n_seg']), 'pts', int(len(E)))
print('projected cloud segment pts', int(ok.sum()),
      '| <=5px', round(float(np.mean(dist[ok] <= 5)), 3),
      '| <=10px', round(float(np.mean(dist[ok] <= 10)), 3))
'''

CELL_IMG = r'''fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
ax[1].imshow(img); ax[1].set_title('geometry-validated segments + junctions')
ax[1].axis('off')
ys, xs = np.nonzero(e_img)
ax[1].scatter(xs, ys, s=2, c='lime')
plt.tight_layout(); plt.show()
'''

CELL_CLOUD = r'''fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::2,0], y=cloud[::2,1], z=cloud[::2,2], mode='markers',
    marker=dict(size=1, color='#777'), name='cloud'))
fig.add_trace(go.Scatter3d(x=E[:,0], y=E[:,1], z=E[:,2], mode='markers',
    marker=dict(size=2.5, color='red'), name='line-supported segment points'))
fig.update_layout(height=650, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / 3D line-supported segment points red')
fig.show()
'''

CELL_PROJ = r'''fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(img); ax.set_title('cloud segments projected (GT), colour = distance to image segment (px)')
sc = ax.scatter(uv[ok,0], uv[ok,1], s=6, c=np.clip(dist[ok],0,20), cmap='turbo')
plt.colorbar(sc, ax=ax, fraction=0.03); ax.axis('off'); plt.show()
'''

CELL_3D = r'''# 3D: image segments lifted by DA3 ONLY where DA3 agrees with the cloud
# render, so occluded/hallucinated regions do not create phantom points
import sys
sys.path.insert(0, '/home/data/return/paper_exam/FreeReg/idea-stage/pilots')
from cn_crossmodal_pilot import render_depth
dr = render_depth(cloud, K, T, img.shape[0], img.shape[1], splat=2)
ys, xs = np.nonzero(e_img)
z = da3[ys, xs]; zr = dr[ys, xs]
okz = np.isfinite(z) & np.isfinite(zr) & (np.abs(z - zr) < 0.15)
xs, ys, z = xs[okz], ys[okz], z[okz]
step = max(1, len(xs)//4000)
xs, ys, z = xs[::step], ys[::step], z[::step]
Xc = np.stack([(xs-K[0,2])/K[0,0]*z, (ys-K[1,2])/K[1,1]*z, z], 1)
Xw = (Xc - T[:3,3]) @ T[:3,:3]
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=cloud[::6,0], y=cloud[::6,1], z=cloud[::6,2],
    mode='markers', marker=dict(size=1, color='lightgray'), name='cloud'))
fig.add_trace(go.Scatter3d(x=E[:,0], y=E[:,1], z=E[:,2], mode='markers',
    marker=dict(size=3, color='red'), name='cloud segments'))
fig.add_trace(go.Scatter3d(x=Xw[:,0], y=Xw[:,1], z=Xw[:,2], mode='markers',
    marker=dict(size=2, color='cyan'), name='image segments (depth-consistent lift)'))
fig.update_layout(height=650, scene=dict(bgcolor='black',
    xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
    paper_bgcolor='black', margin=dict(l=0,r=0,b=0,t=30),
    title='cloud grey / cloud segments red / image segments cyan (consistent lift only)')
fig.show()
'''

for r in rows:
    pi = r['pair']
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(
            f"# E5 v5 pair {pi}: {r['tag']}\n\n"
            "**Structural LINE segments.** Image: Hough segments on a blurred image, kept only "
            "when the geometry changes across them (DA3 depth jump > 2 cm or normal turn > 20 deg); "
            "colour-only patches, texture and black letterbox borders are dropped; junctions where "
            "segments meet. Cloud: plane-pair junctions + boundaries of object-sized planes, then "
            "3D line RANSAC keeps only points that support a long straight segment."),
        nbf.v4.new_code_cell(HEAD.format(pi=pi, npz=f'{ROOT}/{pi}.npz')),
        nbf.v4.new_code_cell(CELL_IMG),
        nbf.v4.new_code_cell(CELL_CLOUD),
        nbf.v4.new_code_cell(CELL_PROJ),
        nbf.v4.new_code_cell(CELL_3D),
        nbf.v4.new_markdown_cell(
            f"**Metrics**: image segments {r['n_img_seg']} ({r['n_img_edge']} px), "
            f"cloud segments {r['n_cloud_seg']} ({r['n_cloud_edge']} pts); "
            f"projected <=5px {r['align5']:.3f}, <=10px {r['align10']:.3f}."),
    ]
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    path = f'{OUT}/pair_{pi:02d}.ipynb'
    nbf.write(nb, path)
    print('wrote', path)
