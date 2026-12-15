"""Build + execute the E0c edge-intersection flow notebook (pair1 & pair7)."""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB_PATH = ROOT / 'idea-stage/e0c_edge_corner_flow.ipynb'
nb = nbf.v4.new_notebook()
cells = []
cells.append(nbf.v4.new_markdown_cell("""# E0c 流程可视化：结构边网络 → 边交点角点（pair1 / pair7）

- 左：源 RGB（RGB 相机平面）+ 源侧结构边（C=红, B=橙, I=蓝）与角点（黄点）；对应点用绿圈。
- 右：目标深度（深度相机平面投影，K_T）+ 目标侧结构边与角点。
- 连线：同一对应角点（封存输出，seed 0）像素-点对应；GT 不参与方法。
- 底部：plotly 3D 显示目标点云与角点（仅可视化）。"""))
cells.append(nbf.v4.new_code_cell("""import os, sys, json, pickle
os.chdir('/home/data/return/paper_exam/FreeReg')
import numpy as np
import matplotlib
%matplotlib inline
import matplotlib.pyplot as plt
from PIL import Image
import plotly.graph_objects as go
import plotly.io as pio
pio.renderers.default = 'notebook'
sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M

SEALED = json.load(open('output/freereg_edgecorner/e0c_sealed_runs_v2.json'))

def project(x, K):
    x = np.asarray(x, float)
    z = max(x[2], 1e-6)
    return K[0,0]*x[0]/z + K[0,2], K[1,1]*x[1]/z + K[1,2]

def prep(idx):
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(idx)
    S = M.fit_planes_labels(Ls, Ds, C.K_S, max_planes=14)
    T = M.fit_planes_labels(Lt, Dt, C.K_T, max_planes=14)
    Es = M.extract_edges(S, Ls, Ds, C.K_S, rgb=rgb, is_source=True)
    Et = M.extract_edges(T, Lt, Dt, C.K_T, rgb=None, is_source=False)
    CS = M.extract_corners(S, Es, is_source=True)
    CT = M.extract_corners(T, Et, is_source=False)
    return dict(e=e, scene=scene, rgb=rgb, Ds=Ds, Dt=Dt,
                Es=Es, Et=Et, CS=CS, CT=CT)

COL = {'C': 'red', 'B': 'orange', 'I': 'deepskyblue'}
"""))
cells.append(nbf.v4.new_code_cell("""def draw_pair(idx, arm='new-2nd', seed=0):
    P = prep(idx)
    rec = [r for r in SEALED if r['pair']==idx and r['arm']==arm and r['seed']==seed][0]
    import cv2
    rgb, Dt = P['rgb'], P['Dt']
    Hd, Wd = Dt.shape
    Hr, Wr = rgb.shape[:2]
    sx, sy = Wr / Wd, Hr / Hd
    canvas = np.zeros((Hr, 2*Wr+20, 3), np.uint8)
    canvas[:, :Wr] = rgb
    dep = (Dt > 0).astype(np.float32)
    dn = np.clip(Dt / max(np.percentile(Dt[Dt>0], 95), 1e-3), 0, 1) if dep.any() else np.zeros_like(Dt)
    right = np.stack([dn, dn, dn], -1)
    right = cv2.resize((right*255).astype(np.uint8), (Wr, Hr))
    canvas[:, Wr+20:2*Wr+20] = right
    fig, ax = plt.subplots(figsize=(15, 6.2))
    ax.imshow(canvas)
    # edges
    for side, edges, K, off, is_src, sf in [('S', P['Es'], C.K_S, 0, True, (1,1)), ('T', P['Et'], C.K_T, Wr+20, False, (sx,sy))]:
        for e in edges:
            if e['type'] == 'I' and not is_src:
                continue
            u0 = project(e['p0'], K); u1 = project(e['p1'], K)
            ax.plot([u0[0]*sf[0]+off, u1[0]*sf[0]+off], [u0[1]*sf[1], u1[1]*sf[1]], '-', color=COL[e['type']], lw=1.0, alpha=0.55)
    # corners
    uvS, uvT = [], []
    for c in P['CS']:
        u = project(c['x'], C.K_S); uvS.append(u)
        ax.plot(u[0], u[1], 'o', color='gold', ms=3.5, mec='k', mew=0.4)
    for c in P['CT']:
        u = project(c['x'], C.K_T); uvT.append(u)
        ax.plot(u[0]*sx+Wr+20, u[1]*sy, 'o', color='limegreen', ms=3.5, mec='k', mew=0.4)
    # sealed correspondences
    corr_list = rec.get('raw_corr') or rec.get('correspondences', [])
    for k, corr in enumerate(corr_list):
        s_i, t_i, xs, xt = corr[0], corr[1], corr[2], corr[3]
        us = project(xs, C.K_S); ut = project(xt, C.K_T)
        ut = (ut[0]*sx+Wr+20, ut[1]*sy)
        ax.plot([us[0], ut[0]], [us[1], ut[1]], '-', color='magenta', lw=1.1, alpha=0.8)
        ax.plot(us[0], us[1], 'o', mfc='none', mec='magenta', ms=8, mew=1.2)
        ax.plot(ut[0], ut[1], 'o', mfc='none', mec='magenta', ms=8, mew=1.2)
    ax.set_title(f'pair {idx} {P["scene"]} arm={arm} route={rec["route"]} '
                 f'n_inl={rec.get("n_inlier")} corr={len(corr_list)}'
                 f'  (red=C orange=B blue=I; gold/lime corners; magenta=correspondence)')
    ax.axis('off')
    plt.tight_layout()
    out = f'idea-stage/figures/e0c_pair{idx}_{arm}.png'
    plt.savefig(out, dpi=140, bbox_inches='tight')
    plt.show()
    print('saved', out)

draw_pair(1, 'new-2nd')
draw_pair(7, 'new-2nd')
"""))
cells.append(nbf.v4.new_code_cell("""# plotly 3D: target point cloud + target edge-intersection corners (visualisation only)
from experiments.freereg_structcorr.e0_plane_pose import backproject
P = prep(1)
X = backproject(P['Dt'], C.K_T)
pts = X[P['Dt'] > 0][::40]
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2], mode='markers',
                           marker=dict(size=1.2, color=pts[:,2], colorscale='Viridis', opacity=0.6),
                           name='target cloud'))
cx = np.stack([c['x'] for c in P['CT']]) if P['CT'] else np.zeros((0,3))
fig.add_trace(go.Scatter3d(x=cx[:,0], y=cx[:,1], z=cx[:,2], mode='markers',
                           marker=dict(size=4, color='limegreen', line=dict(color='black', width=0.5)),
                           name='edge-intersection corners'))
fig.update_layout(title='pair1 target cloud + edge-intersection corners (K_T frame)', height=520)
fig.show()
"""))
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, NB_PATH)
print('notebook written', NB_PATH)
