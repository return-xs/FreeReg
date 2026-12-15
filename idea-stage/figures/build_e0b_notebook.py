"""Build and execute the E0b pair1/6/7 flow notebook (image side vs point-cloud side)."""
from pathlib import Path
import nbformat as nbf

ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB_PATH = ROOT / 'idea-stage/e0b_flow_pair167.ipynb'

nb = nbf.v4.new_notebook()
cells = []
cells.append(nbf.v4.new_markdown_cell("""# E0b 关键点图流程：pair 1 / 6 / 7（图像侧 vs 点云侧）

- **图像侧（source）**：源 RGB + DA3 米制深度；用 **RGB 内参 K_S** 把原始源点云投影渲染到 RGB 图，并叠加图像侧关键点。
- **点云侧（target）**：目标 measured depth；用 **深度相机内参 K_T** 把原始目标点云投影渲染到深度图，并叠加点云侧关键点。
- 关键点：红=三面交点，蓝=折棱端点；只保留物理交点（三面交点在三平面边界 0.12m 内；折棱端点与第三平面边界相接）。
- GT 位姿只在最后一幅“GT 对齐”图里用于可视化/评测，不进入方法。

指标按用户修正：**IR / RR（官方 20°/0.5m）/ RRE / RTE**；不使用 5°/0.2m。"""))

cells.append(nbf.v4.new_code_cell("""import os, sys, json, pickle
os.chdir('/home/data/return/paper_exam/FreeReg')
from pathlib import Path
import numpy as np
%matplotlib inline
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image
from IPython.display import Image as IPImage, display
import plotly.graph_objects as go
import plotly.io as pio
pio.renderers.default = 'notebook'
sys.path.insert(0, '.')
from experiments.freereg_creasepnp import common as C
from experiments.freereg_structcorr.e0_plane_pose import (
    fit_planes, backproject, CACHE, DA3, EDGE, OUT)
from experiments.freereg_structcorr.e0b_keypoints import (
    extract_keypoints, kp_pairs, ransac_kp)

FIGDIR = Path('idea-stage/figs_structview'); FIGDIR.mkdir(parents=True, exist_ok=True)
DATA = pickle.load(open(CACHE, 'rb'))['scannet']
ROWS = {r['pair']: r for r in json.load(open(OUT / 'e0b_run3.json'))}

def load(idx):
    e = DATA[idx]; scene, src, tgt = e['pair']
    Ds = np.load(DA3 / scene / 'zoe' / f'{src}.depth.gen.npy').astype(np.float32)
    Ds[~np.isfinite(Ds) | (Ds <= 0)] = 0
    Dt = np.array(Image.open(Path('data/scannet') / scene / 'query' /
                             f'{tgt}.dense.depth.png')).astype(np.float32) / 1000.0
    Dt[Dt < 0.05] = 0
    Ls = np.load(EDGE / f'src_edges_{scene}_{src}.npz')['L']
    Lt = np.load(EDGE / f'tgt_labels_{scene}_{tgt}.npz')['L']
    rgb = np.array(Image.open(Path('data/scannet') / scene / 'query' /
                              f'{src}.color.png').convert('RGB'))
    S = fit_planes(Ls, Ds, C.K_S, max_planes=14)
    T = fit_planes(Lt, Dt, C.K_T, max_planes=14)
    KS = extract_keypoints(S); KT = extract_keypoints(T)
    pairs = kp_pairs(KS, KT)
    kp = ransac_kp(KS, KT, pairs)
    return dict(e=e, scene=scene, src=src, tgt=tgt, Ds=Ds, Dt=Dt,
                Ls=Ls, Lt=Lt, rgb=rgb, S=S, T=T, KS=KS, KT=KT,
                pairs=pairs, kp=kp)

def project(X, K):
    z = np.maximum(X[:, 2], 1e-6)
    u = K[0, 0] * X[:, 0] / z + K[0, 2]
    v = K[1, 1] * X[:, 1] / z + K[1, 2]
    return u, v

def cloud_splat(D, K):
    \"\"\"Render the raw point cloud with K, colored by depth (fixed robust window).\"\"\"
    from scipy import ndimage as ndi
    X = backproject(D, K)
    valid = D > 0
    P = X[valid]
    u, v = project(P, K)
    H, W = D.shape
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    z = P[:, 2]
    zbuf = np.full((H, W), np.inf, np.float32)
    np.minimum.at(zbuf, (vi, ui), z)
    hit = np.isfinite(zbuf)
    dist, (iy, ix) = ndi.distance_transform_edt(~hit, return_indices=True)
    fill = (~hit) & (dist <= 2.0)
    zbuf[fill] = zbuf[iy[fill], ix[fill]]; hit = hit | fill
    zlo, zhi = np.percentile(z, [5, 95])
    t = np.clip((np.where(hit, zbuf, zlo) - zlo) / max(zhi - zlo, 1e-6), 0, 1)
    img = np.zeros((H, W, 3), np.float32)
    img[hit] = cm.turbo(t[hit])[..., :3]
    return img, hit

def kp_color(ks):
    return ['#d62728' if k['type'] == 'triple' else '#1f77b4' for k in ks]

def show_pair(idx):
    d = load(idx); r = ROWS.get(idx, {})
    e = d['e']; gt = e['gt']; Rg, tg = gt[:3, :3], gt[:3, 3]
    S, T, KS, KT = d['S'], d['T'], d['KS'], d['KT']
    print(f"pair {idx} {d['scene']} {d['src']}(image) -> {d['tgt']}(cloud)")
    print(f"planes image/cloud = {len(S)}/{len(T)}; keypoints image/cloud = {len(KS)}/{len(KT)}; "
          f"candidate pairs = {len(d['pairs'])}")
    print('kp RANSAC:', 'None' if d['kp'] is None else f"inliers={d['kp']['n']}")
    print('result:', {k: r.get(k) for k in
                      ('route','IR','rre','rte','kp_inlier','n_plane','reason')})
    print(f"invalid depth fraction: image side {np.mean(d['Ds'] <= 0):.3f}, "
          f"cloud side {np.mean(d['Dt'] <= 0):.3f}")

    # image side: source RGB + raw source cloud (K_S) + image keypoints
    # cloud side: target depth + raw target cloud (K_T) + cloud keypoints
    cs, hs = cloud_splat(d['Ds'], C.K_S)
    ct, ht = cloud_splat(d['Dt'], C.K_T)
    fig, ax = plt.subplots(1, 2, figsize=(17, 5.0))
    ax[0].imshow(d['rgb']); ax[0].imshow(cs, alpha=0.40)
    if KS:
        u, v = project(np.stack([k['x'] for k in KS]), C.K_S)
        ax[0].scatter(u, v, c=kp_color(KS), s=34, edgecolors='white', linewidths=0.7,
                      label='image keypoints (red=triple, blue=crease)')
    Hs, Ws = d['rgb'].shape[:2]
    ax[0].set_xlim(0, Ws); ax[0].set_ylim(Hs, 0)
    ax[0].set_title(f'IMAGE side (pair {idx}): RGB + raw source cloud via K_S + image keypoints')
    ax[0].axis('off'); ax[0].legend(loc='lower right', fontsize=8)
    ax[1].imshow(ct)
    if KT:
        u, v = project(np.stack([k['x'] for k in KT]), C.K_T)
        ax[1].scatter(u, v, c=kp_color(KT), s=34, edgecolors='white', linewidths=0.7,
                      label='cloud keypoints (red=triple, blue=crease)')
    Ht, Wt = d['Dt'].shape[:2]
    ax[1].set_xlim(0, Wt); ax[1].set_ylim(Ht, 0)
    ax[1].set_title(f'CLOUD side (pair {idx}): raw target cloud via K_T + cloud keypoints')
    ax[1].axis('off'); ax[1].legend(loc='lower right', fontsize=8)
    plt.tight_layout(); plt.show()
    f0 = FIGDIR / f'e0b_pair{idx}_img.png'; fig.savefig(f0, dpi=110); plt.close(fig)
    display(IPImage(filename=str(f0), width=1200))

    # 3D in each camera frame (no mixing)
    fig = plt.figure(figsize=(17, 5.2))
    for k, (D, K, kps, ttl) in enumerate((
            (d['Ds'], C.K_S, KS, 'IMAGE side / source camera (K_S)'),
            (d['Dt'], C.K_T, KT, 'CLOUD side / depth camera (K_T)'))):
        ax3 = fig.add_subplot(1, 2, k + 1, projection='3d')
        X = backproject(D, K); ok = D > 0
        P = X[ok][::max(1, ok.sum() // 6000)]
        ax3.scatter(P[:, 0], P[:, 1], P[:, 2], s=0.5, c=P[:, 2], cmap='viridis', alpha=0.35)
        if kps:
            Q = np.stack([q['x'] for q in kps])
            ax3.scatter(Q[:, 0], Q[:, 1], Q[:, 2], c=kp_color(kps), s=14, depthshade=False)
        ax3.set_title(ttl, fontsize=9)
        ax3.set_xlabel('x'); ax3.set_ylabel('y'); ax3.set_zlabel('z')
        ax3.view_init(elev=18, azim=-70)
    plt.tight_layout(); plt.show()
    f1 = FIGDIR / f'e0b_pair{idx}_cloud3d.png'; fig.savefig(f1, dpi=110); plt.close(fig)
    display(IPImage(filename=str(f1), width=1200))

    # GT alignment (evaluation / viz only): source cloud+keypoints into target frame
    fig = go.Figure()
    Xt = backproject(d['Dt'], C.K_T); okt = d['Dt'] > 0
    Pt = Xt[okt][::max(1, okt.sum() // 6000)]
    fig.add_trace(go.Scatter3d(x=Pt[:, 0], y=Pt[:, 1], z=Pt[:, 2], mode='markers',
                               name='target cloud (K_T)', marker=dict(size=1, color='lightgray', opacity=0.5)))
    Xs = backproject(d['Ds'], C.K_S); oks = d['Ds'] > 0
    Ps = Xs[oks][::max(1, oks.sum() // 6000)] @ Rg.T + tg
    fig.add_trace(go.Scatter3d(x=Ps[:, 0], y=Ps[:, 1], z=Ps[:, 2], mode='markers',
                               name='source cloud (GT-transformed, viz only)',
                               marker=dict(size=1, color='royalblue', opacity=0.4)))
    if KT:
        Q = np.stack([q['x'] for q in KT])
        fig.add_trace(go.Scatter3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], mode='markers',
                                   name='cloud keypoints', marker=dict(size=3, color=kp_color(KT))))
    if KS:
        Q = np.stack([q['x'] for q in KS]) @ Rg.T + tg
        fig.add_trace(go.Scatter3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], mode='markers',
                                   name='image keypoints (GT frame, viz only)',
                                   marker=dict(size=3, color=kp_color(KS), symbol='diamond')))
    if d['kp'] is not None:
        for i, j in zip(d['kp']['inl_s'], d['kp']['inl_t']):
            a = KS[int(i)]['x'] @ Rg.T + tg; b = KT[int(j)]['x']
            fig.add_trace(go.Scatter3d(x=[a[0], b[0]], y=[a[1], b[1]], z=[a[2], b[2]],
                                       mode='lines', line=dict(color='green', width=3),
                                       showlegend=False))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=30, b=0),
                      title=f'pair {idx}: GT alignment (evaluation only) + keypoint matches')
    fig.show()"""))

for idx in (1, 6, 7):
    cells.append(nbf.v4.new_markdown_cell(f"## pair {idx}"))
    cells.append(nbf.v4.new_code_cell(f"show_pair({idx})"))

cells.append(nbf.v4.new_markdown_cell("""## 读图要点

- 左图是**图像侧**：RGB 内参 K_S 渲染原始源点云 + 图像侧关键点；右图是**点云侧**：深度内参 K_T 渲染原始目标点云 + 点云侧关键点。
- 3D 两幅分别在各自主相机系，不混合；最后一幅才用 GT 把源侧搬到目标系，仅可视化/评测。
- pair1：目标侧三面交点极少（1–2 个），图像侧多 → 关键点对不足，弃配。
- pair6：图像侧关键点只有 3 个、候选对 0 → 关键点路线失败，回退平面仍 53°/5.5m。
- pair7：图像/点云关键点 18/29、5 个 RANSAC 内点；关键点位姿 7.71°/0.270m，平面只匹配 2 个。
- 结论：瓶颈是**点云侧平面/角点覆盖**；下一步先提升平面分割或加不依赖平面标签的曲率/脊谷关键点。"""))

nb['cells'] = cells
nbf.write(nb, NB_PATH)
print('wrote', NB_PATH)
