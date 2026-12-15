"""Build + execute a clean full-pipeline visualization notebook on pair 1.

Style follows idea-stage/pilots/pipeline_flow.ipynb: stage-by-stage panels,
_show() via explicit PNG buffer, native camera-plane cloud scatter, ConnectionPatch
correspondence lines, and a small plotly 3D view.
"""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB_PATH = ROOT / 'idea-stage/e0c_full_pipeline_pair1.ipynb'

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# E0c 完整处理流程可视化（pair 1：scene0578_01，源 RGB 9 ↔ 目标深度 10）

按实际执行顺序，把每个阶段的输入/输出画出来（不是汇总指标）。方法内不使用 GT；GT 只出现在最后的评测/对照面板（标 `[eval only]`）。

```
① 两侧成图：源 RGB / DA3 深度 / 透视法向 / 平面标签
             目标点云原生相机平面 / 法向 / 平面标签
② 平面拟合：(n,d)、支撑、边界
③ 结构边网络：C 两平面有限折棱 / B 深度不连续边界 / I 源侧图像结构线（吸附合并）
④ 关键角点 = 结构边之间的有限支撑交点（带入射边类型/方向/支撑）
⑤ 跨侧候选 + 尺度分布（候选对应距离比 → 加权直方图 → 众数 ŝ）
⑥ 二阶几何一致匹配 + 对应可视化（左图像平面 ↔ 右点云原生平面）
⑦ 位姿与 GT 对照（[eval only]）
```"""))

cells.append(nbf.v4.new_code_cell(r"""import os, sys, json, pickle
from pathlib import Path
root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))

import numpy as np, cv2
from collections import Counter
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from IPython.display import display as _d, Image as IPImage
import plotly.graph_objects as go
import plotly.io as pio
pio.renderers.default = 'notebook'

from experiments.freereg_creasepnp import common as C
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
from experiments.freereg_edgecorner import depth_edges as DE
from experiments.freereg_structcorr.e0_plane_pose import backproject

def _show(fig, path=None):
    from io import BytesIO
    from IPython.display import display, Image
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=115)
    if path:
        fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    display(Image(data=buf.getvalue()))

def _lab_rgb(L, seed=7):
    rng = np.random.default_rng(seed)
    pal = rng.integers(45, 255, size=(max(int(L.max()) + 2, 2), 3), dtype=np.uint8)
    out = np.zeros(L.shape + (3,), np.uint8)
    m = L >= 0
    out[m] = pal[L[m]]
    return out

def proj(x, K):
    x = np.asarray(x, float); z = max(float(x[2]), 1e-6)
    return K[0, 0] * x[0] / z + K[0, 2], K[1, 1] * x[1] / z + K[1, 2]

IDX = 1
e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(IDX)
GT = np.asarray(e['gt'], float)
Xs = backproject(Ds, C.K_S); Xt = backproject(Dt, C.K_T)
okt = (Dt > 0) & np.isfinite(Xt).all(-1)
ut = (C.K_T[0, 0] * Xt[..., 0] / np.maximum(Xt[..., 2], 1e-6) + C.K_T[0, 2])
vt = (C.K_T[1, 1] * Xt[..., 1] / np.maximum(Xt[..., 2], 1e-6) + C.K_T[1, 2])
zt = Xt[..., 2]
Hd, Wd = Dt.shape; Hr, Wr = rgb.shape[:2]
print('pair', IDX, scene, 'src frame', src, 'tgt frame', tgt)
print('source RGB', rgb.shape, ' K_S', np.round(C.K_S[:2], 1).tolist())
print('target depth', Dt.shape, ' K_T', np.round(C.K_T[:2], 1).tolist())
print('valid depth: source %.1f%%  target %.1f%%' % ((Ds > 0).mean()*100, (Dt > 0).mean()*100))
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## ① 两侧成图（深度图为主，法向图配合）

- 源侧：RGB → DA3 深度 → **深度图预处理/透视法向（25px 矩拟合）** → 平面标签；
- 目标侧：dense depth 有大量小孔/条纹，不能在稀疏点上硬做 PCA 平面；改为**先修深度图**（小孔 inpaint + 3/5 px 中值），再在深度网格上算法向与平面标签；
- 下图每张都是方法真实使用的中间量。"""))
cells.append(nbf.v4.new_code_cell(r"""S = M.fit_planes_labels(Ls, Ds, C.K_S, max_planes=14)
T = M.fit_planes_labels(Lt, Dt, C.K_T, max_planes=14)

# merged plane label maps
Ls_m = np.full_like(Ls, -1)
for pi, p in enumerate(S):
    for lab in p['labels']:
        Ls_m[Ls == lab] = pi
Lt_m = np.full_like(Lt, -1)
for pi, p in enumerate(T):
    for lab in p['labels']:
        Lt_m[Lt == lab] = pi
NS = np.stack([p['n'] for p in S]); NT = np.stack([p['n'] for p in T])

# depth-map-first cleaning + normals
Dsf, valid_s = DE.clean_depth(Ds)
Dtf, valid_t = DE.clean_depth(Dt)
Ns, plans, Xsf = DE.moment_normals(Dsf, C.K_S, 25)
Nt, plant, Xtf = DE.moment_normals(Dtf, C.K_T, 25)

def _depth_rgb(D):
    p95 = max(np.percentile(D[D > 0], 95), 1e-3)
    return (plt.cm.turbo(np.clip(D / p95, 0, 1))[..., :3] * 255).astype(np.uint8)

fig, ax = plt.subplots(2, 4, figsize=(20, 8.0))
ax[0, 0].imshow(rgb); ax[0, 0].set_title('source RGB', fontsize=10)
ax[0, 1].imshow(_depth_rgb(Ds)); ax[0, 1].set_title('source DA3 depth', fontsize=10)
ax[0, 2].imshow((Ns * 0.5 + 0.5)); ax[0, 2].set_title('source 25px normals (depth-first)', fontsize=10)
ax[0, 3].imshow(_lab_rgb(Ls_m, seed=11)); ax[0, 3].set_title('source plane labels (%d)' % len(S), fontsize=10)
ax[1, 0].imshow(_depth_rgb(Dtf)); ax[1, 0].set_title('target cleaned depth (inpaint+median)', fontsize=10)
ax[1, 1].imshow(valid_t, cmap='gray'); ax[1, 1].set_title('target valid depth mask', fontsize=10)
ax[1, 2].imshow((Nt * 0.5 + 0.5)); ax[1, 2].set_title('target 25px normals (depth-first)', fontsize=10)
ax[1, 3].imshow(_lab_rgb(Lt_m, seed=22)); ax[1, 3].set_title('target plane labels (%d)' % len(T), fontsize=10)
for a in ax.ravel():
    a.axis('off')
plt.tight_layout(); _show(fig, 'idea-stage/figures/e0c_full_pair1_stage1.png')
print('source planes:', len(S), 'target planes:', len(T))
print('target depth valid: %.1f%% -> cleaned in range %.2f..%.2f m' % (
    valid_t.mean()*100, Dtf[Dtf>0].min(), Dtf[Dtf>0].max()))
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## ② 深度图为主 + 法向图配合的结构边提取（替换旧平面交线/点云 PCA 版）

按用户意见重写结构边算子，两侧统一在**深度图网格**上做：

1. **主通道：深度不连续边**（depth jump，1/2/4 px 多尺度，相对+绝对阈值）→ 遮挡/轮廓边 B；
2. **深度派生的平面标签边界**（从深度平面分割得到，二面角≥8°，可见性门控 visible gate）→ 按深度跳变拆成 crease C / occlusion B；
3. **法向图配合**：25px 矩拟合侧平面转角（normal turn）作为 crease 通道的辅助与置信度；
4. 合并成 1-px 骨架（骨架化 + 小连通域过滤 + 毛刺剪枝），再在 3D 深度点上拟合有限段。

优势：点云稀疏/不成平面时不再依赖稀疏点 PCA；深度图即便有孔洞，修复后仍保留 2D 邻域和深度跳变证据。"""))
cells.append(nbf.v4.new_code_cell(r"""Es_d, info_s = DE.extract_depth_edges(Ds, C.K_S, rgb=rgb, L=Ls_m, plane_normals=NS, is_source=True)
Et_d, info_t = DE.extract_depth_edges(Dt, C.K_T, rgb=None, L=Lt_m, plane_normals=NT, is_source=False)
print('source depth-first edges:', len(Es_d), dict(Counter(e['type'] for e in Es_d)))
print('target depth-first edges:', len(Et_d), dict(Counter(e['type'] for e in Et_d)))

COL = {'C': '#e6194b', 'B': '#4363d8'}
# channel panels
fig, ax = plt.subplots(2, 4, figsize=(20, 8.0))
for row, info, name in [(0, info_s, 'source'), (1, info_t, 'target')]:
    ax[row, 0].imshow(info['d_score'], cmap='inferno', vmax=np.percentile(info['d_score'], 99.5))
    ax[row, 0].set_title(f'{name}: depth jump score (PRIMARY)  mask {int(info["d_mask"].sum())}px', fontsize=10)
    ax[row, 1].imshow(info['n_score'], cmap='inferno', vmax=np.percentile(info['n_score'], 99.5))
    ax[row, 1].set_title(f'{name}: 25px normal-turn angle (assist)  mask {int(info["n_mask"].sum())}px', fontsize=10)
    vis = np.zeros((*info['d_mask'].shape, 3), np.float32)
    vis[info['l_crease']] = [1.0, 0.1, 0.1]
    vis[info['l_occ']] = [0.2, 0.4, 1.0]
    ax[row, 2].imshow(vis)
    ax[row, 2].set_title(f'{name}: label boundary (red crease / blue occ)', fontsize=10)
    if row == 0:
        ax[row, 3].imshow(rgb)
    else:
        ax[row, 3].scatter(ut[okt], vt[okt], c=zt[okt], s=0.5, cmap='turbo', alpha=0.55)
        ax[row, 3].set_xlim(0, Wd); ax[row, 3].set_ylim(Hd, 0); ax[row, 3].set_aspect('equal')
    ys, xs = np.nonzero(info['d_sk'])
    if row == 0:
        ax[row, 3].scatter(xs, ys, s=0.45, c='#00e5ff', label='depth discontinuity (B)')
    else:
        ax[row, 3].scatter(xs, ys, s=0.45, c='#00e5ff', label='depth discontinuity (B)')
    ys, xs = np.nonzero(info['l_sk'])
    ax[row, 3].scatter(xs, ys, s=0.45, c='#ffd700', label='label boundary (C/O)')
    ax[row, 3].set_title(f'{name}: combined depth-first edge skeleton ({int(info["skeleton"].sum())}px)', fontsize=10)
    ax[row, 3].legend(fontsize=7, loc='lower right', markerscale=4)
for a in ax.ravel():
    a.axis('off')
plt.tight_layout(); _show(fig, 'idea-stage/figures/e0c_full_pair1_stage2_depth_edges.png')

# finite 3-D segments + overlay
fig, ax = plt.subplots(1, 2, figsize=(18, 6.2))
ax[0].imshow(rgb)
for e in Es_d:
    u0 = proj(e['p0'], C.K_S); u1 = proj(e['p1'], C.K_S)
    ax[0].plot([u0[0], u1[0]], [u0[1], u1[1]], '-', color='black', lw=2.6, alpha=0.3)
    ax[0].plot([u0[0], u1[0]], [u0[1], u1[1]], '-', color=COL[e['type']], lw=1.4, alpha=0.85)
ax[0].set_title(f'source: depth-first finite edges ({len(Es_d)})  red C / blue B', fontsize=11)
ax[0].axis('off')
ax[1].scatter(ut[okt], vt[okt], c=zt[okt], s=0.5, cmap='turbo', alpha=0.7)
for e in Et_d:
    u0 = proj(e['p0'], C.K_T); u1 = proj(e['p1'], C.K_T)
    ax[1].plot([u0[0], u1[0]], [u0[1], u1[1]], '-', color='black', lw=2.6, alpha=0.3)
    ax[1].plot([u0[0], u1[0]], [u0[1], u1[1]], '-', color=COL[e['type']], lw=1.4, alpha=0.85)
ax[1].set_xlim(0, Wd); ax[1].set_ylim(Hd, 0); ax[1].set_aspect('equal')
ax[1].set_title(f'target: depth-first finite edges ({len(Et_d)})  red C / blue B', fontsize=11)
ax[1].axis('off')
plt.tight_layout(); _show(fig, 'idea-stage/figures/e0c_full_pair1_stage2b_segments.png')
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## ③ 边交点角点（depth-first 边）

在深度图网格上把有限边投影求交：非平行、交点落在两条有限段内（允许 junction 小延伸）、3D gap 与深度一致；排除 B-B 遮挡交叉。
只保留支持/深度一致的角点。"""))
cells.append(nbf.v4.new_code_cell(r"""CS_d = DE.edge_corners_depth(Es_d, info_s['Df'], C.K_S)
CT_d = DE.edge_corners_depth(Et_d, info_t['Df'], C.K_T)
print('source depth-first corners:', len(CS_d), dict(Counter(tuple(c['types']) for c in CS_d)))
print('target depth-first corners:', len(CT_d), dict(Counter(tuple(c['types']) for c in CT_d)))

def _cstyle(c):
    ts = set(c['types'])
    if ts == {'C'}: return '#ffd700'
    if 'C' in ts and 'B' in ts: return '#f58231'
    return '#3cb44b'
fig, ax = plt.subplots(1, 2, figsize=(18, 6.2))
ax[0].imshow(rgb)
for c in CS_d:
    u = proj(c['x'], C.K_S)
    ax[0].plot(u[0], u[1], 'o', ms=5 + 1.2*min(c['degree'], 4), mfc=_cstyle(c), mec='black', mew=0.6)
ax[0].set_title(f'source depth-first corners ({len(CS_d)})', fontsize=11); ax[0].axis('off')
ax[1].scatter(ut[okt], vt[okt], c=zt[okt], s=0.5, cmap='turbo', alpha=0.7)
for c in CT_d:
    u = proj(c['x'], C.K_T)
    ax[1].plot(u[0], u[1], 'o', ms=5 + 1.2*min(c['degree'], 4), mfc=_cstyle(c), mec='black', mew=0.6)
ax[1].set_xlim(0, Wd); ax[1].set_ylim(Hd, 0); ax[1].set_aspect('equal')
ax[1].set_title(f'target depth-first corners ({len(CT_d)})', fontsize=11); ax[1].axis('off')
plt.tight_layout(); _show(fig, 'idea-stage/figures/e0c_full_pair1_stage3_depth_corners.png')
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## ④ 跨侧候选与尺度分布（沿用上一轮 pilot 的封存角点/对应；新边重匹配留待下一步）

> 以上 ①–③ 已切换为 depth-first 边；为保持流程接口可视且不做新实验，下面尺度/对应面板仍沿用上一轮 pilot 的角点与封存输出；新的 depth-first 角点数量较少（尚未做 junction/交点筛选），下一步再接通。

**尺度估计（按用户意见）**：两侧是两个不同深度图，可以从相同结构/实例在两侧的尺寸比得到一组尺度样本：
- 用角点入射类型/夹角/二面角一阶签名给每个源角点取 top-10 目标候选（无 GT）；
- 对两两候选对做二阶兼容筛选（相对距离、无向入射方向）；
- 每个兼容对给一个比例 `r = ‖x_si − x_sk‖ / ‖x_tj − x_tl‖`；
- 加权直方图的**众数**即尺度估计 `ŝ = D_s / D_t` 的缩放比例；若明显偏离 1，就把源几何缩放到目标尺度（Sim(3) 或先缩放再 SE(3)）。
- 若峰宽/散布大，说明候选不可靠，需要先做关键角点硬筛。"""))
cells.append(nbf.v4.new_code_cell(r"""# legacy pilot corners for the scale/matching interface demo
Es_old = M.extract_edges(S, Ls, Ds, C.K_S, rgb=rgb, is_source=True)
Et_old = M.extract_edges(T, Lt, Dt, C.K_T, rgb=None, is_source=False)
CS = M.extract_corners(S, Es_old, is_source=True)
CT = M.extract_corners(T, Et_old, is_source=False)
pairs = M.cand_pairs(CS, CT, topk=10, max_cost=0.85)
print('unary candidate correspondences:', len(pairs))

ratios, wts = [], []
for a in range(len(pairs)):
    sa, ta, ca = pairs[a]
    for b in range(a + 1, len(pairs)):
        sb, tb, cb = pairs[b]
        if sa == sb or ta == tb:
            continue
        ok, sc = M.compat_new(CS[sa], CT[ta], CS[sb], CT[tb])
        if not ok:
            continue
        ds = np.linalg.norm(CS[sa]['x'] - CS[sb]['x'])
        dt = np.linalg.norm(CT[ta]['x'] - CT[tb]['x'])
        if ds < 0.2 or dt < 0.2:
            continue
        ratios.append(ds / dt)
        wts.append(sc * np.exp(-0.5 * (ca + cb)))
ratios = np.asarray(ratios); wts = np.asarray(wts)
bins = np.linspace(0.5, 1.5, 51)
hw, _ = np.histogram(ratios, bins=bins, weights=wts)
hu, _ = np.histogram(ratios, bins=bins)
centers = 0.5 * (bins[:-1] + bins[1:])
s_mode = centers[np.argmax(hw)]
s_med = float(np.median(ratios))
print('compatible pair ratios: %d | weighted mode ŝ=%.3f | median=%.3f' % (len(ratios), s_mode, s_med))

fig, ax = plt.subplots(1, 2, figsize=(17, 4.8), gridspec_kw={'width_ratios': [1.35, 1]})
ax[0].bar(centers, hw / max(hw.max(), 1e-9), width=bins[1]-bins[0], alpha=0.72,
          color='#4363d8', edgecolor='none', label='weighted histogram (normalized)')
ax[0].plot(centers, hu / max(hu.max(), 1e-9) * 0.65, color='#888888', lw=1.4, label='unweighted (scaled)')
ax[0].axvline(s_mode, color='#e6194b', ls='--', lw=2.2, label='weighted mode ŝ=%.2f' % s_mode)
ax[0].axvline(s_med, color='#3cb44b', ls=':', lw=2.0, label='median=%.2f' % s_med)
ax[0].set_xlabel('distance ratio  ||x_si − x_sk|| / ||x_tj − x_tl||')
ax[0].set_ylabel('normalized weight')
ax[0].set_title('Scale distribution from candidate structural correspondences', fontsize=11)
ax[0].legend(fontsize=8, loc='upper left'); ax[0].grid(alpha=0.25)
# right: candidate cost histogram
costs = np.array([p[2] for p in pairs])
ax[1].hist(costs, bins=25, color='#f58231', alpha=0.8, edgecolor='white')
ax[1].set_xlabel('unary incidence-signature cost'); ax[1].set_ylabel('candidate count')
ax[1].set_title('Unary candidate gating (%d pairs)' % len(pairs), fontsize=11)
ax[1].grid(alpha=0.25)
plt.tight_layout(); _show(fig, 'idea-stage/figures/e0c_full_pair1_stage4_scale.png')
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## ⑤ 二阶匹配与对应可视化

左 = 源图像平面；右 = 目标点云原生相机平面（恒等投影，z 着色）。灰色细线 = top 候选，彩色线 = 当前 pilot 封存的 new-2nd raw 对应。
颜色只在面板中标注 GT 真/假（`[eval only]`）：绿=GT 真对应，红=GT 假对应。"""))
cells.append(nbf.v4.new_code_cell(r"""sealed = json.load(open('output/freereg_edgecorner/e0c_sealed_runs_v2.json'))
rec = [r for r in sealed if r['pair'] == 1 and r['arm'] == 'new-2nd' and r['seed'] == 0][0]
corr = rec.get('raw_corr', [])
print('route:', rec['route'], ' n_inlier:', rec.get('n_inlier'), ' raw correspondences:', len(corr))

Rg, tg = GT[:3, :3], GT[:3, 3]
fig, ax = plt.subplots(1, 2, figsize=(18, 6.4))
ax[0].imshow(rgb); ax[0].set_title('source image plane (RGB)', fontsize=11)
ax[1].scatter(ut[okt], vt[okt], c=zt[okt], s=0.5, cmap='turbo', alpha=0.75)
ax[1].set_xlim(0, Wd); ax[1].set_ylim(Hd, 0); ax[1].set_aspect('equal')
ax[1].set_title('target cloud native camera plane (u,v), z colour', fontsize=11)
ax[0].axis('off'); ax[1].axis('off')
# faint top candidates
for (si, ti, cost) in pairs[:50]:
    us = proj(CS[si]['x'], C.K_S); uq = proj(CT[ti]['x'], C.K_T)
    fig.add_artist(ConnectionPatch(xyA=us, coordsA=ax[0].transData, xyB=uq,
                                   coordsB=ax[1].transData, color='#bbbbbb', lw=0.4, alpha=0.35))
# raw correspondences coloured by GT truth (eval only)
for k, c in enumerate(corr):
    xs = np.asarray(c[2]); xt = np.asarray(c[3])
    us = proj(xs, C.K_S); uq = proj(xt, C.K_T)
    truth = np.linalg.norm(Rg @ xs + tg - xt) <= 0.15
    col = '#00aa55' if truth else '#e6194b'
    ax[0].plot(us[0], us[1], 'o', mfc='none', mec=col, ms=8, mew=1.6)
    ax[1].plot(uq[0], uq[1], 'o', mfc='none', mec=col, ms=8, mew=1.6)
    fig.add_artist(ConnectionPatch(xyA=us, coordsA=ax[0].transData, xyB=uq,
                                   coordsB=ax[1].transData, color=col, lw=1.5, alpha=0.9))
from matplotlib.lines import Line2D
ax[0].legend(handles=[Line2D([0],[0], color='#bbbbbb', lw=0.8, label='top candidates (faint)'),
                      Line2D([0],[0], marker='o', color='none', mfc='none', mec='#00aa55', ms=8, mew=1.6, label='raw corr: GT-true'),
                      Line2D([0],[0], marker='o', color='none', mfc='none', mec='#e6194b', ms=8, mew=1.6, label='raw corr: GT-false')],
             loc='lower left', fontsize=8, framealpha=0.85)
plt.tight_layout(); _show(fig, 'idea-stage/figures/e0c_full_pair1_stage5_corr.png')
ev = json.load(open('output/freereg_edgecorner/e0c_eval_v2.json'))
s0 = [x for x in ev['new-2nd']['seeds'] if x['seed'] == 0][0]
pp = s0['per_pair']['1']
print('GT eval [eval only] seed0 pair1: final', pp['final'], ' raw', pp['raw'],
      ' n_out', pp['n_out'], ' n_true', pp['n_true'])
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## ⑥ 位姿可视化（[eval only] GT 对照）

把源点云分别用本 pilot 的 raw 位姿（绿）和 GT 位姿（红）投到目标深度相机平面，叠在目标点云原生态（灰）上；
越重合越好。GT 只用于此对照面板，不参与方法。"""))
cells.append(nbf.v4.new_code_cell(r"""Traw = np.asarray(rec['raw_T'], float)
ok_s = (Ds > 0) & np.isfinite(Xs).all(-1)
Xs_f = Xs[ok_s][::35]

def _project_pts(P, R, t, K):
    Y = P @ R.T + t
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok = (z > 0.1) & (u >= 0) & (u < Wd) & (v >= 0) & (v < Hd)
    return u, v, ok

u_raw, v_raw, ok_raw = _project_pts(Xs_f, Traw[:3, :3], Traw[:3, 3], C.K_T)
u_gt, v_gt, ok_gt = _project_pts(Xs_f, GT[:3, :3], GT[:3, 3], C.K_T)
rre, rte = C.pose_err(GT, Traw)
fig, ax = plt.subplots(1, 2, figsize=(17, 5.8))
for a, ttl in [(ax[0], 'overlay: raw pose (green) vs GT (red) [eval only]'),
               (ax[1], 'raw pose only (green)')]:
    a.scatter(ut[okt], vt[okt], c='#cfcfcf', s=0.4, alpha=0.65)
    if a is ax[0]:
        a.scatter(u_gt[ok_gt], v_gt[ok_gt], c='#ff3355', s=0.9, alpha=0.45, label='GT pose')
    a.scatter(u_raw[ok_raw], v_raw[ok_raw], c='#00aa55', s=0.9, alpha=0.65, label='raw pose')
    a.set_xlim(0, Wd); a.set_ylim(Hd, 0); a.set_aspect('equal'); a.axis('off')
    a.set_title(ttl, fontsize=11)
ax[0].legend(loc='lower right', fontsize=8)
plt.tight_layout(); _show(fig, 'idea-stage/figures/e0c_full_pair1_stage6_pose.png')
print('raw pose vs GT [eval only]: RRE %.2f deg, RTE %.3f m' % (rre, rte))
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## ⑦ 小结：从图里看到什么

1. **输入/平面/边/角点**：目标 dense depth 的孔洞/条纹造成大量碎片边界，B-C 交点（橙色）在 target 侧明显多于 source；source 则混有 C-I / I-I 角点。类型失衡 + 缺少“关键性”硬筛是当前匹配失败的主因之一。
2. **尺度分布**：pair1 上候选结构对应距离比有清晰单峰（加权众数 ŝ≈1.03，中位≈1.01），说明两侧深度尺度的确可以从结构尺寸比估计；但峰宽受噪声碎片影响，需要在关键角点筛选后再估计并记录不确定度。
3. **匹配与位姿**：当前 v3.1 naive pilot 的 8 个 raw 对应在 GT 下全为假（红），raw 位姿远离 GT；下一步必须按 v3.2：先换非相邻/大基线评测 split → 关键角点硬筛（支撑/不确定度/稳定性/实体邻接；先 C-C/C-B）→ 边网络邻接二阶匹配 → 合成 E1 验证。
"""))

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, NB_PATH)
print('notebook written', NB_PATH)
