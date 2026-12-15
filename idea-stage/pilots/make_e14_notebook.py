"""Build and write the E14 processing notebook (image/cloud pipeline, step by step)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
c = []

c.append(md("""# E14 · 元素节点式结构对应：逐步可视化

每一格对应流程的一步，方便看每一步的具体效果：
1. 输入（RGB / 点云）
2. 图像侧元素（多通道 LSD → 合并 → 四边形）
3. 点云侧元素（RANSAC 平面 → 矩形）
4. 节点（质心/法向/可见性条件）
5. 结构匹配（候选排列 + 留一残差 LOO）
6. 深度抬升（加密渲染 vs DA3）
7. 位姿（GT vs 估计）
8. 精化的可见性门控
9. 7 对 × 4 视图的分布与 FPS
"""))

c.append(code("""import os, sys, json
ROOT = '/home/data/return/paper_exam/FreeReg'
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, 'idea-stage/pilots')
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.e14_match as M
import experiments.freereg_elemgraph.e14_mit76 as D
from cn_crossmodal_pilot import render_depth
img, cloud, K, T = N.load_pair(0)
H, W = img.shape[:2]
print('image', img.shape, 'cloud', cloud.shape, 'K', K.tolist())

from IPython.display import Image as IMG, display
os.makedirs('idea-stage/figures', exist_ok=True)
_fig = [0]
def _show(name):
    _fig[0] += 1
    p = f'idea-stage/figures/e14_step{_fig[0]:02d}_{name}.png'
    plt.savefig(p, dpi=130, bbox_inches='tight'); plt.close()
    display(IMG(p))
"""))

c.append(md("""## 1. 输入
左：RGB。右：点云按 GT 位姿投影后的灰度 + 深度（红=近）。
"""))
c.append(code("""zr = render_depth(cloud, K, T, H, W, splat=1)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ax[0].imshow(img); ax[0].set_title('RGB (image)'); ax[0].axis('off')
ax[1].imshow(np.nan_to_num(zr, nan=0), cmap='magma', vmax=np.nanpercentile(zr, 95))
ax[1].set_title('rendered cloud depth (splat=1)'); ax[1].axis('off')
ax[2].imshow(img)
ax[2].imshow(np.where(np.isfinite(zr), 1, np.nan), cmap='Blues', alpha=0.35)
ax[2].set_title('cloud coverage (blue)'); ax[2].axis('off')
plt.tight_layout(); _show('inputs')
print('coverage %.2f' % float(np.mean(np.isfinite(zr))))
"""))

c.append(md("""## 2. 图像侧元素（多通道 LSD）

黑垃圾袋的桶口只在 value/sat 通道有强边，灰度会漏掉它——所以四个通道各跑 LSD 再合并。
红色 = 本实验用的 5 个元素四边形（人工身份，已声明）。
"""))
c.append(code("""import experiments.freereg_sparse_match.e13_elements as E13
segs = E13.lsd_multichannel(img)
merged = E13.merge_segments(segs)
P2 = N.ann_image()
fig, ax = plt.subplots(figsize=(11, 7.6)); ax.imshow(img)
for s in merged:
    ax.plot([s[0], s[2]], [s[1], s[3]], '-', color='#94a3b8', lw=0.7, alpha=.75)
cols = {'LB': '#ef4444', 'RB': '#f59e0b', 'LW': '#22c55e', 'RW': '#3b82f6', 'WC': '#a855f7'}
for code, e in N.ELEMENTS.items():
    ids = e['img']
    P = P2[ids]
    if len(P) == 3:
        P = np.vstack([P, P[1] + P[2] - P[0]])
    ax.plot(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]], '-', color=cols[code], lw=2.4)
    ax.text(P[:, 0].mean(), P[:, 1].mean(), code, color='white', fontsize=11,
            fontweight='bold', ha='center',
            bbox=dict(fc=cols[code], ec='none', alpha=.85, pad=1.5))
ax.set_title(f'image elements: {len(merged)} merged LSD segments, 5 element quads')
ax.axis('off'); plt.tight_layout(); _show('pose')
print('merged segments', len(merged))
"""))

c.append(md("""## 3. 点云侧元素（RANSAC 平面 → 矩形）

点云侧**不需要位姿**：在原始点云上拟合平面，再在平面内取矩形范围。这是真实流程能做的部分。
颜色 = 5 个最大的结构面；白框 = 人工标注的 5 个元素（用于对照）。
"""))
c.append(code("""import experiments.freereg_sparse_match.diag_planes_depth as dpd
pls = dpd.ransac_planes(cloud, 0.02, 600, 600, 10)
ann3 = N.ann_cloud()
sel = {c: ann3[N.ELEMENTS[c]['cld']] for c in N.ELEMENTS}
fig = plt.figure(figsize=(13, 8)); ax = fig.add_subplot(111, projection='3d')
sub = cloud[::max(1, len(cloud)//6000)]
ax.scatter(sub[:, 0], sub[:, 2], -sub[:, 1], s=1, c='#cbd5e1', alpha=.35)
pal = ['#ef4444', '#f59e0b', '#22c55e', '#3b82f6', '#a855f7']
for k, (n, d, cnt) in enumerate(pls[:5]):
    m = np.abs(cloud @ n + d) < 0.02
    P = cloud[m]
    ax.scatter(P[::max(1, len(P)//1200), 0], P[::max(1, len(P)//1200), 2],
               -P[::max(1, len(P)//1200), 1], s=2, c=pal[k], label=f'plane{k} ({cnt} pts)')
for code, P in sel.items():
    P4 = np.vstack([P, P[0]])
    ax.plot(P4[:, 0], P4[:, 2], -P4[:, 1], '-', color='white', lw=2)
    ax.text(P[:, 0].mean(), P[:, 2].mean(), -P[:, 1].mean(), code, color='black', fontsize=9)
ax.set_xlabel('x'); ax.set_ylabel('z'); ax.set_zlabel('-y'); ax.legend(fontsize=8)
ax.set_title('cloud: RANSAC planes (colored) vs annotated elements (white)')
plt.tight_layout(); _show('image_elements')
for k, (n, d, cnt) in enumerate(pls[:5]):
    print(f'plane{k}: normal {np.round(n,3)}  offset {d:.3f}  inliers {cnt}')
"""))

c.append(md("""## 4. 节点：质心 / 法向 / 可见性条件

节点的质心就是"圆顶整体视为一个点"的那个点。`cond` = |n·ray| 的最小值：
掠射面（桶顶）cond 小，它的四个角**不可靠**；正视面（白板）cond 大，角可用。
"""))
c.append(code("""res = {}
for mode in ('render', 'da3'):
    ni, cld, K2, T2, img2 = D.build(mode, 0)
    rows = []
    for c in ('LB', 'RB', 'LW', 'RW', 'WC'):
        n = ni[c]
        rows.append((c, n['type'], n.get('cond', float('nan')), n.get('corners_reliable'),
                     tuple(np.round(n['c'], 3))))
    res[mode] = (ni, cld)
    print('---', mode)
    for r in rows:
        print(f'  {r[0]} type={r[1]:6s} cond={r[2]:.3f} corners_reliable={r[3]} centroid={r[4]}')
"""))

c.append(md("""## 5. 结构匹配：候选排列 + 留一残差

不给身份，枚举全部类型相容排列（24 种），每个排列用**节点质心的留一残差**打分并选最小的。
右图：前 10 名的 LOO；正确身份（对角映射）应排第一。
"""))
c.append(code("""C = ['LB','RB','LW','RW','WC']
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
for k, mode in enumerate(('render', 'da3')):
    ni, cld = res[mode]
    cands = M.candidates(ni, cld, C)
    sc = sorted([(M.loo_residual(ni, cld, p, C), p) for _, p in cands])
    axs[k].bar(range(10), [s[0] for s in sc[:10]], color=['#0f766e' if all(s[1][c]==c for c in C) else '#94a3b8' for s in sc[:10]])
    axs[k].set_title(f'{mode}: LOO of the 10 best assignments' + (' (green = true identity)' if k==0 else ''))
    axs[k].set_xlabel('rank'); axs[k].set_ylabel('LOO centroid residual (m)')
    best = sc[0]
    print(mode, 'best', best[1], 'LOO %.3f' % best[0], 'identity_ok', all(best[1][c]==c for c in C))
plt.tight_layout(); _show('cloud_elements')
"""))

c.append(md("""## 6. 深度抬升：加密渲染 vs DA3

第一步的修复：渲染深度先 z-buffer 再 inpaint 补洞（左），元素用 5×5 内采样 + RANSAC 平面 + 质心。
对比 DA3（右）：DA3 平滑但尺度未知，渲染深度稀疏但米制。
"""))
c.append(code("""from experiments.freereg_sparse_match.diag_depth_desc import fill_depth
da3 = fill_depth(np.where(np.isfinite(np.load('idea-stage/pilots/da3_depth/0.npy')),
                          np.load('idea-stage/pilots/da3_depth/0.npy'), np.nan))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
for k, (name, dep) in enumerate((('dense render', D.dense_depth(cloud, K, T, H, W)), ('DA3', da3))):
    ax[k].imshow(np.nan_to_num(dep, nan=0), cmap='magma', vmax=np.nanpercentile(dep, 95))
    P2 = N.ann_image()
    for code, e in N.ELEMENTS.items():
        if e['type'] != 'quad': continue
        P = P2[e['img']]
        if len(P) == 3: P = np.vstack([P, P[1] + P[2] - P[0]])
        ax[k].plot(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]], '-', color='#22d3ee', lw=1.6)
    ax[k].set_title(f'{name} depth + element quads'); ax[k].axis('off')
plt.tight_layout(); _show('nodes')
"""))

c.append(md("""## 7. 位姿：GT vs 估计

左：GT 位姿把点云投到图像（灰点）；右：估计位姿。元素四边形 = 观测。
"""))
c.append(code("""C = ['LB','RB','LW','RW','WC']
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for k, mode in enumerate(('render', 'da3')):
    ni, cld = res[mode]
    cands = M.candidates(ni, cld, C)
    assign, s, R, t, loo, gcost = M.select_by_loo(ni, cld, cands, C)
    re, rte, rce = M.pose_err(R, t, T, s)
    ax[k].imshow(img)
    Y = cloud[::max(1, len(cloud)//4000)] @ (s * R).T + t
    z = Y[:, 2]; ok = z > 0.1
    u = K[0, 0] * Y[ok, 0] / z[ok] + K[0, 2]; v = K[1, 1] * Y[ok, 1] / z[ok] + K[1, 2]
    ax[k].scatter(u, v, s=0.6, c='#94a3b8', alpha=.5)
    P2 = N.ann_image()
    for code, e in N.ELEMENTS.items():
        ids = e['img']; P = P2[ids]
        if len(P) == 3: P = np.vstack([P, P[1] + P[2] - P[0]])
        ax[k].plot(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]], '-', color=cols[code], lw=2)
    ax[k].set_title(f'{mode}: estimated pose  RRE {re:.2f}° RTE {rte:.3f} m (s={s:.3f})')
    ax[k].axis('off')
    print(mode, 'assign', assign, 'RRE %.2f RTE %.3f RCE %.3f' % (re, rte, rce))
plt.tight_layout(); _show('matching')
"""))

c.append(md("""## 8. 精化的可见性门控

只对 `cond >= 0.25` 且粗位姿下投影像素误差 ≤18 px 的元素开角点精化；掠射面只用质心。
下表：每个元素的 cond、门控像素误差、是否进入精化；最后是接受/拒绝。
"""))
c.append(code("""C = ['LB','RB','LW','RW','WC']
ni, cld = res['render']
cands = M.candidates(ni, cld, C)
assign, s, R, t, loo, gcost = M.select_by_loo(ni, cld, cands, C)
tbl = []
for c in ('LB','RB','LW','RW'):
    nc, n2 = cld[assign[c]], ni[c]
    if n2.get('corners') is None or not n2.get('corners_reliable', True):
        tbl.append((c, round(n2.get('cond', 0), 3), None, 'centroid only (corners unreliable)')); continue
    uv_p = M.project(nc['corners'], K, R, t, s)
    m = len(n2['uv']); best = None
    for st in range(len(uv_p)):
        for dr2 in (1, -1):
            sel = np.array([uv_p[(st + dr2 * k) % len(uv_p)] for k in range(m)])
            e = float(np.mean(np.linalg.norm(sel - n2['uv'], axis=1)))
            best = e if best is None or e < best else best
    tbl.append((c, round(n2.get('cond', 0), 3), round(best, 1),
                'refine' if (n2.get('cond', 0) >= 0.25 and best <= 18) else 'gate rejects'))
for r in tbl: print(r)
fig, ax = plt.subplots(figsize=(11, 7.6)); ax.imshow(img)
for c in ('LB','RB','LW','RW'):
    nc, n2 = cld[assign[c]], ni[c]
    uv_p = M.project(nc['corners'], K, R, t, s)
    okc = (n2.get('cond', 0) >= 0.25)
    col = '#22c55e' if okc else '#ef4444'
    ax.scatter(uv_p[:, 0], uv_p[:, 1], s=60, marker='x', c=col)
    if n2.get('uv') is not None:
        ax.scatter(n2['uv'][:, 0], n2['uv'][:, 1], s=26, c=col, alpha=.5)
    for st in range(len(uv_p)):
        e2 = np.linalg.norm(uv_p[st] - n2['uv'][0]) if n2.get('uv') is not None else 9
        if e2 < 60:
            ax.plot([uv_p[st, 0], n2['uv'][0, 0]], [uv_p[st, 1], n2['uv'][0, 1]], '-', c=col, lw=.6, alpha=.5)
    ax.text(uv_p[:, 0].mean(), uv_p[:, 1].mean() + 14, f'{c} cond={n2.get("cond",0):.2f}', color=col, fontsize=9)
ax.set_title('visibility gate: projected cloud corners (x) vs observed corners (dots); green=refine, red=grazing/centroid-only')
ax.axis('off'); plt.tight_layout(); _show('refine_gate')
s_r, R_r, t_r, ncorner, used = D.refine(ni, cld, assign, s, R, t, C, K=K)
r_c = M.pose_residual(ni, cld, assign, s, R, t, C); r_f = M.pose_residual(ni, cld, assign, s_r, R_r, t_r, C)
print('refined elements', used, 'corners', ncorner,
      '| centroid residual coarse %.4f refined %.4f ->' % (r_c, r_f),
      'ACCEPT' if r_f <= r_c else 'REJECT')
"""))

c.append(md("""## 8b. 精化消融：只看质心 / 只正视面 / 全部元素

正视面门控 `cond >= 0.5` 只放进 RW（且只有 3 个角）——不足以做相似拟合，所以是 no-op；
把掠射面（LB/RB）的角也放进来（`cond >= 0.25` 或全部），位姿反而变差，接受规则把它拒掉。
**结论：角点精化在这对上不可辨识（正视面元素太少），需要更多正视面元素或独立可靠的角点深度。**
"""))
c.append(code("""d14 = json.load(open('experiments/freereg_elemgraph/e14_mit76.json'))
for mode in ('render', 'da3'):
    print('---', mode, 'coarse RRE %.2f RTE %.3f' % (d14[mode]['coarse']['rre'], d14[mode]['coarse']['rte']))
    for k, v in d14[mode]['refine_ablation'].items():
        print(f"  {k:22s} RRE {v['rre']:5.2f}  RTE {v['rte']:.3f}  corners {v['n_corners']:3d}  "
              f"used {v['used']}  accept={v['accept']}")
"""))

c.append(md("""## 9. 7 对 × 4 视图 + FPS

渲染深度模式 28 次（7×4），DA3 独立模式 7 次。注意渲染深度是用候选位姿渲染的，
所以它测的是"估计器是否复现候选"（`cand_*` 列），不是从坏候选收敛；
DA3 模式才是候选无关的独立估计。
"""))
c.append(code("""mp = json.load(open('experiments/freereg_elemgraph/e14_multipair.json'))
fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
for k, mode in enumerate(('render', 'da3')):
    rows = mp[mode]['rows']
    if not rows: continue
    rre = [r['rre'] for r in rows]; rte = [r['rte'] for r in rows]
    axs[k].scatter(rre, rte, c=['#0f766e' if r['pass_'] else '#ef4444' for r in rows], s=42)
    axs[k].axvline(5, ls='--', c='gray'); axs[k].axhline(0.1, ls='--', c='gray')
    axs[k].set_xlabel('RRE (deg)'); axs[k].set_ylabel('RTE (m)')
    axs[k].set_title(f'{mode}: {len(rows)} runs, {mp[mode]["summary"]}')
for r in mp['render']['rows']:
    if r['view'] != 'gt':
        pass
print(json.dumps({m: mp[m]['summary'] for m in ('render', 'da3')}, indent=1))
plt.tight_layout(); _show('lift')
"""))
c.append(code("""rows = mp['render']['rows']
print('pair  view   cand RRE->est RRE   cand RTE->est RTE   pass')
for r in rows:
    print(f"{r['pair']}     {r['view']:7s} {r['cand_rre']:6.2f} -> {r['rre']:6.2f}      "
          f"{r['cand_rte']:6.3f} -> {r['rte']:6.3f}     {r['pass_']}")
"""))

nb['cells'] = c
OUT = '/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e14_elements_notebooks/mit76_e14.ipynb'
nbf.write(nb, OUT)
print('written')
