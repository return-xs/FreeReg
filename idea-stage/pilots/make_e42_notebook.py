"""Build the E37-E42 notebook: shared floor + right-bin position check."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
c = []

c.append(md("""# E37–E42 · 右桶关键点 3D：共享地面 + 位置校验

用户机制：**关键结构性边缘之间、跨模态关键结构之间要相互帮助、相互验证**——
图像里能看出右边有一个相似的桶，先判断它是哪一个桶，再用左桶的位置校验，反之亦然。

这份 notebook 按实际处理顺序走一遍：

| 步骤 | 内容 | 用到 | 不用 |
|---|---|---|---|
| 1 | 图像侧 4 个结构元素（4 条拟合边 + 角点） | 图像 | 真值外参 |
| 2 | 共享地面 + 左桶高度（点云内量） | 点云 | 真值外参 |
| 3 | 右桶底足迹质心（点云侧，无标注） | 点云 | 标注 |
| 4 | 位姿 = 左桶 7 角 + 右桶底质心 | 两侧 | 右桶关键点标注 |
| 5 | 右桶底/顶 = 图像射线 ∩ (地面 / 地面+h) | 几何 | 单目深度 |
| 6 | 误差（只在这里用真值外参打分） | 真值 | — |

E37 的"同型号尺寸比"先被否掉：表观尺寸 ∝ 1/深度只在**两物体相对相机朝向相同**时成立，
两桶位置不同、前缩不同（归一化边长 0.22 vs 0.32），实测位置误差 30.5 cm。
"""))

c.append(code("""import os, sys, json, itertools
ROOT = '/home/data/return/paper_exam/FreeReg'
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, 'idea-stage/pilots')
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'AR PL UMing CN', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
from IPython.display import Image as IMG, display
import plotly.graph_objects as go

import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.e31_lines as L
from experiments.freereg_elemgraph.e38_floor import fit_plane
from experiments.freereg_elemgraph.e42_centroid import quad_complete, score_like_for_like
from experiments.freereg_elemgraph.e39_leftanchor import pose_err, rays

os.makedirs('idea-stage/figures', exist_ok=True)
img, cloud, K, T = N.load_pair(0)
H, W = img.shape[:2]
P2, A = N.ann_image(), N.ann_cloud()
R, t = T[:3, :3], T[:3, 3]
print('image', img.shape, ' cloud', cloud.shape, ' K fx,fy,cx,cy =', round(K[0,0],1), round(K[1,1],1), round(K[0,2],1), round(K[1,2],1))
print('T 只用于最后打分；下面的估计不使用它。')
"""))

c.append(md("""## 1. 图像侧：结构元素 = 4 条拟合边 + 角点

每条边在近邻 Canny 支撑上做 TLS，相邻边求交得到角点（E13 的做法，1.2–1.5 px）。
部分可见的元素保持开链，不做平行四边形补全——补全都是假设。
"""))

c.append(code("""QL = L.fit_lines(P2, N.ELEMENTS['LB']['img'], img)[1][:4]
QW = L.fit_lines(P2, N.ELEMENTS['LW']['img'], img)[1][:len(N.ELEMENTS['LW']['img'])]
Qb = L.fit_lines(P2, N.ELEMENTS['RW']['img'], img)[1][:len(N.ELEMENTS['RW']['img'])]
Qt = L.fit_lines(P2, N.ELEMENTS['RB']['img'], img)[1][:len(N.ELEMENTS['RB']['img'])]

fig, ax = plt.subplots(figsize=(9.5, 5.6))
ax.imshow(img)
for code_, Q, col in (('LB', QL, '#22c55e'), ('LW', QW, '#0ea5e9'), ('RB', Qt, '#f59e0b'), ('RW', Qb, '#ef4444')):
    C = np.vstack([Q, Q[0]])
    ax.plot(C[:, 0], C[:, 1], '-o', lw=2, ms=5, color=col, label=code_)
ax.set_title('图像侧：4 个结构元素的拟合边与角点（开链 = 未补全）')
ax.axis('off'); ax.legend(fontsize=9)
plt.tight_layout(); plt.savefig('idea-stage/figures/e42_step1_quads.png', dpi=130, bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e42_step1_quads.png'))
print('角点数量：LB 4, LW', len(QW), ', RB 4, RW', len(Qb))
"""))

c.append(md("""## 2. 共享地面 + 左桶高度（点云内量，不需要真值外参）

地面 RANSAC 只在**左桶底邻域**取候选：哪个平面是"支撑面"由左桶决定，而不是靠全局最大平面。
左桶高度 h = 顶面到地面的有符号距离，纯点云量。
"""))

c.append(code("""Lw = A[N.ELEMENTS['LW']['cld']]
near = cloud[np.linalg.norm(cloud - Lw.mean(0), axis=1) < 0.9]
n, p0, nin = fit_plane(near)
n, p0, nin2 = fit_plane(cloud[np.abs(cloud @ n - p0) < 0.10])
hL = float(np.mean(A[N.ELEMENTS['LB']['cld']] @ n) - p0)
print('地面：邻域内点', nin, ' 全局内点', nin2, ' 左桶底 RMS %.3f m' % float(np.sqrt(np.mean((Lw @ n - p0) ** 2))))
print('左桶高度 h = %.3f m' % abs(hL))

pts = cloud[np.abs(cloud @ n - p0) < 0.02]
pts = pts[np.linalg.norm(pts - Lw.mean(0), axis=1) < 1.6][::3]
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode='markers',
                           marker=dict(size=1.5, color='#94a3b8'), name='地面内点'))
for code_, ids, col in (('LB', N.ELEMENTS['LB']['cld'], '#22c55e'), ('LW', N.ELEMENTS['LW']['cld'], '#0ea5e9'),
                        ('RB', N.ELEMENTS['RB']['cld'], '#f59e0b'), ('RW', N.ELEMENTS['RW']['cld'], '#ef4444')):
    P = A[ids]
    fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode='markers+text', text=[code_]*len(P),
                               marker=dict(size=5, color=col), name=code_))
fig.update_layout(title='点云系：地面内点（浅灰）与两桶元素；地面由左桶底邻域选出', height=520,
                  scene=dict(xaxis_title='x', yaxis_title='y', zaxis_title='z'))
fig.show(renderer='plotly_mimetype')
"""))

c.append(md("""## 3. 右桶底足迹质心（点云侧，不用标注）

取右桶区域、离地 **3–12 cm 的桶身下缘**点——注意不能取"离地 6 cm 内"，那几乎全是地面（质心偏 23 cm）。
图像侧是 3 个可见底角 + 平行补全第 4 角后的四边形质心。二者构成 1 条 2D–3D 对应。

**半径很重要**（E48）：环内会混入踢脚板，半径越大质心越被拉向墙。用左桶底半对角（0.235 m）加余量，
r ∈ [0.32, 0.40] 是一片平台，下面取 0.35。
"""))

c.append(code("""Rc = np.vstack([A[N.ELEMENTS['RB']['cld']], A[N.ELEMENTS['RW']['cld']]]).mean(0)
reg = cloud[np.linalg.norm(cloud - Rc, axis=1) < 0.35]   # = 左桶底半对角 0.235 + 余量（E48/E49 的平台）
hh = (reg @ n - p0) * np.sign(hL)
foot = reg[(hh > 0.03) & (hh < 0.12)]
cb_cld = foot.mean(0)
cb_img = quad_complete(Qb).mean(0)
print('底足迹点 %d 个；与标注底质心的距离 %.3f m' % (len(foot), np.linalg.norm(cb_cld - A[N.ELEMENTS['RW']['cld']].mean(0))))
print('图像底质心', np.round(cb_img, 1))

fig, ax = plt.subplots(figsize=(6.2, 5.2))
ax.imshow(img); ax.plot(*cb_img, 'X', ms=14, color='#ef4444', mec='white', mew=1.5)
C = np.vstack([Qb, Qb[0]])
ax.plot(C[:, 0], C[:, 1], '-o', lw=2, color='#ef4444')
ax.set_xlim(cb_img[0]-130, cb_img[0]+130); ax.set_ylim(cb_img[1]+90, cb_img[1]-110)
ax.set_title('右桶底：3 可见角 + 平行补全第 4 角，X = 质心')
ax.axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/e42_step3_base.png', dpi=130, bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e42_step3_base.png'))
"""))

c.append(md("""## 4. 位姿 = 左桶 7 角 + 右桶底质心（右桶关键点标注不参与）

左桶顶 4 角 + 左桶底 3 角（枚举环序与哪 3 个底角可见），再加右桶底质心，权重 0.3。
SQPNP + ITERATIVE，按加权重投影选最优。
"""))

c.append(code("""best = None
for sl in range(4):
    for dl in (1, -1):
        OL = np.array([A[N.ELEMENTS['LB']['cld']][(sl + dl * k) % 4] for k in range(4)])
        for sub in itertools.combinations(range(4), 3):
            for st in range(3):
                for dr in (1, -1):
                    O = np.vstack([OL, A[N.ELEMENTS['LW']['cld']][[sub[(st + dr * j) % 3] for j in range(3)]]])
                    obj = np.vstack([O, cb_cld]); imp = np.vstack([np.vstack([QL, QW]), cb_img])
                    try:
                        ok, rv, tv = cv2.solvePnP(obj, imp, K, None, flags=cv2.SOLVEPNP_SQPNP)
                    except cv2.error:
                        continue
                    if not ok: continue
                    ok, rv, tv = cv2.solvePnP(obj, imp, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
                                              useExtrinsicGuess=True, rvec=rv, tvec=tv)
                    if not ok: continue
                    pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                    res = np.linalg.norm(pr[:, 0] - imp, axis=1)
                    e = float(np.average(res, weights=np.r_[np.ones(7), 0.3]))
                    if best is None or e < best[0]:
                        R_, _ = cv2.Rodrigues(rv)
                        Th = np.eye(4); Th[:3, :3] = R_; Th[:3, 3] = tv.ravel()
                        best = (e, Th, res, obj, imp)
e, Th, res, obj, imp = best
Rh, th = Th[:3, :3], Th[:3, 3]
rre, rte = pose_err(T, Th)
print('加权重投影 %.2f px | RRE %.2f° | RTE %.3f m' % (e, rre, rte))
print('左 7 角重投影', np.round(res[:7], 2), ' 右底质心重投影 %.2f px' % res[7])
"""))

c.append(md("""## 5. 右桶底/顶 = 图像射线 ∩ (地面 / 地面 + h)

地面用估计位姿搬到相机系；右桶底角 = 底部射线 ∩ 地面；顶角 = 顶部射线 ∩ (地面 + h)。
**这是纯几何的深度来源**，不依赖单目深度；同一外参下"把点云渲进图像再抬升"在右桶处是 59 cm
（渲染深度被轮廓偏置污染）。
"""))

c.append(code("""nc = Rh @ n; pc = p0 + float(nc @ th)
Xb = rays(Qb, K) * (pc / (rays(Qb, K) @ nc))[:, None]
Xt = rays(Qt, K) * ((pc + hL) / (rays(Qt, K) @ nc))[:, None]
Yb = A[N.ELEMENTS['RW']['cld']] @ R.T + t
Yt = A[N.ELEMENTS['RB']['cld']] @ R.T + t
# 同口径比较：底只有 3 个可见角，绝不能用 3 角均值去比 4 角标注均值
err_b, err_b_c, Yb_m = score_like_for_like(Xb, Yb)
err_t, err_t_c, Yt_m = score_like_for_like(Xt, Yt)
print('右桶底：逐角 %.3f m，配对质心 %.3f m | 右桶顶：逐角 %.3f m，质心 %.3f m'
      % (err_b, err_b_c, err_t, err_t_c))
print('（若用 3 角均值减 4 角均值，会凭空多出 7-9 cm——这是指标错，不是误差）')

fig = go.Figure()
for code_, ids, col in (('LB', N.ELEMENTS['LB']['cld'], '#22c55e'), ('LW', N.ELEMENTS['LW']['cld'], '#0ea5e9'),
                        ('RB', N.ELEMENTS['RB']['cld'], '#f59e0b'), ('RW', N.ELEMENTS['RW']['cld'], '#ef4444')):
    P = A[ids] @ R.T + t
    fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode='markers', marker=dict(size=5, color=col),
                               name='标注 ' + code_))
for X, col, lab in ((Xt, '#b45309', '预测顶'), (Xb, '#7f1d1d', '预测底')):
    C = np.vstack([X, X[0]])
    fig.add_trace(go.Scatter3d(x=C[:, 0], y=C[:, 1], z=C[:, 2], mode='lines+markers',
                               line=dict(color=col, width=6), marker=dict(size=4, color=col), name=lab))
fig.update_layout(title='相机系：预测的右桶棱柱 vs 点云标注角点（真值只用于画与打分）', height=560,
                  scene=dict(xaxis_title='x', yaxis_title='y', zaxis_title='z'))
fig.show(renderer='plotly_mimetype')
"""))

c.append(md("""## 6. 误差与上界

同一机制在**真值外参**下是 4.9 / 3.9 cm——那是上界。无真值的 10.2 / 12.7 cm 与上界的差，
全部来自位姿（7.28° / 0.231 m）；位姿又是左桶一个元素（两平行平面）决定的，力臂 2.5 m。
"""))

c.append(code("""res = json.load(open('experiments/freereg_elemgraph/e42_centroid.json'))
r49 = json.load(open('experiments/freereg_elemgraph/e49_principled_r.json'))['picked']
names = ['E37 尺寸比', 'E39 左桶7点', 'E42-B 位置校验', '上界 真T']
base = [0.305, res['A_left7']['base_cen'], r49['base'], res['oracle']['base_cen']]
top = [np.nan, res['A_left7']['top_cen'], r49['top'], res['oracle']['top_cen']]
x = np.arange(len(names)); w = 0.36
fig, ax = plt.subplots(figsize=(8.6, 4.4))
ax.bar(x - w/2, base, w, label='右桶底质心', color='#ef4444')
ax.bar(x + w/2, top, w, label='右桶顶质心', color='#f59e0b')
for k, v in enumerate(base):
    ax.text(k - w/2, v + 0.006, '%.1f' % (v*100), ha='center', fontsize=9)
for k, v in enumerate(top):
    if np.isfinite(v): ax.text(k + w/2, v + 0.006, '%.1f' % (v*100), ha='center', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel('误差 (cm)'); ax.grid(alpha=.3, axis='y')
ax.set_title('右桶关键点 3D 误差（估计中不含真值）'); ax.legend()
plt.tight_layout(); plt.savefig('idea-stage/figures/e42_step6_errors.png', dpi=130, bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e42_step6_errors.png'))
"""))

c.append(md("""## 结论

1. **"相互帮助"的正确载体是地面 + 共享高度，不是尺寸**：尺寸比在斜视下不成立（E37，30.5 cm 报废）；
   地面射线交会是纯几何的，且远优于渲染深度（59.4 cm）。
2. **右桶自己的"位置"能校验位姿，但只能当一条粗对应**：观测足迹质心天然被遮挡偏置（修正后仍 ~10 cm），
   所以位姿 8.33°/0.272 → 7.28°/0.231，右桶 13.2/17.8 → **10.2/12.7 cm**，但到不了 4–5 cm。
3. **剩余差距 100% 在位姿**。要再进一步，需要"整条墙-地交线"这类**不被遮挡偏置、且跨度大**的结构对应，
   而不是单个角点（墙角像点在画面边缘 (2,370)，加进去反而没改善）。
4. 物理下界 ≈ 位姿平移误差 + 力臂 × 旋转误差 + 跨模态标注一致性（~5 cm）。
"""))

nb['cells'] = c
nbf.write(nb, '/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e14_elements_notebooks/e42_pipeline.ipynb')
print('written')
