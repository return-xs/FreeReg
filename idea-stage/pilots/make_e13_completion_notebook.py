"""Build the E13 completion notebook with an INTERACTIVE plotly point cloud.

Not a static PNG: the cloud, the annotation, the prism corners and the
leave-one-out prediction are plotly Scatter3d traces; a dropdown switches
between the full model and drop0..drop3.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# E13 · 点云上的元素 3D 棱柱补齐（交互式）

下面是**可旋转/缩放的 plotly 点云**，不是静态图。

- 灰点：实际参与拟合的桶身点云；
- 红点：人工 3D 标注（参与分配的三个角）；
- 红叉：被留出的那个角（真值）；
- 青三角：棱柱模型的四个角；
- 黄星：留一法补出来的预测。

右上角下拉框切换：完整模型 / drop 0 / drop 1 / drop 2 / drop 3。
"""))

cells.append(code("""import os, sys, json
ROOT = '/home/data/return/paper_exam/FreeReg'
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np, cv2
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import experiments.freereg_sparse_match.diag_planes_depth as dpd
"""))

cells.append(code("""d = np.load('idea-stage/pilots/e5v3/0.npz', allow_pickle=True)
img, cloud, K, T = d['image'], d['cloud'], d['K'], d['T']
H, W = img.shape[:2]
ann = np.array(json.load(open('idea-stage/pilots/mit76_cloud3d_annotation.json'))['cloud3d']['points'])
up = np.array([0.05, 0.87, 0.5]); up /= np.linalg.norm(up)
print('cloud', cloud.shape, 'annotations', ann.shape)
"""))

cells.append(code("""def bin_points(ci):
    r_,g_,b_ = img[:,:,0].astype(int), img[:,:,1].astype(int), img[:,:,2].astype(int)
    blue = ((b_>r_+25)&(b_>g_+10)&(b_>40)).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    n,lab,st,cent = cv2.connectedComponentsWithStats(blue, 8)
    Y = cloud @ T[:3,:3].T + T[:3,3]; z = Y[:,2]
    u = np.round(K[0,0]*Y[:,0]/np.maximum(z,1e-6)+K[0,2]).astype(int)
    v = np.round(K[1,1]*Y[:,1]/np.maximum(z,1e-6)+K[1,2]).astype(int)
    ok = (z>0.1)&(u>=0)&(u<W)&(v>=0)&(v<H); idx = np.nonzero(ok)[0]
    inside = (lab==ci)[np.clip(v[idx],0,H-1), np.clip(u[idx],0,W-1)]
    sel = ok.copy(); sel[idx[~inside]] = False
    return cloud[sel]

def prism(X):
    dpd.RNG = np.random.default_rng(0)
    hh = X @ up; Xt = X[hh >= np.percentile(hh, 78)]
    mt = Xt.mean(0); _,_,vt = np.linalg.svd(Xt-mt, full_matrices=False)
    nt = vt[-1]; nt = nt if nt@up > 0 else -nt; dt = -nt@mt
    pls = dpd.ransac_planes(X, 0.02, 60, 600, 8)
    vert = [(nn,dd,c) for nn,dd,c in pls if abs(nn@up) < 0.3]
    if len(vert) < 2: return None
    (n1,d1,_),(n2,d2,_) = vert[0], vert[1]
    A = np.vstack([n1,n2,nt])
    if abs(np.linalg.det(A)) < 1e-9: return None
    C0 = np.linalg.solve(A, np.array([-d1,-d2,-dt]))
    t1 = np.cross(up,n2); t1 /= np.linalg.norm(t1)
    t2 = np.cross(up,n1); t2 /= np.linalg.norm(t2)
    u1, u2 = X@t1, X@t2
    W1 = np.percentile(u1,98)-np.percentile(u1,2)
    W2 = np.percentile(u2,98)-np.percentile(u2,2)
    cen = X.mean(0); s1 = np.sign((cen-C0)@t1); s2 = np.sign((cen-C0)@t2)
    return np.array([C0, C0+s1*t1*W1, C0+s2*t2*W2, C0+s1*t1*W1+s2*t2*W2])
"""))

cells.append(code("""r_,g_,b_ = img[:,:,0].astype(int), img[:,:,1].astype(int), img[:,:,2].astype(int)
blue = ((b_>r_+25)&(b_>g_+10)&(b_>40)).astype(np.uint8)
blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
n,lab,st,cent = cv2.connectedComponentsWithStats(blue, 8)
ci = sorted([(st[i,4],i) for i in range(1,n) if cent[i,0]<300 and st[i,4]>3000])[-1][1]
Xl = bin_points(ci)
left_ids = [0,1,2,3]
full = prism(Xl)
print('bin points', len(Xl), 'prism corners', None if full is None else full.round(3).tolist())
"""))

cells.append(code("""drops = [0,1,2,3]
cases = {'full': dict(corners=full, known=ann[left_ids], removed=None, pred=None, err=None)}
for drop in drops:
    p = ann[drop]
    keep = np.linalg.norm(Xl-p, axis=1) > 0.12
    X = Xl[keep]
    cand = prism(X)
    rec = dict(corners=cand, known=None, removed=p, pred=None, err=None, X=X)
    if cand is not None:
        known_ids = [q for q in left_ids if q != drop]
        D = np.linalg.norm(ann[known_ids][:,None]-cand[None], axis=2)
        used=set(); assign={}
        for a,b in sorted(((i,j) for i in range(3) for j in range(4)), key=lambda ij: D[ij]):
            if a in assign or b in used: continue
            assign[a]=b; used.add(b)
        free=[j for j in range(4) if j not in used]
        if len(free)==1:
            rec['pred']=cand[free[0]]; rec['err']=float(np.linalg.norm(rec['pred']-p)); rec['known']=ann[known_ids]
        else:
            rec['known']=ann[known_ids]
    cases[f'drop{drop}']=rec
for k,v in cases.items():
    print(k, 'err', None if v['err'] is None else round(v['err'],3))
"""))

cells.append(code("""def trace_cloud(X, name='cloud'):
    return go.Scatter3d(x=X[:,0], y=X[:,1], z=X[:,2], mode='markers',
                        marker=dict(size=2, color='#94a3b8', opacity=.5), name=name)

def trace_pts(P, name, color, symbol='circle', size=6):
    return go.Scatter3d(x=P[:,0], y=P[:,1], z=P[:,2], mode='markers+text',
                        text=[name]*len(P), textposition='top center',
                        marker=dict(size=size, color=color, symbol=symbol), name=name)

order = ['full','drop0','drop1','drop2','drop3']
fig = go.Figure()
X_show = Xl[np.random.default_rng(0).choice(len(Xl), min(1500,len(Xl)), replace=False)]
fig.add_trace(trace_cloud(X_show, 'cloud (fitted points)'))
spans = {}
for key in order:
    c = cases[key]
    vis = (key == 'full')
    sp0 = len(fig.data)
    if c['known'] is not None:
        fig.add_trace(trace_pts(np.atleast_2d(c['known']), 'annotation', '#ef4444'))
    if c['removed'] is not None:
        fig.add_trace(trace_pts(np.atleast_2d(c['removed']), 'removed', '#dc2626', 'x', 9))
    if c['corners'] is not None:
        fig.add_trace(trace_pts(np.atleast_2d(c['corners']), 'prism corner', '#0891b2', 'diamond', 6))
    if c['pred'] is not None:
        fig.add_trace(trace_pts(np.atleast_2d(c['pred']), 'prediction', '#f59e0b', 'cross', 11))
    for t in fig.data[sp0:]:
        t.visible = vis
    spans[key] = (sp0, len(fig.data))

buttons = []
for key in order:
    vis = [False]*len(fig.data); vis[0] = True
    s0, s1 = spans[key]
    for i in range(s0, s1): vis[i] = True
    c = cases[key]
    lab = key if c['err'] is None else f"{key} (err {c['err']:.2f} m)"
    buttons.append(dict(label=lab, method='update', args=[{'visible': vis}]))

fig.update_layout(updatemenus=[dict(buttons=buttons, direction='down', x=1.02, y=1, showactive=True)],
                  scene=dict(xaxis_title='x', yaxis_title='y', zaxis_title='z', aspectmode='data'),
                  title='E13 prism completion on the point cloud', height=650)

from IPython.display import HTML
HTML(fig.to_html(include_plotlyjs='inline', full_html=False))
"""))
cells.append(md("""## 怎么读这张图

- 灰点云就是实际参与拟合的桶身点（留一法时，被删角 0.12 m 邻域的点已经不在里面）。
- 选 `full`：红点=标注、青三角=棱柱四角，可以看到可见棱角落在桶沿上。
- 选 `drop3` / `drop1`：黄星与红叉基本重合（0.089 / 0.104 m），说明补齐可信。
- 选 `drop0`：黄星偏离明显（0.339 m）。
- 选 `drop2`：棱柱退化，黄星/三角飞到远处（7.73 m）——这就是“没有门控的补齐会给出伪解”。

结论：补齐是**有条件**的候选生成器，不能无条件当结论；下一步加不确定度门控。
"""))

nb['cells'] = cells
nbf.write(nb, 'e13_elements_notebooks/mit76_completion.ipynb')
print('written')
