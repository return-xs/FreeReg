from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/pilots/thresholdfree_test_pair.ipynb'
PAIR_ID = 'scene0197_01:0->5'
def md(x): return nbf.v4.new_markdown_cell(x)
def code(x): return nbf.v4.new_code_cell(x)
cells = [
md('''# 去阈值连续几何原型（test24 单 pair，D1–D3）

Pair: `scene0030_02:5->10`（**test 划分**）。

本 notebook 展示去阈值化的前三个模块，不使用任何手工几何阈值：
- **D1 连续特征场**：局部切平面残差、法向变化、log-depth；
- **D2 概率平面混合**：鲁棒 Student-t 平面似然 + 法向一致项，K 由 BIC 模型证据自动选择；输出连续平面后验与熵；
- **D3 连续边缘场**：相邻点后验余弦距离、法向变化、log 深度比、局部残差变化的经验分位秩组合，连续分数不再硬分 B/C/P。

注意：D4 软匹配/GNC 与 D5 连续后验门控尚待接入，本 notebook 只覆盖 D1–D3 层。'''),
code('''import os, sys, json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from IPython.display import display, Image, HTML
root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))
ROOT = Path('/home/data/return/paper_exam/FreeReg')
from experiments.freereg_arch import data_io
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import thresholdfree_features as TF

def show(fig):
    from io import BytesIO
    buf = BytesIO(); fig.savefig(buf, format='png', bbox_inches='tight', dpi=115)
    plt.close(fig); display(Image(data=buf.getvalue()))

PAIR_ID = 'scene0197_01:0->5'
man = json.load(open(ROOT / 'output/freereg_arch/manifests/scannet_test24.json'))
row = [r for r in man['pairs'] if r['pair_id'] == PAIR_ID][0]
assets = data_io.load_pair_assets(row, view_ns='coarse')
D, vt = DP.load_dense_depth(ROOT / 'data/scannet' / row['scene'] / 'query' / f"{row['tgt']}.dense.depth.png")
t0 = time.time(); feat = TF.local_features(D, assets['Kt']); t1 = time.time()
mix = TF.plane_mixture(feat, k_max=6); t2 = time.time()
edge = TF.continuous_edge_field(feat, mix); t3 = time.time()
print('pair', PAIR_ID, '| target depth', D.shape, '| valid frac %.3f' % vt.mean())
print('D1 %.2fs | D2 %.2fs | D3 %.2fs' % (t1-t0, t2-t1, t3-t2))
print('D2 BIC selected K =', mix['K'], '| BIC over K:', {k: round(v,1) for k,v in mix['bic_all'].items()})
print('soft entropy median/p90: %.3f / %.3f' % (np.nanmedian(mix['ent_map']), np.nanpercentile(mix['ent_map'][feat['vc']], 90)))
print('edge score median/max: %.3f / %.3f' % (np.median(edge['edge_score']), edge['edge_score'].max()))
'''),
code('''# D1 continuous features
fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
for a, arr, title, cmap in [
    (ax[0], np.where(feat['vc'], feat['tangent_res'], np.nan), 'D1 local tangent residual (m)', 'magma'),
    (ax[1], np.where(feat['vc'], feat['normal_var'], np.nan), 'D1 local normal variation', 'inferno'),
    (ax[2], np.where(feat['vc'], feat['logD'], np.nan), 'D1 log-depth', 'turbo'),
    (ax[3], mix['ent_map'], 'D2 soft plane posterior entropy', 'viridis')]:
    im = a.imshow(arr, cmap=cmap); a.set_title(title); a.axis('off'); plt.colorbar(im, ax=a, fraction=.035)
plt.tight_layout(); show(fig)
'''),
code('''# D2 probabilistic plane mixture: argmax soft component + continuous boundary posterior + D3 edge field
K = mix['K']
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
ax[0].imshow(mix['hard'], cmap='tab20'); ax[0].set_title(f'D2 argmax plane component (K={K} BIC-selected)')
ax[1].imshow(mix['post_boundary'], cmap='magma'); ax[1].set_title('D2 continuous posterior boundary')
im = ax[2].imshow(edge['edge_score'], cmap='inferno'); ax[2].set_title('D3 continuous edge field (rank features)')
ax[2].axis('off'); plt.colorbar(im, ax=ax[2], fraction=.035)
for a in ax: a.axis('off')
plt.tight_layout(); show(fig)
'''),
code('''# D2 soft plane component sizes + continuous posterior examples (not hard decisions internally)
import plotly.graph_objects as go
vc = feat['vc']; resp = mix['resp']; pts = feat['X'][vc]
sizes = resp.sum(0); hard_all = mix['hard'][vc]
print('soft component mass:', np.round(sizes,1).tolist())
print('argmax component counts (visualization only):', dict(zip(*np.unique(hard_all, return_counts=True))))
rng = np.random.RandomState(0)
idx = rng.choice(len(pts), min(2500, len(pts)), replace=False)
fig3 = go.Figure(go.Scatter3d(x=pts[idx,0], y=pts[idx,1], z=pts[idx,2], mode='markers',
    marker=dict(size=2.5, color=hard_all[idx], colorscale='Turbo', opacity=.8)))
fig3.update_layout(title='D2 probabilistic plane mixture: argmax soft component (3D)', height=500,
                   scene=dict(aspectmode='data'), margin=dict(l=0,r=0,t=40,b=0))
display(HTML(fig3.to_html(include_plotlyjs='cdn', full_html=False)))
'''),
md('''## 本层状态

- D1/D2/D3 已经按“无阈值”要求实现：没有 B/C/P 硬分类、没有区域生长/合并/平面 RMS/面积阈值；
- D2 的平面数由 BIC 模型证据选择，每个点保留连续后验 soft assignment，边界由后验余弦距离连续给出；
- D3 边缘分数是连续经验分位秩特征组合，不进行硬阈值二值化。
- 待完成：D4（连续描述子 + Sinkhorn 软匹配 + GNC）与 D5（连续后验/模型证据选解），以及完整 dev24/test24 评测。
''')]
nb = nbf.v4.new_notebook(); nb['cells'] = cells; nb['metadata'] = {'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}}
nbf.write(nb, str(NB)); print('wrote', NB)
