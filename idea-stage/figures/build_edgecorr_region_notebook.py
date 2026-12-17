"""Single-pair notebook for CP_REGION edge-point cross-modal correspondence and
coarse pose (retained region key edges, dev24 scene0642_02:0->1).  GT only as
offline diagnostic, never used in inference."""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB_PATH = ROOT / 'idea-stage/pilots/edgecorr_pair_region.ipynb'
PAIR_ID = 'scene0642_02:0->1'

def md(x): return nbf.v4.new_markdown_cell(x)
def code(x): return nbf.v4.new_code_cell(x)
cells = []
cells.append(md(r'''# CP_REGION: region key edges -> cross-modal correspondence -> coarse pose

Pair: `scene0642_02:0->1` (dev24).

```
① image side: RGB + DA3 depth + GPT open prompts + SAM3 -> edge points (B/C/P,
   tangent, side normals, struct, instance/region membership)
② cloud side: target dense depth -> region growth + boundary containment +
   fragmented-plane completion -> retained regions -> key-structure edges
   (B depth jump / C crease / P seam, skeletonized) -> edge points with
   type, tangent, side normals, struct, plane membership
③ matching: descriptor vote -> 3-point similarity RANSAC -> refinement
④ no-GT geometric validation gate -> accepted pose T
⑤ visualise frozen cross-modal edge correspondences and 3D alignment;
   GT only in offline diagnostics [GT]
```
'''))
cells.append(code(r'''import os, sys, json, cv2
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from IPython.display import display, Image, HTML

root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))
ROOT = Path('/home/data/return/paper_exam/FreeReg')

from experiments.freereg_arch import data_io
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import (image_struct as IS, cloud_struct as CS,
                                            cloud_struct_region as CSR, configs as CF)

def _show(fig):
    from io import BytesIO
    buf = BytesIO(); fig.savefig(buf, format='png', bbox_inches='tight', dpi=115)
    plt.close(fig); display(Image(data=buf.getvalue()))

def show_table(df, max_height=330):
    display(HTML(f'<div style="max-height:{max_height}px;overflow:auto;border:1px solid #ccc;padding:4px">{df.to_html(index=False, escape=True)}</div>'))

PAIR_ID = 'scene0642_02:0->1'
man = json.load(open(ROOT / 'output/freereg_arch/manifests/scannet_dev24.json'))
row = [r for r in man['pairs'] if r['pair_id'] == PAIR_ID][0]
sealed = json.load(open(ROOT / 'output/freereg_coarsepose/formal/dev24_CP_REGION.json'))
rec = [r for r in sealed['records'] if r['pair_id'] == PAIR_ID][0]
metrics = json.load(open(ROOT / 'output/freereg_coarsepose/formal/dev24_CP_REGION_metrics.json'))
m_pair = [p for p in metrics['selectors']['accepted']['pairs'] if p['pair_id'] == PAIR_ID][0]
cfg = CF.CONFIGS['CP_REGION']

assets = data_io.load_pair_assets(row, view_ns='coarse')
scene, src_id, tgt_id = row['scene'], row['src'], row['tgt']
src, s_info, smaps = IS.build_image_cloud(assets, scene, src_id, cfg['image_cfg'])
D, vt = DP.load_dense_depth(ROOT / 'data/scannet' / scene / 'query' / f'{tgt_id}.dense.depth.png')
tgt, t_info, tmaps = CSR.build_target_cloud_region(assets, D, cfg['target_cfg'])
sel = rec['selections']['accepted']
corrs = sel['correspondences']
T_acc = np.asarray(sel['T'], float)
print('pair', PAIR_ID, '| accepted:', sel['gate_pass'], '| score %.3f' % sel['gate_score'],
      '| n_corr', sel['n_pairs'], '| scale %.4f' % sel['s'])
print('source points', len(src['P']), '| type', dict(Counter(src['T'])), '| struct', dict(Counter(src['STRUCT'])))
print('target points', len(tgt['P']), '| type', dict(Counter(tgt['T'])), '| struct', dict(Counter(tgt['STRUCT'])))
print('target regions', t_info.get('n_regions'), '| edge px', t_info.get('n_boundary_px'),
      '| edge seg B/C/P', t_info.get('n_edge_seg_B'), t_info.get('n_edge_seg_C'), t_info.get('n_edge_seg_P'))
'''))
cells.append(code(r'''# ① inputs + retained regions + region-extracted key edges
img = assets['source_rgb']; H_s, W_s = img.shape[:2]; H_t, W_t = D.shape
Dc = tmaps['Ds']; lab = tmaps['labels']; rinfo = tmaps['region_info']; vc = tmaps['vs']
rngp = np.random.RandomState(5); pal = rngp.uniform(.2, .95, (int(lab.max()) + 3, 3))
rlab = np.ones(lab.shape + (3,), float)
for k in rinfo:
    m = lab == k; rlab[m] = pal[int(k) % len(pal)]
rlab[~vc] = 0
fig, ax = plt.subplots(1, 4, figsize=(22, 5.4))
ax[0].imshow(img); ax[0].set_title(f'source RGB {W_s}x{H_s}')
ax[1].imshow(np.where(vt, D, np.nan), cmap='turbo'); ax[1].set_title('target dense depth')
ax[2].imshow(rlab); ax[2].set_title('retained regions (%d)' % t_info.get('n_regions', 0))
ax[3].imshow(Dc, cmap='gray')
for typ, c in (('C', '#ff2222'), ('B', '#1f77ff'), ('P', '#22aa22')):
    bt = tmaps.get('btype', None)
    if bt is not None:
        m = np.array([[bt[y, x] == typ for x in range(bt.shape[1])] for y in range(bt.shape[0])])
        yy, xx = np.nonzero(m)
        if len(yy): ax[3].scatter(xx, yy, s=1.2, c=c, label=f'{typ} ({len(yy)})')
ax[3].legend(fontsize=6, loc='upper right'); ax[3].set_title('key edges from retained regions')
for a in ax: a.axis('off')
plt.tight_layout(); _show(fig)
'''))
cells.append(code(r'''# ② source/target edge points: type/struct attributes
fig, ax = plt.subplots(1, 2, figsize=(17, 5.6))
ax[0].imshow(img)
col = {'B': '#1f77ff', 'C': '#ff2222', 'P': '#22aa22'}
for typ in ('B', 'C', 'P'):
    m = src['T'] == typ
    if m.any(): ax[0].scatter(src['PIX'][m, 0], src['PIX'][m, 1], s=14, c=col[typ], label=f'{typ} ({m.sum()})', edgecolors='k', linewidths=.2)
ax[0].legend(fontsize=7); ax[0].set_title('source SAM3 edge points by type'); ax[0].axis('off')
ax[1].imshow(np.where(vt, D, np.nan), cmap='gray')
for typ in ('B', 'C', 'P'):
    m = tgt['T'] == typ
    if m.any(): ax[1].scatter(tgt['PIX'][m, 0], tgt['PIX'][m, 1], s=14, c=col[typ], label=f'{typ} ({m.sum()})', edgecolors='k', linewidths=.2)
ax[1].legend(fontsize=7); ax[1].set_title('target region-edge points by type'); ax[1].axis('off')
plt.tight_layout(); _show(fig)

def nearest_attr(cloud, pix):
    j = int(np.argmin(np.linalg.norm(cloud['PIX'] - np.asarray(pix, float), axis=1)))
    return cloud['STRUCT'][j], cloud['PLANE_ID'][j]
rows = []
for c in corrs:
    ss, ps = nearest_attr(src, c['pix_s']); ts, pt = nearest_attr(tgt, c['pix_t'])
    rows.append(dict(pair=f"{c['s_label']}<->{c['t_label']}", type_s=c['type_s'], type_t=c['type_t'],
                     kind_s=c['kind_s'], kind_t=c['kind_t'], struct_s=ss, struct_t=ts,
                     prompt_s=c.get('sam3_prompt_s', ''), plane_t=pt,
                     dist=round(c['dist'], 3), angle_deg=round(c['angle_deg'], 1)))
show_table(pd.DataFrame(rows), max_height=300)
print('type pairs', dict(Counter((c['type_s'], c['type_t']) for c in corrs)))
'''))
cells.append(code(r'''# ③ frozen cross-modal edge correspondences: left source RGB, right target depth
fig = plt.figure(figsize=(18, 8.2), dpi=120)
axL = fig.add_axes([0.01, 0.07, 0.47, 0.86]); axR = fig.add_axes([0.52, 0.07, 0.47, 0.86])
axL.imshow(img); axL.set_title('source RGB plane: matched edge pixels')
axR.imshow(np.where(vt, D, np.nan), cmap='turbo'); axR.set_title('target depth plane: matched key-edge pixels')
rng = np.random.RandomState(11)
for c in corrs:
    colr = rng.rand(3) * 0.75 + 0.15
    us, vs = c['pix_s']; ut, vt_ = c['pix_t']
    axL.scatter([us], [vs], s=36, color=colr, edgecolors='white', linewidths=.5, zorder=5)
    axR.scatter([ut], [vt_], s=36, color=colr, edgecolors='white', linewidths=.5, zorder=5)
    axL.text(us + 4, vs - 4, c['s_label'], fontsize=6, color='white', bbox=dict(fc='black', alpha=.55, pad=.5, lw=0))
    axR.text(ut + 4, vt_ - 4, c['t_label'], fontsize=6, color='white', bbox=dict(fc='black', alpha=.55, pad=.5, lw=0))
    fig.add_artist(ConnectionPatch(xyA=(us, vs), coordsA=axL.transData,
                                   xyB=(ut, vt_), coordsB=axR.transData, color=colr, lw=1.2, alpha=.75))
axL.axis('off'); axR.axis('off')
fig.suptitle(f'{PAIR_ID}: accepted edge-point correspondence ({len(corrs)} pairs, no GT used)', fontsize=12)
_show(fig)
'''))
cells.append(code(r'''# ④ 3D point-cloud alignment in target camera frame (plotly)
import plotly.graph_objects as go
T_plot = T_acc[:3, :3]; t_plot = T_acc[:3, 3]
P_s = src['P']; P_t = tgt['P']; P_s_tr = P_s @ T_plot.T + t_plot
fig3 = go.Figure()
fig3.add_trace(go.Scatter3d(x=P_t[:, 0], y=P_t[:, 1], z=P_t[:, 2], mode='markers',
                            marker=dict(size=2.5, color='#888888'), name='target region-edge points'))
fig3.add_trace(go.Scatter3d(x=P_s_tr[:, 0], y=P_s_tr[:, 1], z=P_s_tr[:, 2], mode='markers',
                            marker=dict(size=3, color='#1f77ff'), name='source edge points (T accepted)'))
for c in corrs:
    xs = np.asarray(c['xs'], float); xt = np.asarray(c['xt'], float)
    xtr = T_plot @ xs + t_plot
    fig3.add_trace(go.Scatter3d(x=[xtr[0], xt[0]], y=[xtr[1], xt[1]], z=[xtr[2], xt[2]],
                                mode='lines', line=dict(width=3, color='#ff2222'),
                                showlegend=False, hoverinfo='skip'))
fig3.update_layout(title=f'{PAIR_ID}: accepted edge correspondence 3D alignment (target camera frame)',
                   scene=dict(aspectmode='data'), margin=dict(l=0, r=0, t=40, b=0), height=560)
display(HTML(fig3.to_html(include_plotlyjs='cdn', full_html=False)))
'''))
cells.append(code(r'''# ⑤ gate details and offline GT diagnostics [GT only]
T_gt = np.linalg.inv(np.loadtxt(row['target_pose'])) @ np.loadtxt(row['source_pose'])
E = np.linalg.inv(T_gt) @ T_acc
rre = float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
rte = float(np.linalg.norm(E[:3, 3]))
v = sel['val']; o = sel['obs']
print('accepted:', rec['accepted_selection'], '| gate_pass', sel['gate_pass'], '| score %.3f' % sel['gate_score'])
print('validation:', {k: round(v[k], 3) for k in ('base_score', 'score', 'edge_f', 'edge_r')})
print('fwd:', {k: round(v['fwd'][k], 3) for k in ('strict', 'wide', 'inview', 'med')})
print('rev:', {k: round(v['rev'][k], 3) for k in ('strict', 'wide', 'inview', 'med')})
print('observation:', {k: round(o[k], 3) for k in ('visible_frac', 'geom_support', 'raw_strict', 'raw_wide', 'raw_med_diff')})
print('[GT offline] RRE %.2f deg | RTE %.3f m | IR %.3f | IN %d | n_pairs %d' % (
    rre, rte, m_pair['ir'], m_pair['inliers'], m_pair['n_pairs_output']))
print('timings', rec.get('timings'))
'''))
nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, str(NB_PATH)); print('wrote', NB_PATH)
