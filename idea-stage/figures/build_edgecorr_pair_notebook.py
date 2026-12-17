"""Build a focused single-pair notebook for edge-point/pixel cross-modal
correspondence and coarse pose (CP_MAIN accepted pair, dev24). No inference
uses GT; GT is only shown as offline diagnostic, clearly marked."""
from pathlib import Path
import nbformat as nbf

ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB_PATH = ROOT / 'idea-stage/pilots/edgecorr_pair.ipynb'
PAIR_ID = 'scene0661_00:18->19'

def md(x): return nbf.v4.new_markdown_cell(x)
def code(x): return nbf.v4.new_code_cell(x)

cells = []
cells.append(md(r'''# 单 pair 边点/像素级跨模态对应与粗位姿（CP_MAIN accepted，dev24）

Pair: `scene0661_00:18->19`。

本 notebook 展示推理各阶段的实际中间量，不读 GT 选位姿：

```
① 源端（图像侧，无稠密深度）：RGB + DA3 预测深度 + GPT 开放提示词 + SAM3
   -> SAM3 边界上采样边点：B/C/P 类型、切向、侧法向、crest/dihedral/jump、
      邻域结构 struct（corner/T/mid）、所属实例 plane_id
② 目标端（点云侧）：target dense depth（空洞=+inf）
   -> 重建平面/交线边界点：B/C/P 类型、切向、侧法向、结构、所属平面
③ 边点几何描述子匹配：
   type/normal/tangent/context 描述子 -> 双 bank 检索+投票 -> 3点相似变换
   RANSAC（scale 0.82-1.18）-> 精化 -> top-40 假设
④ 无 GT 独立几何验证门控：前向/反向深度一致性 + 边对齐 + 支持度
   -> accepted coarse pose T（source/image camera -> target camera）
⑤ 显示冻结的跨模态边点对应（左 RGB 平面，右 target depth 平面）
   与 3D 点云对齐；GT 仅在最后做离线误差标注 [GT]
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
from matplotlib.lines import Line2D
from IPython.display import display, Image, HTML

root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))
ROOT = Path('/home/data/return/paper_exam/FreeReg')

from experiments.freereg_arch import data_io
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import image_struct as IS, cloud_struct as CS, configs as CF

def _show(fig):
    from io import BytesIO
    buf = BytesIO(); fig.savefig(buf, format='png', bbox_inches='tight', dpi=115)
    plt.close(fig); display(Image(data=buf.getvalue()))

def show_table(df, max_height=330):
    display(HTML(f'<div style="max-height:{max_height}px;overflow:auto;border:1px solid #ccc;padding:4px">{df.to_html(index=False, escape=True)}</div>'))

PAIR_ID = 'scene0661_00:18->19'
man = json.load(open(ROOT / 'output/freereg_arch/manifests/scannet_dev24.json'))
row = [r for r in man['pairs'] if r['pair_id'] == PAIR_ID][0]
sealed = json.load(open(ROOT / 'output/freereg_coarsepose/formal/dev24_CP_MAIN.json'))
rec = [r for r in sealed['records'] if r['pair_id'] == PAIR_ID][0]
metrics = json.load(open(ROOT / 'output/freereg_coarsepose/formal/dev24_CP_MAIN_metrics.json'))
m_pair = [p for p in metrics['selectors']['accepted']['pairs'] if p['pair_id'] == PAIR_ID][0]
cfg = CF.CONFIGS['CP_MAIN']

assets = data_io.load_pair_assets(row, view_ns='coarse')
scene, src_id, tgt_id = row['scene'], row['src'], row['tgt']
src, s_info, smaps = IS.build_image_cloud(assets, scene, src_id, cfg['image_cfg'])
dense_path = ROOT / 'data/scannet' / scene / 'query' / f'{tgt_id}.dense.depth.png'
Dt_inf, vt = DP.load_dense_depth(dense_path)
tgt, t_info, tmaps = CS.build_target_cloud(assets, Dt_inf, cfg['target_cfg'], target_mode='dense')
sel = rec['selections']['accepted']
corrs = sel['correspondences']
T_acc = np.asarray(sel['T'], float)
print('pair:', PAIR_ID, '| accepted gate_pass:', sel['gate_pass'], '| score %.3f' % sel['gate_score'],
      '| n_corr:', sel['n_pairs'], '| scale %.4f' % sel['s'])
print('source points:', len(src['P']), '| struct:', dict(Counter(src['STRUCT'])), '| type:', dict(Counter(src['T'])))
print('target points:', len(tgt['P']), '| struct:', dict(Counter(tgt['STRUCT'])), '| type:', dict(Counter(tgt['T'])))
print('source masks/prompts:', s_info.get('prompts'))
'''))

cells.append(code(r'''# ① 输入端点：源 RGB/DA3/SAM3 与目标 dense depth
img = assets['source_rgb']; H_s, W_s = img.shape[:2]
D_t = Dt_inf; H_t, W_t = D_t.shape
fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
ax[0].imshow(img); ax[0].set_title(f'source RGB {W_s}x{H_s}')
dv = np.where(vt, D_t, np.nan)
im = ax[1].imshow(dv, cmap='turbo', vmin=0, vmax=np.nanpercentile(D_t[vt], 95))
ax[1].set_title(f'target dense depth {W_t}x{H_t} (holes=+inf)')
plt.colorbar(im, ax=ax[1], fraction=0.035)
# sampled source edge points colored by type
ax[2].imshow(img)
col_t = {'B': '#1f77ff', 'C': '#ff2222', 'P': '#22aa22'}
for typ in ('B','C','P'):
    m = src['T'] == typ
    if m.any(): ax[2].scatter(src['PIX'][m,0], src['PIX'][m,1], s=11, c=col_t[typ], label=f'{typ} ({m.sum()})', edgecolors='k', linewidths=.15)
ax[2].legend(fontsize=7, loc='upper right'); ax[2].set_title('source SAM3 edge points by type')
for a in ax: a.axis('off')
plt.tight_layout(); _show(fig)
'''))

cells.append(code(r'''# ② 源/目标边点采样属性：类型、结构、平面/实例归属
fig, ax = plt.subplots(1, 2, figsize=(17, 5.6))
ax[0].imshow(img)
mstruct = {'corner':'o','T':'^','mid':'.','endpoint':'s'}
for st, mk in mstruct.items():
    m = src['STRUCT'] == st
    if m.any(): ax[0].scatter(src['PIX'][m,0], src['PIX'][m,1], s=24 if st!='mid' else 10, marker=mk, label=f'{st} ({m.sum()})', edgecolors='k', linewidths=.2)
ax[0].legend(fontsize=7, loc='upper right'); ax[0].set_title('source edge points: neighborhood structure'); ax[0].axis('off')
ax[1].imshow(dv, cmap='gray', vmin=0, vmax=np.nanpercentile(D_t[vt], 95))
for st, mk in mstruct.items():
    m = tgt['STRUCT'] == st
    if m.any(): ax[1].scatter(tgt['PIX'][m,0], tgt['PIX'][m,1], s=24 if st!='mid' else 10, marker=mk, label=f'{st} ({m.sum()})', edgecolors='k', linewidths=.2)
ax[1].legend(fontsize=7, loc='upper right'); ax[1].set_title('target region-boundary edge points: structure'); ax[1].axis('off')
plt.tight_layout(); _show(fig)

# descriptor/attribute examples
def nearest_attr(cloud, pix):
    d = np.linalg.norm(cloud['PIX'] - np.asarray(pix, float), axis=1)
    j = int(np.argmin(d))
    return cloud['STRUCT'][j], cloud['PLANE_ID'][j], float(d[j])
rows = []
for c in corrs:
    ss, ps, _ = nearest_attr(src, c['pix_s'])
    ts, pt, _ = nearest_attr(tgt, c['pix_t'])
    rows.append(dict(pair=f"{c['s_label']}<->{c['t_label']}", type_s=c['type_s'], type_t=c['type_t'],
                     kind_s=c['kind_s'], kind_t=c['kind_t'], struct_s=ss, struct_t=ts,
                     plane_s=c.get('sam3_instance_s',''), plane_t=pt,
                     dist=round(c['dist'],3), angle_deg=round(c['angle_deg'],1)))
df_corr = pd.DataFrame(rows)
show_table(df_corr, max_height=340)
print('match type pairs:', dict(Counter((c['type_s'], c['type_t']) for c in corrs)))
print('match struct pairs:', dict(Counter((r['struct_s'], r['struct_t']) for r in rows)))
'''))

cells.append(code(r'''# ③ 冻结跨模态边点对应：左=source RGB 平面，右=target depth 平面
fig = plt.figure(figsize=(18, 8.2), dpi=120)
axL = fig.add_axes([0.01, 0.07, 0.47, 0.86]); axR = fig.add_axes([0.52, 0.07, 0.47, 0.86])
axL.imshow(img); axL.set_title('source RGB plane: matched SAM3 edge pixels', fontsize=11)
axR.imshow(dv, cmap='turbo', vmin=0, vmax=np.nanpercentile(D_t[vt], 95))
axR.set_title('target depth plane: matched reconstructed edge pixels', fontsize=11)
rng = np.random.RandomState(11)
for i, c in enumerate(corrs):
    col = rng.rand(3) * 0.75 + 0.15
    us, vs = c['pix_s']; ut, vt_ = c['pix_t']
    axL.scatter([us], [vs], s=42, color=col, edgecolors='white', linewidths=.6, zorder=5)
    axR.scatter([ut], [vt_], s=42, color=col, edgecolors='white', linewidths=.6, zorder=5)
    axL.text(us + 4, vs - 4, c['s_label'], fontsize=6.5, color='white',
             bbox=dict(fc='black', alpha=.55, pad=.6, lw=0))
    axR.text(ut + 4, vt_ - 4, c['t_label'], fontsize=6.5, color='white',
             bbox=dict(fc='black', alpha=.55, pad=.6, lw=0))
    # connection through a shared figure-level annotate
    con = plt.matplotlib.patches.ConnectionPatch(
        xyA=(us, vs), coordsA=axL.transData, xyB=(ut, vt_), coordsB=axR.transData,
        color=col, lw=1.4, alpha=.75)
    fig.add_artist(con)
for a in (axL, axR): a.axis('off')
fig.suptitle(f'{PAIR_ID}: accepted correspondence set ({len(corrs)} edge-point pairs, no GT used)', fontsize=12)
_show(fig)
'''))

cells.append(code(r'''# ④ 3D 点云对齐（target camera frame）：蓝 source 边点经 accepted T 变换，灰 target 点云，彩线=匹配
import plotly.graph_objects as go
from IPython.display import HTML
from scipy.spatial import cKDTree
T_plot = T_acc[:3, :3]; t_plot = T_acc[:3, 3]
P_s = src['P']; P_t = tgt['P']
P_s_tr = (P_s @ T_plot.T) + t_plot
idx_s = np.random.RandomState(0).choice(len(P_t), min(800, len(P_t)), replace=False)
fig3 = go.Figure()
fig3.add_trace(go.Scatter3d(x=P_t[idx_s,0], y=P_t[idx_s,1], z=P_t[idx_s,2], mode='markers',
                            marker=dict(size=2, color='#888888'), name='target depth edge points'))
fig3.add_trace(go.Scatter3d(x=P_s_tr[:,0], y=P_s_tr[:,1], z=P_s_tr[:,2], mode='markers',
                            marker=dict(size=3, color='#1f77ff'), name='source edge points (T accepted)'))
for i, c in enumerate(corrs):
    xs = np.asarray(c['xs'], float); xt = np.asarray(c['xt'], float)
    xtr = T_plot @ xs + t_plot
    fig3.add_trace(go.Scatter3d(x=[xtr[0], xt[0]], y=[xtr[1], xt[1]], z=[xtr[2], xt[2]],
                                mode='lines', line=dict(width=3, color='#ff2222'),
                                showlegend=False, hoverinfo='skip'))
fig3.update_layout(title=f'{PAIR_ID}: accepted edge-point correspondence 3D alignment (target camera frame)',
                   scene=dict(aspectmode='data'), margin=dict(l=0,r=0,t=40,b=0), height=560)
display(HTML(fig3.to_html(include_plotlyjs='cdn', full_html=False)))
'''))

cells.append(code(r'''# ⑤ 门控结果与离线误差（GT 仅此处用于诊断，不参与推理）
T_gt = np.linalg.inv(np.loadtxt(row['target_pose'])) @ np.loadtxt(row['source_pose'])
E = np.linalg.inv(T_gt) @ T_acc
rre = float(np.degrees(np.arccos(np.clip((np.trace(E[:3,:3]) - 1) / 2, -1, 1))))
rte = float(np.linalg.norm(E[:3,3]))
v = sel['val']; o = sel['obs']
print('accepted selection:', rec['accepted_selection'], '| gate_score %.3f' % sel['gate_score'],
      '| gate_pass', sel['gate_pass'], '| g0_gate_score %.3f' % sel['g0_gate_score'])
print('validation:', {k: round(v[k],3) for k in ('base_score','score','edge_f','edge_r')},
      '| fwd', {k: round(v['fwd'][k],3) for k in ('strict','wide','inview','med')},
      '| rev', {k: round(v['rev'][k],3) for k in ('strict','wide','inview','med')})
print('observation:', {k: round(o[k],3) for k in ('visible_frac','geom_support','raw_strict','raw_wide','raw_med_diff')})
print('[GT offline] RRE = %.2f deg, RTE = %.3f m; n_pairs = %d; median_d = %.3f; mean_dir_deg = %.2f' % (
    rre, rte, sel['n_pairs'], sel['median_d'], sel['mean_dir_deg']))
print('timings (s):', rec.get('timings'))
'''))

cells.append(md(r'''## 结果说明

- 本 pair 的 accepted 位姿来自无 GT 的独立几何验证门控，14 对冻结跨模态边点对应支撑；
- 源端边点携带 `type (B/C/P)`、切向、侧法向、`struct (corner/T/mid)`、SAM3 实例归属；
  目标端边点携带 `type`、切向、侧法向、`struct`、所属平面；
- 上方左图（RGB 相机平面）与右图（target depth 相机平面）用同色线连接的是**同一对**
  跨模态边点；3D 图展示 accepted 相似变换对齐后的边点对应；
- 门控分数、前向/反向深度一致性与离线 GT 误差仅用于诊断，不参与候选选择。
'''))

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, str(NB_PATH))
print('wrote', NB_PATH)
