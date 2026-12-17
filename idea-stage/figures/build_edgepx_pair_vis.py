"""Build EdgePX single-pair stage-by-stage notebook (reference: pipeline_flow.ipynb).

Follows project visualization rules:
- ipynb shows actual intermediate quantities in execution order, not just a
  summary metric chart;
- point-cloud 3D views use plotly.graph_objects as go;
- correspondence view: left = source RGB camera plane, right = target point
  cloud projected to depth camera plane, colored lines connect pixel/point;
- GT is used ONLY for offline coloring/scoring in visualization (clearly
  marked), never in inference.
"""
from pathlib import Path
import json
import nbformat as nbf
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
PAIR_ID = 'scene0661_00:18->19'
NB_PATH = ROOT / 'idea-stage/edgepx_pair_vis.ipynb'
FIG_PATH = ROOT / 'idea-stage/figures/edgepx_pair_vis_summary.png'


def cell(code=None, md=None):
    return nbf.v4.new_markdown_cell(md) if md is not None else nbf.v4.new_code_cell(code)


def build():
    cells = []
    cells.append(cell(md=r'''# EdgePX 单 pair 处理流程可视化（按实际执行顺序，scene0661_00:18→19，dev24）

参考 `idea-stage/pilots/pipeline_flow.ipynb`：按方法实际执行顺序逐阶段展示**真实中间量**，不是汇总指标图。

```
① 输入成图
   源端：RGB / DA3 度量深度 / SAM3 实例 mask / DA3 深度结构边
   目标端：raw 稀疏深度 / raw_recon 重建深度 / 平面标签 / C-P-B 重建边
② 边点采样（源端）：SAM3 轮廓点 + 有 SAM3 关联的 DA3 结构补边
    记录 type / 切向 / 侧法向 / dihedral / jump / SAM3 归属 / 邻域结构
② 边点采样（目标端）：raw_recon C/P/B 边点 + 同类属性
③ 边点对几何描述子 → 双 bank 检索 → 去重投票 → 3 点相似变换 RANSAC → 精化
④ 候选假设评分（P0 冻结 G0 观测门控 + edge support≥8）
⑤ 接受位姿的冻结对应关系：左=源 RGB 平面，右=目标点云投影到深度相机平面
⑥ 位姿验收与回投：G0 观测分量 / 接受位姿把源边点投回目标深度平面 / 3D 对齐
⑦ 归因、耗时与当前阶段状态
```

> GT（manifest 中的 `source_pose/target_pose`）只在 **⑥/评测/着色诊断** 中使用，标为 `[GT]`；方法推理不读取 GT。'''))

    cells.append(cell(code=r'''import os, sys, json, cv2
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from scipy.spatial import cKDTree
from IPython.display import display, Image
import plotly.graph_objects as go

root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root)
sys.path.insert(0, str(root))
ROOT = Path('/home/data/return/paper_exam/FreeReg')

from experiments.freereg_arch import data_io, state_clean as SC, acceptance as AC
from experiments.freereg_edgepx import edge_points as EP, pair_match as PM, configs
from experiments.freereg_biedge.depth_plane_target import extract_target_structure_edges
from experiments.freereg_multiedge.common import backproject

def _show(fig):
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig)
    display(Image(data=buf.getvalue()))

PAIR_ID = 'scene0661_00:18->19'
man = json.load(open(ROOT / 'output/freereg_arch/manifests/scannet_dev24.json'))
row = [r for r in man['pairs'] if r['pair_id'] == PAIR_ID][0]
sealed = json.load(open(ROOT / 'output/freereg_edgepx/formal/dev24_EDGEPX_MAIN.json'))
rec = [r for r in sealed['records'] if r['pair_id'] == PAIR_ID][0]
metrics = json.load(open(ROOT / 'output/freereg_edgepx/formal/dev24_EDGEPX_MAIN_metrics.json'))
m_pair = [r for r in metrics['selectors']['accepted']['pairs'] if r['pair_id'] == PAIR_ID][0]

cfg = configs.CONFIGS['EDGEPX_MAIN']
ep_cfg, pm_cfg = configs.split_source_match_cfg(cfg)
assets = data_io.load_pair_assets(row, view_ns='edgepx')
src, s_info = EP.build_source_cloud(assets, ep_cfg)
tgt, t_info = EP.build_target_cloud(assets, ep_cfg)
mres = PM.match_clouds(src, tgt, pm_cfg)

sel = rec['selections']['accepted']
T_pred = np.asarray(sel['T'], float)
T_gt = np.linalg.inv(np.loadtxt(row['target_pose'])) @ np.loadtxt(row['source_pose'])  # [GT] offline only
Rg, tg = T_gt[:3, :3], T_gt[:3, 3]
Ks, Kt = assets['Ks'], assets['Kt']
img = assets['source_rgb']; Hs, Ws = img.shape[:2]
raw = assets['raw']; Ht, Wt = raw.shape
D_rec = assets['base']['rec']['D_rec']; L_m = assets['base']['merge']['L']
plane_normals_t = np.asarray(assets['base']['merge']['plane_normals'], float)
print('pair:', PAIR_ID, '| source RGB', img.shape, '| target depth', raw.shape)
print('accepted pose:', rec['accepted_selection'], '| n_pass_hyp', rec['n_gate_pass'],
      '| support', sel['n_pairs'], '| scale', round(sel['s'], 4))
print('accepted metrics [GT]: RRE=%.2f deg  RTE=%.3f m  IR=%.3f  IN=%d  IR_gtd=%.3f' % (
    m_pair['rre'], m_pair['rte'], m_pair['ir'], m_pair['inliers'], m_pair['ir_gt']))
print('source points', len(src['P']), s_info['rel_counts'], '| target points', len(tgt['P']))'''))

    # Stage 1 inputs
    cells.append(cell(md=r'''## ① 输入成图（方法真实中间量）

源端：SAM3 多实例 mask（wall/floor/table/chair…）定义关键结构；DA3 度量深度提供 3D/法向/深度跳变；
在源端 640×480 深度上运行与目标一致的深度平面重建得到 DA3 结构边。
目标端：raw 稀疏深度 → `raw_recon`（16×16 棋盘 50% 分块，不含 `raw_holdout`）→ 两层平面重建 →
合并平面标签 + C/P/B 重建边；`raw_holdout` 只用于独立验收 witness。'''))

    cells.append(cell(code=r'''# ---- ① source intermediate maps ----
instances = SC.select_instances(assets['meta'], assets['masks'])
Wr, Hr = ep_cfg.get('src_resize', (640, 480))
ds_r = cv2.resize(assets['Ds'], (Wr, Hr), interpolation=cv2.INTER_NEAREST)
Ks_r = Ks.copy()
Ks_r[0,0] *= Wr/float(Ws); Ks_r[1,1] *= Hr/float(Hs); Ks_r[0,2] *= Wr/float(Ws); Ks_r[1,2] *= Hr/float(Hs)
st = extract_target_structure_edges(ds_r, Ks_r, max_edges=ep_cfg.get('source_max_edges', 160), view_ns='src_da3')

# source mask overlay (RGB plane)
ov_src = img.copy()
prompt_colors = {'table': (255, 80, 80), 'chair': (80, 220, 80), 'wall': (80, 160, 255),
                 'floor': (255, 200, 60), 'whiteboard': (255, 120, 255),
                 'computer desk': (0, 220, 220), 'monitor': (200, 120, 255),
                 'water bottle': (255, 255, 120)}
for ins in instances:
    m = ins['mask'].astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    col = prompt_colors.get(ins['prompt'], (255, 255, 255))
    cv2.drawContours(ov_src, cnts, -1, col, 2)

# source DA3 structure edges overlay
ov_edge_src = img.copy()
for e in st['edges']:
    p0, p1 = np.asarray(e['p0'], float), np.asarray(e['p1'], float)
    uv0 = Ks @ p0; uv1 = Ks @ p1
    if uv0[2] <= 0 or uv1[2] <= 0: continue
    a = (int(round(uv0[0]/uv0[2]*(Ws/Wr))), int(round(uv0[1]/uv0[2]*(Hs/Hr))))
    b = (int(round(uv1[0]/uv1[2]*(Ws/Wr))), int(round(uv1[1]/uv1[2]*(Hs/Hr))))
    col = {'B': (40, 110, 255), 'C': (255, 50, 50), 'P': (40, 200, 90)}.get(str(e['type']), (255, 255, 0))
    cv2.line(ov_edge_src, a, b, col, 2)

# ---- ① target intermediate maps ----
raw_vis = np.where(raw > 0, raw, np.nan)
fig, ax = plt.subplots(2, 4, figsize=(20, 8.6))
ax[0,0].imshow(img); ax[0,0].set_title('source RGB (%dx%d)' % (Ws, Hs))
ax[0,1].imshow(assets['Ds'], cmap='turbo', vmin=0, vmax=np.nanpercentile(assets['Ds'][assets['Ds']>0], 95) if (assets['Ds']>0).any() else 5)
ax[0,1].set_title('source DA3 depth (m)')
ax[0,2].imshow(ov_src); ax[0,2].set_title('SAM3 selected instances (%d, colored by prompt)' % len(instances))
ax[0,3].imshow(ov_edge_src); ax[0,3].set_title('source DA3 structure edges (%d; B/C/P)' % len(st['edges']))
ysr, xsr = np.nonzero(raw > 0)
if len(ysr): ax[1,0].scatter(xsr, ysr, c=raw[ysr, xsr], s=1.2, cmap='turbo')
ax[1,0].set_xlim(0, Wt); ax[1,0].set_ylim(Ht, 0); ax[1,0].set_aspect('equal')
ax[1,0].set_title('target raw sparse depth (valid %.1f%%; valid px colored by z)' % (100*(raw>0).mean()))
ax[1,1].imshow(np.where(D_rec>0, D_rec, np.nan), cmap='turbo'); ax[1,1].set_title('target raw_recon reconstructed depth')
rng = np.random.default_rng(7)
pal = rng.integers(40, 255, size=(max(L_m.max()+2, 2), 3), dtype=np.uint8)
lab_rgb = np.zeros(L_m.shape + (3,), np.uint8); mm = L_m >= 0; lab_rgb[mm] = pal[L_m[mm]]
ax[1,2].imshow(lab_rgb); ax[1,2].set_title('target merged plane labels (%d planes)' % len(plane_normals_t))
# draw edges cleanly on RGB copy
Dvis = cv2.cvtColor((np.clip(D_rec, 0, 5)/5*255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
for e in assets['base']['edges']:
    p0, p1 = np.asarray(e['p0'], float), np.asarray(e['p1'], float)
    uv0 = Kt @ p0; uv1 = Kt @ p1
    if uv0[2] <= 0 or uv1[2] <= 0: continue
    a = (int(round(uv0[0]/uv0[2])), int(round(uv0[1]/uv0[2])))
    b = (int(round(uv1[0]/uv1[2])), int(round(uv1[1]/uv1[2])))
    col = {'B': (40, 110, 255), 'C': (255, 50, 50), 'P': (40, 200, 90)}.get(str(e['type']), (255, 255, 0))
    cv2.line(Dvis, a, b, col, 2)
ax[1,3].imshow(Dvis); ax[1,3].set_title('target raw_recon edges (%d; B blue/C red/P green)' % len(assets['base']['edges']))
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); _show(fig)
from collections import Counter
print('source SAM3 instances:', [(x['key'], x['prompt']) for x in instances])
print('source DA3 edges by type:', dict(Counter(e['type'] for e in st['edges'])))
print('target raw_recon edges by type:', dict(Counter(e['type'] for e in assets['base']['edges'])))
print('target raw valid frac %.3f | raw_recon valid frac %.3f | raw_holdout valid frac %.3f' % (
    (raw>0).mean(), (assets['raw_recon']>0).mean(), (assets['raw_holdout']>0).mean()))'''))

    # Stage 2 edge sampling source/target
    cells.append(cell(md=r'''## ② 边点/像素采样与属性

**源端**：`source_budget=500 = sam3_budget 250 + da3_budget 250`。
- SAM3 轮廓点在 mask 边界像素沿轮廓采样：3D 点严格落在像素射线上（局部同侧 mask 内有效深度），
  切向来自同侧 3D 轮廓，侧法向由同侧有效 3D 点局部平面拟合；类型统一定义为
  B(depth jump>0.10m) / C(无跳变且 dihedral≥25°) / P(平面或语义分界)。
- DA3 结构补边只保留带 SAM3 显式关联的点（`inside_instance` / `boundary_band` / `near_boundary`），
  不再把全图 DA3 边直接混入。
- 每个点记录：`type, u, side_normals, dihedral, jump, edge_id/len/f, pix_s, SAM3 prompt/instance/relation, 邻域 kind/nbr_deg/turn/corner_dist`。

**目标端**：在 `raw_recon` 重建边上按 3D 弧长采样 500 点，记录同类属性与邻域结构；**不读 GT**。'''))

    cells.append(cell(code=r'''from collections import Counter
# source edge points on RGB plane (colored by source_kind, with type/kind printed in table)
fig, ax = plt.subplots(1, 3, figsize=(20, 6.4))
ax[0].imshow(img)
for kind, col in [('da3_structure', '#ffb000'), ('sam3_contour', '#00e5ff')]:
    m = src['SRC_KIND'] == kind
    ax[0].scatter(src['PIX'][m,0], src['PIX'][m,1], s=8, c=col, edgecolors='black', linewidths=.2,
                  label='%s (%d)' % (kind, m.sum()))
ax[0].legend(loc='upper right', fontsize=9); ax[0].axis('off')
ax[0].set_title('source edge-point sampling (RGB plane)')

# source zoom around an in-image key-structure region (within bounds, clipped labels)
in_img = (src['PIX'][:,0] >= 20) & (src['PIX'][:,0] < Ws-20) & (src['PIX'][:,1] >= 20) & (src['PIX'][:,1] < Hs-20)
sam_m = in_img & (src['SRC_KIND'] == 'sam3_contour')
if sam_m.any():
    cx = int(np.median(src['PIX'][sam_m, 0])); cy = int(np.median(src['PIX'][sam_m, 1]))
else:
    cx, cy = Ws//2, Hs//2
half_w, half_h = 230, 160
x0, x1 = max(0, cx-half_w), min(Ws, cx+half_w)
y0, y1 = max(0, cy-half_h), min(Hs, cy+half_h)
ax[1].imshow(img); ax[1].set_xlim(x0, x1); ax[1].set_ylim(y1, y0); ax[1].axis('off')
for kind, col in [('da3_structure', '#ffb000'), ('sam3_contour', '#00e5ff')]:
    m = (src['SRC_KIND'] == kind) & in_img
    ax[1].scatter(src['PIX'][m,0], src['PIX'][m,1], s=16, c=col, edgecolors='black', linewidths=.3)
    inside = np.where(m & (src['PIX'][:,0] > x0+5) & (src['PIX'][:,0] < x1-5) &
                     (src['PIX'][:,1] > y0+5) & (src['PIX'][:,1] < y1-5))[0]
    for i in inside[::max(1, len(inside)//18)]:
        ax[1].text(src['PIX'][i,0]+3, src['PIX'][i,1]-3, str(src['T'][i])+':'+str(src['KIND'][i])[:1],
                   fontsize=6, color=col if kind=='sam3_contour' else '#d08000', clip_on=True)
ax[1].set_title('zoom: labels = type(B/C/P):kind(T/C/E/M)')

# target edge points on depth-camera plane
raw_ok = raw > 0
ys, xs = np.nonzero(raw_ok)
sel_bg = np.random.RandomState(0).choice(len(ys), min(3000, len(ys)), replace=False)
uv_bg = np.stack([xs[sel_bg], ys[sel_bg]], 1)
ax[2].scatter(uv_bg[:,0], uv_bg[:,1], s=1.5, c='#bbbbbb', alpha=.7, label='target raw valid px (%d)' % len(uv_bg))
for typ, col in [('B', '#1f77b4'), ('C', '#d62728'), ('P', '#2ca02c')]:
    m = tgt['T'] == typ
    ax[2].scatter(tgt['PIX'][m,0], tgt['PIX'][m,1], s=9, c=col, edgecolors='black', linewidths=.2,
                  label='target %s (%d)' % (typ, m.sum()))
ax[2].set_xlim(0, Wt); ax[2].set_ylim(Ht, 0); ax[2].set_aspect('equal')
ax[2].legend(loc='upper right', fontsize=8); ax[2].axis('off')
ax[2].set_title('target edge-point sampling projected to depth camera plane')
plt.tight_layout(); _show(fig)

print('=== source sampling attributes ===')
print('n_points=%d  (da3=%d, sam3=%d) | rel=%s' % (len(src['P']), s_info['n_points_da3'], s_info['n_points_sam3'], s_info['rel_counts']))
print('type:', dict(Counter(src['T'])), '| kind:', dict(Counter(src['KIND'])))
print('SAM3 prompt:', dict(Counter(src['SAM3_PROMPT'])))
print('=== target sampling attributes ===')
print('n_points=%d | type: %s | kind: %s' % (len(tgt['P']), dict(Counter(tgt['T'])), dict(Counter(tgt['KIND']))))

# plotly 3D point cloud: target raw_recon valid pixels (in native depth camera frame)
ys2, xs2 = np.nonzero(D_rec > 0)
if len(ys2) > 4000:
    pick = np.random.RandomState(1).choice(len(ys2), 4000, replace=False); ys2, xs2 = ys2[pick], xs2[pick]
z2 = D_rec[ys2, xs2]
P3 = np.stack([(xs2 - Kt[0,2])/Kt[0,0]*z2, (ys2 - Kt[1,2])/Kt[1,1]*z2, z2], 1)
fig3 = go.Figure(go.Scatter3d(x=P3[:,0], y=P3[:,1], z=P3[:,2], mode='markers',
                              marker=dict(size=1.8, color=P3[:,2], colorscale='Turbo', colorbar=dict(title='z (m)'))))
fig3.update_layout(height=520, width=760, margin=dict(l=0,r=0,t=30,b=0),
                   title='target raw_recon-derived reconstructed point cloud in depth camera frame (plotly 3D)')
display(fig3)'''))

    # Stage 3 matching/hypotheses
    cells.append(cell(md=r'''## ③ 边点对几何描述子 → 投票 → 3 点相似变换 RANSAC → 精化

- 有向边点对 (p,q)，d=|x_q-x_p|，e=(x_q-x_p)/d：
  `base=[2.25·log d, |u_p·e|, |u_q·e|, |u_p·u_q|]`；
  `full=base+[|n_p·e|, |n_q·e|, |n_p·n_q|, |n_p·u_q|, |n_q·u_p|]`（abs 消除法向符号/两侧交换歧义）。
- **双 bank**：base 几何 bank 包含全部目标点对（支持缺失法向点）；full 法向 bank 仅含双端有法向的点对 × 侧法向组合。
- 目标 bank KD-tree 检索（topk_raw=120，按 unique target pair 去重，full 40/base 20 进入投票），
  同 group 同一物理四元组只投一票，权重 1/unique_rank，绝对描述子距离阈值拒绝。
- top-800 得票对应 → 按 vote²+均匀混合采样三点对应 → 三角形非共线/相对面积/三边尺度一致性检查 →
  批量 Umeyama 相似变换（scale∈[0.8,1.25]）→ 一对一 quick score（dist≤0.16m, tangent≤25°, type compat）→
  去重并精化（1-1 贪心匹配 + 真实点估计尺度/平移 + 独立无向方向 Procrustes 项）。
- 统一预算：`proposal_budget=8000` 个 quick-score 变换；seed=0。'''))

    cells.append(cell(code=r'''# top hypotheses from deterministic match_clouds recomputation
hyps = mres['hypotheses']
# sealed hypothesis logs have gate scores in the same order (deterministic seed/config)
hyp_logs = rec['hypotheses']
print('match stats:', {k: mres['stats'].get(k) for k in
      ['n_src','n_tgt','n_bank_base','n_bank_full','n_queries_base','n_queries_full',
       'n_pair_matches','n_votes','n_corr','n_triples','n_2pt_pairs','n_quick_scored',
       'n_candidates','n_refined','time_total_s']})
rows = []
for i, h in enumerate(hyps[:12]):
    R = h['R']
    rre = np.degrees(np.arccos(np.clip((np.trace(Rg.T @ R) - 1)/2, -1, 1)))
    rte = np.linalg.norm(tg - h['t'])
    log = hyp_logs[i] if i < len(hyp_logs) else {}
    rows.append((i, h['n_pairs'], h['median_d'], h['mean_dir_deg'], h.get('quick_score', -1),
                 log.get('gate_score', float('nan')), log.get('gate_pass', False), rre, rte, h['s']))
print('%3s %6s %7s %7s %7s %8s %7s %9s %8s %7s' % (
    'rk','inl','med_d','dir°','quick','gate','pass','RRE°[GT]','RTE[GT]','scale'))
for r in rows:
    print('%3d %6d %7.3f %7.1f %7d %8.3f %7s %9.2f %8.3f %7.3f' % (
        r[0], r[1], r[2], r[3], r[4], r[5], str(r[6]), r[7], r[8], r[9]))
print('selected accepted rank in hyps:',
      [i for i,h in enumerate(hyps) if np.allclose(h['T'], T_pred, atol=1e-6)][:3],
      '| sealed n_pairs=', sel['n_pairs'])

# 3D alignment view (plotly): target edge points vs source edge points after accepted pose
fig_al = go.Figure()
fig_al.add_trace(go.Scatter3d(x=tgt['P'][:,0], y=tgt['P'][:,1], z=tgt['P'][:,2], mode='markers',
    marker=dict(size=2.0, color='#1f77b4', opacity=.65), name='target raw_recon edge points'))
Ps_al = src['P'] @ np.asarray(sel['T'])[:3,:3].T + np.asarray(sel['T'])[:3,3]
fig_al.add_trace(go.Scatter3d(x=Ps_al[:,0], y=Ps_al[:,1], z=Ps_al[:,2], mode='markers',
    marker=dict(size=2.0, color='#ff7f0e', opacity=.65), name='source edge points transformed by accepted pose'))
fig_al.update_layout(height=540, width=860, margin=dict(l=0,r=0,t=30,b=0),
    title='3D edge-point clouds after accepted similarity pose (target camera frame)')
display(fig_al)'''))

    # Stage 4 correspondences figure (key requirement)
    cells.append(cell(md=r'''## ④ 接受位姿的冻结边点对应关系（左=源 RGB 平面，右=目标点云投影到深度相机平面）

按项目可视化规范：左边是源图像（RGB 相机平面），右边是目标点云（**恒等投影到目标深度相机平面**），
用不同颜色的线连接对应像素/点。颜色 = 源边点类型（B 蓝 / C 红 / P 绿），便于看出哪类结构边在贡献对应；点旁标签 `type/kind首字母`（B/C/P；T=corner junction, C=corner, E=endpoint, M=mid）。
`[GT]` 只用于离线判断真/假并分行展示：
- 上排：GT 位置误差≤0.15m 的对应（全部画出细线，另加粗均匀抽取 10 条便于观察）；
- 下排：其余位置误差>0.15m 的假对应（红线），用于暴露误差来源。'''))

    cells.append(cell(code=r'''corrs = sel['correspondences']
# offline GT diagnostics for coloring only
diag = []
for c in corrs:
    xs = np.asarray(c['xs'], float); xt = np.asarray(c['xt'], float)
    ds = np.asarray(c['dir_s'], float); dt = np.asarray(c['dir_t'], float)
    pe = float(np.linalg.norm(Rg @ xs + tg - xt))
    de = float(np.degrees(np.arccos(np.clip(abs((Rg @ (ds/np.linalg.norm(ds))) @ (dt/np.linalg.norm(dt))), 0, 1))))
    diag.append((pe, de, pe <= 0.15, pe <= 0.15 and de <= 15.0))
n_pos = sum(int(d[2]) for d in diag); n_true = sum(int(d[3]) for d in diag)
print('frozen correspondences=%d | unique=%d | [GT] pos<=0.15m: %d/%d (IR=%.3f) | pos+dir<=15deg: %d/%d (IR_dir=%.3f)' % (
    len(corrs), len({(tuple(np.round(c['xs'],4)), tuple(np.round(c['xt'],4))) for c in corrs}),
    n_pos, len(corrs), n_pos/max(len(corrs),1), n_true, len(corrs), n_true/max(len(corrs),1)))

# background target point cloud projected to depth camera plane (reconstructed D_rec, subsampled)
ys, xs = np.nonzero(D_rec > 0)
pick = np.random.RandomState(0).choice(len(ys), min(4000, len(ys)), replace=False)
uv_bg = np.stack([xs[pick], ys[pick]], 1)

type_col = {'B': '#1f77b4', 'C': '#e6194b', 'P': '#2ca02c'}
fig, axes = plt.subplots(2, 2, figsize=(20, 13))
for row_i, (title, cond) in enumerate([
    ('[GT] position-true correspondences (pos<=0.15m), color = source type (B blue/C red/P green)', lambda i: diag[i][2]),
    ('[GT] position-false correspondences (pos>0.15m), red = rejected by GT diagnostic', lambda i: not diag[i][2])]):
    axL, axR = axes[row_i]
    axL.imshow(img); axL.axis('off'); axR.axis('off')
    axL.set_title('source RGB plane: edge-point pixels', fontsize=11)
    axR.set_title('target depth-camera plane: raw valid point cloud + matched edge points', fontsize=11)
    axR.scatter(uv_bg[:,0], uv_bg[:,1], s=1.2, c='#cfcfcf', alpha=.8)
    axR.scatter(tgt['PIX'][:,0], tgt['PIX'][:,1], s=5, c='#888888', alpha=.3)
    axR.set_xlim(0, Wt); axR.set_ylim(Ht, 0); axR.set_aspect('equal')
    axL.set_xlim(0, Ws); axL.set_ylim(Hs, 0)
    idxs = [i for i in range(len(corrs)) if cond(i)]
    # draw all thin, then highlight up to 10 evenly spaced with thick line + labels
    hi = set([idxs[k] for k in np.linspace(0, len(idxs)-1, min(10, len(idxs))).astype(int)]) if idxs else set()
    for i in idxs:
        c = corrs[i]
        if diag[i][2]:
            col = type_col.get(str(c['type_s']), '#000000')
        else:
            col = '#d62728'
        lw = 1.9 if i in hi else 0.65
        al = 0.95 if i in hi else 0.35
        ps = c['pix_s']; pt = c['pix_t']
        axL.plot(ps[0], ps[1], 'o', color=col, ms=4.5 if i in hi else 2.2, mec='black', mew=.3)
        axR.plot(pt[0], pt[1], 's', color=col, ms=5 if i in hi else 2.5, mec='black', mew=.3)
        fig.add_artist(ConnectionPatch(xyA=(ps[0], ps[1]), coordsA=axL.transData,
                                       xyB=(pt[0], pt[1]), coordsB=axR.transData,
                                       color=col, lw=lw, alpha=al))
        if i in hi:
            axL.text(ps[0]+5, ps[1]-5, '%s/%s' % (c['type_s'], str(c['kind_s'])[:1]),
                     fontsize=7, color=col)
            axR.text(pt[0]+5, pt[1]-4, '%s/%s' % (c['type_t'], str(c['kind_t'])[:1]),
                     fontsize=7, color=col)
    axL.set_title('%s  (%d lines)' % (title, len(idxs)), fontsize=10)
# legend for type colors on top-left
from matplotlib.lines import Line2D
handles = [Line2D([0],[0], color=type_col[k], lw=2, label='source %s -> target' % k) for k in 'BCP']
axes[0,0].legend(handles=handles, loc='lower right', fontsize=9)
plt.tight_layout(); _show(fig)

# residual histogram: [GT] position error vs direction residual (offline diagnosis)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
pes = np.array([d[0] for d in diag]); des = np.array([d[1] for d in diag])
ax[0].hist(pes, bins=30, color='#4c72b0'); ax[0].axvline(0.15, color='r', ls='--', label='0.15 m')
ax[0].set_xlabel('GT 3D position error (m)'); ax[0].set_title('edge-point correspondence position error [GT]'); ax[0].legend()
ax[1].hist(des, bins=30, color='#dd8452'); ax[1].axvline(15, color='r', ls='--', label='15 deg')
ax[1].set_xlabel('undirected tangent residual (deg)'); ax[1].set_title('edge-point tangent residual [GT]'); ax[1].legend()
plt.tight_layout(); _show(fig)'''))

    # Stage 5 gate and reprojection
    cells.append(cell(md=r'''## ⑤ 独立 G0 验收门控与位姿回投

独立观测 witness 只用 **raw_holdout（proposal 未见的 50% raw 深度）** + 固定 target skeleton +
源 mask 物体边界 3D 点；门控 `G0_obs_full`（P0 冻结阈值）+ 显式 edge support≥8。'''))

    cells.append(cell(code=r'''obs = sel['obs']
obs_cfg = AC.OBS_CFG
print('accepted selection: gate_score=%.4f  pass=%s  support=%d  reasons=%s' % (
    sel['gate_score'], sel['gate_pass'], sel['n_pairs'], sel['reasons']))
vals = [('visible_frac', obs.get('visible_frac',0), obs_cfg.get('min_visible_frac')),
        ('nn15', obs.get('nn15',0), obs_cfg.get('nn15_min')),
        ('geom_support', obs.get('geom_support',0), obs_cfg.get('geom_min')),
        ('raw_wide', obs.get('raw_wide',0), obs_cfg.get('raw_wide_min')),
        ('rev_wide', obs.get('rev_wide',0), obs_cfg.get('rev_wide_min')),
        ('rev_strict', obs.get('rev_strict',0), None)]
print('gate components (value vs frozen threshold):',
      [(n, round(float(v),3), th) for n,v,th in vals])
fig, ax = plt.subplots(figsize=(9, 3.8))
names = [v[0] for v in vals]; x = np.arange(len(names))
ax.bar(x, [round(float(v[1]),3) for v in vals], color='#4c72b0', label='observed')
for i,(n,v,th) in enumerate(vals):
    if th is not None:
        ax.plot([i-.4, i+.4], [th, th], 'r--', lw=1.5)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20); ax.set_ylim(0, 1.05)
ax.set_title('independent G0 gate components (red dashed = frozen threshold; nn_med=%.3f <= %.2f)' % (
    obs.get('nn_med', 99), obs_cfg.get('nn_med_max', -1)))
ax.legend(loc='upper right'); ax.grid(alpha=.25)
plt.tight_layout(); _show(fig)

# pose reprojection overlay on target reconstructed depth (stage ④ style): green=solved pose, red=target raw_recon edges
Ps = src['P'] @ T_pred[:3,:3].T + T_pred[:3,3]
uvs = Ps @ Kt.T; u = uvs[:,0]/np.maximum(uvs[:,2], 1e-9); v = uvs[:,1]/np.maximum(uvs[:,2], 1e-9)
inview = (Ps[:,2] > 0.2) & (u >= 0) & (u < Wt-1) & (v >= 0) & (v < Ht-1)
fig, ax = plt.subplots(1, 2, figsize=(17, 6))
base_img = cv2.cvtColor((np.clip(D_rec, 0, 5)/5*255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
ax[0].imshow(base_img)
# target edge points in red
ax[0].scatter(tgt['PIX'][:,0], tgt['PIX'][:,1], s=6, c='#ff3355', label='target raw_recon edge points', alpha=.8)
ax[0].scatter(u[inview], v[inview], s=6, c='#00d26a', label='source edge points under accepted pose', alpha=.8)
ax[0].set_xlim(0, Wt); ax[0].set_ylim(Ht, 0); ax[0].set_aspect('equal'); ax[0].legend(loc='upper right', fontsize=8)
ax[0].set_title('accepted pose projection onto target depth camera plane [GT RRE %.2f°/RTE %.3fm]' % (m_pair['rre'], m_pair['rte']))
ax[0].axis('off')
# right: depth plane scatter colored by depth
sc = ax[1].scatter(tgt['PIX'][:,0], tgt['PIX'][:,1], c=tgt['P'][:,2], s=8, cmap='turbo')
ax[1].set_xlim(0, Wt); ax[1].set_ylim(Ht, 0); ax[1].set_aspect('equal'); ax[1].axis('off')
ax[1].set_title('target edge points colored by depth z (m)')
plt.tight_layout(); _show(fig)'''))

    # Stage 6 attribution/timing/status
    cells.append(cell(md=r'''## ⑥ 归因、耗时与阶段状态'''))
    cells.append(cell(code=r'''from collections import Counter
print('source attribution in accepted correspondences:',
      dict(Counter((str(c.get('src_kind_s','')), str(c.get('sam3_rel_s',''))) for c in corrs)))
print('type pairs (source->target):', dict(Counter((c['type_s'], c['type_t']) for c in corrs)))
print('neighborhood kind pairs:', dict(Counter((c['kind_s'], c['kind_t']) for c in corrs)))
print('source SAM3 prompts in correspondences:',
      dict(Counter(str(c.get('sam3_prompt_s','')) for c in corrs)))
t = rec['timings']
print('\ntiming breakdown (one pair, spawn worker):')
for k in ['input_load_time_s','base_time_s','source_structure_time_s','source_sampling_time_s',
          'target_sampling_time_s','witness_time_s','match_time_s','gate_eval_time_s','worker_total_time_s']:
    print('  %-28s %.3f s' % (k, t.get(k, float('nan'))))
print('\nper-pair metrics (GT offline):', {k: m_pair.get(k) for k in
      ['rre','rte','rr','ir','inliers','n_unique','ir_dir','ir_gt','in_gt','fmr_gt']})
print('gate version:', rec.get('gate_version'), '| sealed complete:', sealed.get('complete'),
      '| code_hash_ok at eval:', metrics.get('code_hash_ok'))'''))

    cells.append(cell(md=r'''### 阶段状态（本 pair：scene0661_00:18→19，EDGEPX_MAIN）

| 阶段 | 实际实现 | 本 pair 证据 |
|---|---|---|
| ① 输入成图 | 源 RGB/DA3/SAM3；目标 raw → raw_recon → 平面标签/C-P-B 边 | 已显示全部真实中间图（`raw_holdout` 未参与 proposal） |
| ② 源边点 | SAM3 轮廓 250 + 带 SAM3 关联的 DA3 结构补边 250（总预算 500） | 见属性计数与投影图 |
| ② 目标边点 | raw_recon C/P/B 边采样 500 点 | 见深度相机平面投影与 plotly 3D |
| ③ 匹配 | 边点对几何描述子 + base/full 双 bank + 去重投票 + 3 点相似 RANSAC（8000 quick-score）+ 精化 | 见 match stats 与 top hypotheses 表 |
| ④ 对应关系 | 左源 RGB 平面 ↔ 右目标深度相机平面，彩色线连接；75 条冻结对应（`[GT]` pos-true 65，IR=.867；pos+dir 47，IR_dir=.627） | 见 ④ 两行图与残差直方图 |
| ⑤ 门控/位姿 | 冻结 G0 obs gate + edge support≥8；accepted `RRE %.2f° / RTE %.3fm`，scale=%.3f，gate_score=%.3f | 见门控分量条与回投叠加图 |
| 归因 | 接受对应含 DA3 结构边/SAM3 轮廓与类型/邻域/SAM3 实例来源记录 | 见 ⑥ 统计 |

> 诚实说明：本 pair 是 dev24 中 accepted 成功的案例；test24 gap5 的多数 pair 目前仍召回不足，且冻结 G0 门控在 test24 存在错误接受。此处可视化用于解释**方法实际流程与中间量**，不代表全数据集结果。'''))

    nb = nbf.v4.new_notebook()
    nb['cells'] = cells
    nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                      'language_info': {'name': 'python'}}
    nbf.write(nb, str(NB_PATH))
    print('written', NB_PATH)


def make_static_summary():
    """Regenerate a compact static summary using the accepted correspondence view (GT coloring)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch
    import sys
    sys.path.insert(0, str(ROOT))
    from experiments.freereg_arch import data_io
    from experiments.freereg_edgepx import edge_points as EP, configs
    man = json.load(open(ROOT/'output/freereg_arch/manifests/scannet_dev24.json'))
    row = [r for r in man['pairs'] if r['pair_id'] == PAIR_ID][0]
    sealed = json.load(open(ROOT/'output/freereg_edgepx/formal/dev24_EDGEPX_MAIN.json'))
    rec = [r for r in sealed['records'] if r['pair_id'] == PAIR_ID][0]
    metrics = json.load(open(ROOT/'output/freereg_edgepx/formal/dev24_EDGEPX_MAIN_metrics.json'))
    m_pair = [r for r in metrics['selectors']['accepted']['pairs'] if r['pair_id'] == PAIR_ID][0]
    cfg = configs.CONFIGS['EDGEPX_MAIN']; ep_cfg, _ = configs.split_source_match_cfg(cfg)
    assets = data_io.load_pair_assets(row, view_ns='edgepx')
    src, _ = EP.build_source_cloud(assets, ep_cfg)
    tgt, _ = EP.build_target_cloud(assets, ep_cfg)
    sel = rec['selections']['accepted']
    T_gt = np.linalg.inv(np.loadtxt(row['target_pose'])) @ np.loadtxt(row['source_pose'])
    Rg, tg = T_gt[:3, :3], T_gt[:3, 3]
    img = assets['source_rgb']; Hs, Ws = img.shape[:2]
    raw = assets['raw']; Ht, Wt = raw.shape
    Kt = assets['Kt']
    corrs = sel['correspondences']
    diag = []
    for c in corrs:
        xs = np.asarray(c['xs'],float); xt = np.asarray(c['xt'],float)
        diag.append(float(np.linalg.norm(Rg@xs+tg-xt)) <= 0.15)
    type_col = {'B': '#1f77b4', 'C': '#e6194b', 'P': '#2ca02c'}
    D_rec = assets['base']['rec']['D_rec']
    ys, xs = np.nonzero(D_rec > 0)
    pick = np.random.RandomState(0).choice(len(ys), min(3000, len(ys)), replace=False)
    uv_bg = np.stack([xs[pick], ys[pick]], 1)
    fig, ax = plt.subplots(1, 2, figsize=(20, 7.2))
    ax[0].imshow(img); ax[1].scatter(uv_bg[:,0], uv_bg[:,1], s=2, c='#cccccc')
    ax[1].set_xlim(0, Wt); ax[1].set_ylim(Ht, 0); ax[1].set_aspect('equal')
    ax[0].axis('off'); ax[1].axis('off')
    ax[0].set_title('source RGB plane: accepted edge-point pixels')
    ax[1].set_title('target point cloud projected to depth camera plane (gray) + matched points')
    for i, c in enumerate(corrs):
        if not diag[i]: continue
        typ = str(c['type_s']); col = type_col.get(typ, '#444444')
        ps = c['pix_s']; pt = c['pix_t']
        ax[0].plot(ps[0], ps[1], 'o', color=col, ms=3.5)
        ax[1].plot(pt[0], pt[1], 's', color=col, ms=4)
        fig.add_artist(ConnectionPatch(xyA=(ps[0], ps[1]), coordsA=ax[0].transData,
                                       xyB=(pt[0], pt[1]), coordsB=ax[1].transData,
                                       color=col, lw=1.0, alpha=0.65))
    ax[0].plot([], [], 'o', color=type_col['B'], label='B')
    ax[0].plot([], [], 'o', color=type_col['C'], label='C')
    ax[0].plot([], [], 'o', color=type_col['P'], label='P')
    ax[0].legend(loc='upper right', fontsize=9, title='source type')
    fig.suptitle(f'EdgePX accepted pose | {PAIR_ID} | RRE={m_pair["rre"]:.2f}deg RTE={m_pair["rte"]:.3f}m | '
                 f'IR={m_pair["ir"]:.2f} ({m_pair["inliers"]}/{m_pair["n_unique"]}); GT-true lines colored by source type', fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150, bbox_inches='tight')
    print('saved', FIG_PATH)


if __name__ == '__main__':
    build()
    make_static_summary()
