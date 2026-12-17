"""Build & execute EdgePX v2 stage-by-stage notebook for one dev pair.

Follows pipeline_flow.ipynb style: actual intermediate quantities in order.
Shows dense depth (holes=+inf) + normal maps, exact sampled structural-change
keypoints S#/T#, image-side <-> cloud-side correspondences with connecting
lines, and dual-branch mutual adjustment before/after.
GT is used ONLY for offline diagnostic coloring/scoring, never in inference.
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB_PATH = ROOT / 'idea-stage/edgepx_pair_vis_v2.ipynb'
PAIR_ID = 'scene0642_02:28->29'


def md(x): return nbf.v4.new_markdown_cell(x)
def code(x): return nbf.v4.new_code_cell(x)

cells = []
cells.append(md(r'''# EdgePX v2 单 pair 流程可视化（稠密深度+法向图+结构变化关键点+双分支互助调整）

pair: `scene0642_02:28->29`（dev24）。按实际推理执行顺序展示中间量，参考 `idea-stage/pilots/pipeline_flow.ipynb`：

```
① 输入：源/目标稠密深度图（空洞=+inf，不补全）+ 法向图（moment normals）
② 稠密 B/C 结构边 + 结构变化关键点采样（不是沿边均匀撒点）
   源端：骨架端点/junction/RDP 转角/B-C 类型切换 + SAM3 轮廓 approxPolyDP 转角(>=45°)
   目标端：同规则结构变化关键点；空洞/无效处不生成 3D 点
③ 点对描述子 + 3 点相似 RANSAC + 精化 → 初始假设 → 独立 G0 门控 seed
④ 双分支互助调整：R→T 投影吸附目标结构事件 / T→R 投影回吸源结构事件
   闭环验证 + 两侧 1-1 + 稳健精化（互助对 + 一致性 anchor）→ G0 比较提交
⑤ 最终图像侧↔点云侧对应（左 RGB 平面，右目标点云投影到深度相机平面）
⑥ 3D 对齐（plotly）与指标/决策汇总
```

> 说明：[GT] 仅在本 notebook 末尾做离线真伪诊断/指标，方法推理不读取 GT。
> 输入披露：源/目标均使用数据集提供的稠密深度图（`<frame>.dense.depth.png`），空洞直接定义为 `+inf`；不使用 v1 的 raw_recon 重建深度做前端；源端 RGB+SAM3 提供关键结构语义/轮廓，稠密像素到源 RGB 像素用标定内参射线映射（不是简单分辨率缩放）。目标稠密文件是数据集已补全的稠密图；冻结 G0 门控的 raw_holdout 可能与补全输入有重叠，仅作固定验收选择器，独立性局限已披露。'''))

cells.append(code(r'''import os, sys, json, cv2
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, FancyArrowPatch
from IPython.display import display, Image, HTML
import plotly.graph_objects as go

root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))
ROOT = Path('/home/data/return/paper_exam/FreeReg')

from experiments.freereg_arch import data_io, state_clean as SC, acceptance as AC
from experiments.freereg_edgepx import dense_points as DP, pair_match as PM, mutual as MU
from experiments.freereg_edgepx.configs_dense import CONFIGS

def _show(fig):
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig)
    display(Image(data=buf.getvalue()))

def show_table(df, max_height=380):
    html = df.to_html(index=False, escape=True)
    display(HTML(f'<div style="max-height:{max_height}px;overflow:auto;border:1px solid #ccc;padding:4px">{html}</div>'))
    return None

PAIR_ID = 'scene0642_02:28->29'
man = json.load(open(ROOT / 'output/freereg_arch/manifests/scannet_dev24.json'))
row = [r for r in man['pairs'] if r['pair_id'] == PAIR_ID][0]
sealed = json.load(open(ROOT / 'output/freereg_edgepx/formal_v2/dev24_EDGEPX2_MAIN.json'))
rec = [r for r in sealed['records'] if r['pair_id'] == PAIR_ID][0]
metrics = json.load(open(ROOT / 'output/freereg_edgepx/formal_v2/dev24_EDGEPX2_MAIN_metrics.json'))
m_pair = [r for r in metrics['selectors']['accepted']['pairs'] if r['pair_id'] == PAIR_ID][0]
cfg = CONFIGS['EDGEPX2_MAIN']

# load inputs and build v2 dense keypoint clouds (same code path as runner)
assets = data_io.load_pair_assets(row, view_ns='edgepx2')
scene, src_id, tgt_id = row['scene'], row['src'], row['tgt']
Ds_inf, vs = DP.load_dense_depth(ROOT / 'data/scannet' / scene / 'query' / f'{src_id}.dense.depth.png')
Dt_inf, vt = DP.load_dense_depth(ROOT / 'data/scannet' / scene / 'query' / f'{tgt_id}.dense.depth.png')
K = assets['Kt']; Ks = assets['Ks']; Kd = K
instances = SC.select_instances(assets['meta'], assets['masks'])
src, s_info, smaps = DP.build_dense_source_cloud(assets, Ds_inf, instances, K, cfg['dense_cfg'])
tgt, t_info, tmaps = DP.build_dense_target_cloud(assets, Dt_inf, K, cfg['dense_cfg'])

# calibrated dense source pixel (Kd) -> source RGB pixel (Ks) ray mapping
def d2r_u(x):
    return float(Ks[0, 0] * ((float(x) - Kd[0, 2]) / Kd[0, 0]) + Ks[0, 2])
def d2r_v(y):
    return float(Ks[1, 1] * ((float(y) - Kd[1, 2]) / Kd[1, 1]) + Ks[1, 2])
def dense_to_rgb(ps):
    return np.array([d2r_u(ps[0]), d2r_v(ps[1])])
src_rgb_pix = np.stack([dense_to_rgb(p) for p in src['PIX']], 0) if len(src['PIX']) else np.zeros((0, 2))
tgt_pix = np.asarray(tgt['PIX'], float)

# independent witness + G0 gate (frozen)
obj = [x for x in instances if x['prompt'] in SC.SOURCE_OBJECTS]
P_src = SC.source_boundary_points(assets['meta'], assets['masks'], assets['Ds'], assets['Ks'],
                                  instances=obj, max_points=12000, per_mask_cap=2000)
witness = AC.prepare_witness(P_src, assets['raw_holdout'], assets['base']['edge_info']['skeleton'],
                             K, Ds=assets['Ds'], Ks=assets['Ks'])
def eval_gate(T):
    obs = AC.evaluate_pose_observation(T, witness, K)
    g = AC.evaluate_gate(obs, variant='full', cv=None, require_cv=False)
    return dict(pass_=bool(g['pass_']), score=float(g['score']), obs=obs, reasons=list(g['reasons']))
def gate_cb(T):
    g = eval_gate(T)
    return dict(pass_=g['pass_'], score=g['score'], obs=g['obs'], reasons=g['reasons'])

# initial matching + seed selection (accepted else top_gate)
mcfg = dict(cfg['match_cfg'])
mcfg.update(maxpts_s=len(src['P']), maxpts_t=len(tgt['P']),
            proposal_s=min(len(src['P']), int(mcfg.get('proposal_s', 180))),
            proposal_t=min(len(tgt['P']), int(mcfg.get('proposal_t', 140))))
mres = PM.match_clouds(src, tgt, mcfg)
eval_hyps = []
for hi, h in enumerate(mres['hypotheses'][:25]):
    g = eval_gate(h['T'])
    sup = int(h['n_pairs']) >= 8
    eval_hyps.append(dict(idx=hi, T=h['T'], h=h, gate=g, gate_pass=bool(g['pass_'] and sup),
                          score=g['score'], n_pairs=int(h['n_pairs']), reasons=g['reasons'] + ([] if sup else ['low_support'])))
passing = [e for e in eval_hyps if e['gate_pass']]
accepted0 = max(passing, key=lambda e: (e['score'], e['n_pairs'])) if passing else None
top_gate0 = max(eval_hyps, key=lambda e: (e['score'], e['n_pairs'])) if eval_hyps else None
seed = accepted0 if accepted0 is not None else top_gate0
T_seed = np.asarray(seed['T'], float)
seed_matches = seed['h']['matches']

# mutual optimization (same config/callback as runner)
src_side = MU.StructureSide(smaps, K, instances=instances, is_source=True,
                            cloud=src, use_events=True, dense_cfg=cfg['dense_cfg'])
tgt_side = MU.StructureSide(tmaps, K, instances=None, is_source=False,
                            cloud=tgt, use_events=True, dense_cfg=cfg['dense_cfg'])
mres_opt = MU.mutual_optimize(
    src, tgt, T_seed, smaps, tmaps, src_side, tgt_side, K, K,
    cfg=cfg['mutual_cfg'], eval_gate_fn=gate_cb, min_support=8,
    init_corrs=[dict(c) for c in seed_matches], init_accepted=bool(seed is accepted0))

# reproduce round 0 directly for detailed pairs/arrows
init_anchor = [dict(c) for c in seed_matches]
out0 = MU._mutual_round(src, tgt, T_seed, smaps, tmaps, src_side, tgt_side,
                        K, K, cfg['mutual_cfg'], anchor_corrs=init_anchor)
# round 1 state if round0 committed
cur_src, added_src0 = MU._updated_cloud(src, out0['pairs'], 'src_snap', cfg['mutual_cfg'].get('dedupe_px', 5.0))
cur_tgt, added_tgt0 = MU._updated_cloud(tgt, out0['pairs'], 'tgt_snap', cfg['mutual_cfg'].get('dedupe_px', 5.0))
src_side1 = MU.StructureSide(smaps, K, instances=instances, is_source=True,
                             cloud=cur_src, use_events=True, dense_cfg=cfg['dense_cfg'])
tgt_side1 = MU.StructureSide(tmaps, K, instances=None, is_source=False,
                             cloud=cur_tgt, use_events=True, dense_cfg=cfg['dense_cfg'])
out1 = None
if mres_opt['changed'] and len(mres_opt['log']) > 1 and mres_opt['log'][0].get('committed'):
    out1 = MU._mutual_round(cur_src, cur_tgt, out0['T'], smaps, tmaps, src_side1, tgt_side1,
                            K, K, cfg['mutual_cfg'], anchor_corrs=init_anchor)

# GT only for offline diagnostics
T_gt = np.linalg.inv(np.loadtxt(row['target_pose'])) @ np.loadtxt(row['source_pose'])
def gt_err(xs, xt):
    xs = np.asarray(xs, float); xt = np.asarray(xt, float)
    return float(np.linalg.norm(T_gt[:3, :3] @ xs + T_gt[:3, 3] - xt))

print('pair:', PAIR_ID)
print('source dense depth', Ds_inf.shape, 'valid %.4f' % vs.mean(), 'holes->+inf %.4f' % np.isinf(Ds_inf).mean())
print('target dense depth', Dt_inf.shape, 'valid %.4f' % vt.mean(), 'holes->+inf %.4f' % np.isinf(Dt_inf).mean())
print('source cloud:', s_info)
print('target cloud:', t_info)
print('initial hypotheses evaluated:', len(eval_hyps), '| gate pass:', len(passing),
      '| seed:', 'accepted0' if seed is accepted0 else 'top_gate0', '| seed gate %.4f' % seed['score'])
print('mutual result: changed=%s accepted=%s n_log=%d' % (mres_opt['changed'], mres_opt['accepted'], len(mres_opt['log'])))
print('sealed record accepted source:', (rec['selections']['accepted'] or {}).get('source'),
      '| n_corr:', len((rec['selections']['accepted'] or {}).get('correspondences', [])))'''))

cells.append(md(r'''## ① 输入：稠密深度图（空洞=+inf）+ 法向图

两侧都直接读取数据集提供的稠密深度图；无效/空洞像素深度定义为 `+inf` 并在所有几何/法向/边计算中被忽略，不做深度补全或平面重建。法向图由有效稠密深度平滑后计算 moment normals 并定向到相机，用于：B/C 结构边（法向折痕）、两侧法向/二面角属性、结构变化点类型与匹配描述子。'''))

cells.append(code(r'''# dense depth + normal map visualisation
fig, ax = plt.subplots(2, 3, figsize=(19, 9.0))
for row_i, (D, valid, N, name, Kx) in enumerate([
        (Ds_inf, vs, smaps['N'], 'source', K),
        (Dt_inf, vt, tmaps['N'], 'target', K)]):
    Dv = np.where(valid, D, np.nan)
    vmax = float(np.nanpercentile(Dv, 95)) if np.isfinite(Dv).any() else 5.0
    im = ax[row_i, 0].imshow(Dv, cmap='turbo', vmin=0, vmax=vmax)
    ax[row_i, 0].set_title(f'{name} dense depth (m)  valid={valid.mean():.3f}, holes=+inf={np.isinf(D).mean():.3f}')
    plt.colorbar(im, ax=ax[row_i, 0], fraction=0.035)
    # hole mask
    ax[row_i, 1].imshow(~valid, cmap='gray', vmin=0, vmax=1)
    ax[row_i, 1].set_title(f'{name} invalid/hole mask (white=hole -> +inf)')
    Nrgb = np.clip((N * 0.5 + 0.5), 0, 1)
    Nrgb[~valid] = 0.0
    ax[row_i, 2].imshow(Nrgb)
    ax[row_i, 2].set_title(f'{name} dense normal map (camera-oriented; RGB=0.5+0.5*n)')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); _show(fig)
# show a few normals sampled at keypoints attached to cloud
print('source keypoint normals sample (first 5 rows, side normals):')
for i in range(min(5, len(src['P']))):
    print(' S%d type=%s kind=%s side_normals=%s' % (i, src['T'][i], src['KIND'][i], np.round(src['NS'][i], 2).tolist()))'''))

cells.append(md(r'''## ② 稠密 B/C 结构边与结构变化关键点采样（非均匀沿边撒点）

- 稠密结构边：B = 逆深度 Canny 深度不连续；C = 法向折痕（win25 + sharp win9 理想直角折痕检测），剪枝后追踪骨架链。
- **只在结构变化处采样**：骨架端点、junction/T（crossing number）、链上 RDP 转角（eps=6 px，转角>=35°，注意是有向转角不取 abs）、所有持续 B/C 类型切换点；源端额外对 SAM3 轮廓 `approxPolyDP(eps=10 px)` 后只保留转角>=45° 的顶点（平滑直线段中段的近似顶点被丢弃，例如显示器下边缘平滑段不会产生多个采样点）。
- 空洞/无效深度处不借用邻域深度：`_pixel_ray_point` 严格返回 None；每个采样点的像素、3D 坐标、法向、类型、切向一致记录。'''))

cells.append(code(r'''# B/C dense structure edge maps
fig, ax = plt.subplots(1, 2, figsize=(15, 5.8))
for a, maps, name in [(ax[0], smaps, 'source'), (ax[1], tmaps, 'target')]:
    a.imshow(maps['D'], cmap='gray', vmin=0, vmax=np.percentile(maps['D'][maps['valid']], 95))
    ys, xs = np.nonzero(maps['skB']); a.scatter(xs, ys, s=1.0, c='#1f77ff', label='B skeleton (%d px)' % maps['skB'].sum())
    ys, xs = np.nonzero(maps['skC']); a.scatter(xs, ys, s=1.0, c='#ff3333', label='C skeleton (%d px)' % maps['skC'].sum())
    a.set_title(f'{name}: dense B/C structure skeleton')
    a.legend(loc='upper right', fontsize=8); a.axis('off')
plt.tight_layout(); _show(fig)

# Source keypoints on RGB image plane (all IDs shown)
img = assets['source_rgb']; Hs, Ws = img.shape[:2]
fig, ax = plt.subplots(figsize=(18, 13.0))
ax.imshow(img)
col = {'sam3_contour': '#00e5ff', 'dense_key': '#ffd400'}
for kind in ['dense_key', 'sam3_contour']:
    m = src['SRC_KIND'] == kind
    if m.any():
        ax.scatter(src_rgb_pix[m, 0], src_rgb_pix[m, 1], s=34 if kind == 'sam3_contour' else 22,
                   c=col[kind], edgecolors='black', linewidths=0.5, label=f'{kind} ({int(m.sum())})', zorder=4)
for i, (u, v) in enumerate(src_rgb_pix):
    ax.text(u + 5, v - 5, f'S{i}', fontsize=5.8, color='white',
            bbox=dict(boxstyle='round,pad=0.08', fc='black', ec='none', alpha=0.45), zorder=5)
ax.set_xlim(0, Ws); ax.set_ylim(Hs, 0); ax.axis('off')
ax.legend(loc='upper right', fontsize=10)
ax.set_title(f'source sampled structural-change keypoints ({len(src_rgb_pix)}; labels S#): cyan=SAM3 contour corners, yellow=dense structure events', fontsize=13)
plt.tight_layout(); _show(fig)

# source keypoints table (all)
df_src = pd.DataFrame({
    'id': [f'S{i}' for i in range(len(src['P']))],
    'type': [str(x) for x in src['T']],
    'kind': [str(x) for x in src['KIND']],
    'src_kind': [str(x) for x in src['SRC_KIND']],
    'sam3_prompt': [str(x) for x in src['SAM3_PROMPT']],
    'pix_dense_u': np.round(src['PIX'][:, 0], 1), 'pix_dense_v': np.round(src['PIX'][:, 1], 1),
    'pix_rgb_u': np.round(src_rgb_pix[:, 0], 1), 'pix_rgb_v': np.round(src_rgb_pix[:, 1], 1),
    'edge_id': [str(x) for x in src['E']],
})
print('source keypoint counts by type/source_kind:', Counter(zip([str(x) for x in src['T']], [str(x) for x in src['SRC_KIND']])))
show_table(df_src, max_height=300)

# zoom on dense source region (labels readable)
zs = (src_rgb_pix[:, 0] > 650) & (src_rgb_pix[:, 1] > 420)
if zs.sum() > 0:
    fig, ax = plt.subplots(figsize=(14, 11))
    ax.imshow(img); ax.set_xlim(650, Ws); ax.set_ylim(Hs, 420)
    for kind in ['dense_key', 'sam3_contour']:
        m = zs & (src['SRC_KIND'] == kind)
        if m.any(): ax.scatter(src_rgb_pix[m, 0], src_rgb_pix[m, 1], s=45, c=col[kind],
                               edgecolors='black', linewidths=0.6, label=kind, zorder=4)
    for i in np.nonzero(zs)[0]:
        u, v = src_rgb_pix[i]
        ax.text(u + 5, v - 5, f'S{i}', fontsize=7.5, color='white',
                bbox=dict(boxstyle='round,pad=0.08', fc='black', ec='none', alpha=0.55), zorder=5)
    ax.set_title(f'source keypoint zoom (right-bottom region, {int(zs.sum())} points) — IDs readable')
    ax.legend(loc='upper right'); ax.axis('off')
    plt.tight_layout(); _show(fig)'''))

cells.append(code(r'''# SAM3 contour simplification turn-angle check (smooth mid-edge vertices skipped)
fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
# choose a large selected instance to display contour vertices
inst_show = max(instances, key=lambda z: int(z['mask'].sum()))
raw_m = inst_show['mask'].astype(np.uint8)
m640 = cv2.resize(raw_m, (640, 480), interpolation=cv2.INTER_NEAREST)
cnts, _ = cv2.findContours(m640, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cnt = max(cnts, key=cv2.contourArea)
ap = cv2.approxPolyDP(cnt, float(DP.DENSE_CFG['sam3_poly_eps_px']), True).reshape(-1, 2)
turns = []
for j, (u, v) in enumerate(ap):
    prev = ap[(j - 1) % len(ap)]; nxt = ap[(j + 1) % len(ap)]
    v1 = np.array([u - prev[0], v - prev[1]], float); v2 = np.array([nxt[0] - u, nxt[1] - v], float)
    nm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    turns.append(float(np.degrees(np.arccos(np.clip(float(v1 @ v2) / nm, -1, 1)))) if nm > 1e-6 else 0.0)
turns = np.asarray(turns)
ax[0].imshow(img)
# draw contour on RGB via calibrated map
cnt_xy = cnt[:, 0, :].astype(float)
rgb_cnt = np.stack([Ks[0,0]*((cnt_xy[:,0]-Kd[0,2])/Kd[0,0])+Ks[0,2],
                    Ks[1,1]*((cnt_xy[:,1]-Kd[1,2])/Kd[1,1])+Ks[1,2]], 1)
ax[0].plot(rgb_cnt[:, 0], rgb_cnt[:, 1], '-', color='#00e5ff', lw=1.5, label='mask contour')
kept = turns >= DP.DENSE_CFG['sam3_min_turn_deg']
for j, (u, v) in enumerate(ap):
    r = dense_to_rgb([u, v])
    ax[0].plot(r[0], r[1], 'o' if kept[j] else 'x', ms=5.0 if kept[j] else 4.5,
               color='#00ff66' if kept[j] else '#ff4444')
    if kept[j]:
        ax[0].text(r[0] + 4, r[1] - 4, f'{turns[j]:.0f}°', fontsize=6, color='white',
                   bbox=dict(boxstyle='round,pad=0.08', fc='black', alpha=0.5))
ax[0].set_xlim(max(0, rgb_cnt[:,0].min()-40), min(Ws, rgb_cnt[:,0].max()+40))
ax[0].set_ylim(min(Hs, rgb_cnt[:,1].max()+40), max(0, rgb_cnt[:,1].min()-40))
ax[0].set_title(f'SAM3 contour approxPolyDP eps=10px, prompt={inst_show["prompt"]} ({inst_show["key"]}): green=kept turn>=45°, red x=skipped smooth vertex')
ax[0].legend(loc='upper right', fontsize=8); ax[0].axis('off')
ax[1].hist(turns, bins=np.arange(0, 185, 5), color='#4c78a8')
ax[1].axvline(DP.DENSE_CFG['sam3_min_turn_deg'], color='red', ls='--', label='min_turn=45°')
ax[1].set_xlabel('directed turn angle at simplified vertex (deg)'); ax[1].set_ylabel('# vertices')
ax[1].set_title(f'all simplified vertices across selected instances: turn angles')
ax[1].legend()
# bar counts kept vs skipped over all selected SAM3 instances
n_kept = 0; n_skip = 0
for ins in instances:
    mm = cv2.resize(ins['mask'].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: continue
    cc = max(cs, key=cv2.contourArea)
    if cv2.contourArea(cc) < 60: continue
    aa = cv2.approxPolyDP(cc, float(DP.DENSE_CFG['sam3_poly_eps_px']), True).reshape(-1, 2)
    for j, (u, v) in enumerate(aa):
        prev = aa[(j - 1) % len(aa)]; nxt = aa[(j + 1) % len(aa)]
        v1 = np.array([u - prev[0], v - prev[1]], float); v2 = np.array([nxt[0] - u, nxt[1] - v], float)
        nm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        tv = float(np.degrees(np.arccos(np.clip(float(v1 @ v2) / nm, -1, 1)))) if nm > 1e-6 else 0.0
        if tv >= DP.DENSE_CFG['sam3_min_turn_deg']: n_kept += 1
        else: n_skip += 1
ax[2].bar(['kept (turn>=45°)', 'skipped smooth'], [n_kept, n_skip], color=['#2ca02c', '#d62728'])
ax[2].set_title(f'selected SAM3 instances: vertices kept vs skipped\n(no uniform mid-edge sampling)')
for i, v in enumerate([n_kept, n_skip]):
    ax[2].text(i, v + 1, str(v), ha='center')
plt.tight_layout(); _show(fig)
print('SAM3 simplified vertices: kept', n_kept, 'skipped', n_skip)'''))

cells.append(code(r'''# Target keypoints on target dense point cloud projected to depth camera plane
Ht, Wt = Dt_inf.shape
ys_v, xs_v = np.nonzero(vt)
pick = np.random.RandomState(0).choice(len(ys_v), min(25000, len(ys_v)), replace=False)
fig, ax = plt.subplots(1, 2, figsize=(20, 8.2))
# left: point cloud projection colored by depth (scatter in depth camera plane)
sc = ax[0].scatter(xs_v[pick], ys_v[pick], c=Dt_inf[ys_v[pick], xs_v[pick]], s=1.0,
                   cmap='viridis', alpha=0.35)
plt.colorbar(sc, ax=ax[0], fraction=0.035, label='target dense depth (m)')
for typ, c in [('B', '#1f77ff'), ('C', '#ff2222'), ('P', '#22aa22')]:
    m = tgt['T'] == typ
    if m.any(): ax[0].scatter(tgt_pix[m, 0], tgt_pix[m, 1], c=c, s=48, marker='s', edgecolors='black', linewidths=0.5, label=f'T type {typ} ({int(m.sum())})')
ax[0].set_xlim(0, Wt); ax[0].set_ylim(Ht, 0); ax[0].set_aspect('equal')
ax[0].set_title(f'target keypoints on point cloud projected to depth camera plane ({len(tgt_pix)} labels T#)')
ax[0].legend(loc='upper right', fontsize=8)
for i, (u, v) in enumerate(tgt_pix):
    ax[0].text(u + 4, v - 4, f'T{i}', fontsize=5.8, color='white',
               bbox=dict(boxstyle='round,pad=0.08', fc='black', ec='none', alpha=0.45))
# right: dense depth image background with same keypoints for readability
im = ax[1].imshow(np.where(vt, Dt_inf, np.nan), cmap='turbo')
plt.colorbar(im, ax=ax[1], fraction=0.035)
for typ, c in [('B', '#1f77ff'), ('C', '#ff2222'), ('P', '#22aa22')]:
    m = tgt['T'] == typ
    if m.any(): ax[1].scatter(tgt_pix[m, 0], tgt_pix[m, 1], c=c, s=46, marker='s', edgecolors='black', linewidths=0.5)
ax[1].set_xlim(0, Wt); ax[1].set_ylim(Ht, 0)
ax[1].set_title('target sampled structural-change keypoints over dense depth map')
plt.tight_layout(); _show(fig)

df_tgt = pd.DataFrame({
    'id': [f'T{i}' for i in range(len(tgt['P']))],
    'type': [str(x) for x in tgt['T']],
    'kind': [str(x) for x in tgt['KIND']],
    'pix_t_u': np.round(tgt_pix[:, 0], 1), 'pix_t_v': np.round(tgt_pix[:, 1], 1),
    'x': np.round(tgt['P'][:, 0], 3), 'y': np.round(tgt['P'][:, 1], 3), 'z': np.round(tgt['P'][:, 2], 3),
    'edge_id': [str(x) for x in tgt['E']],
})
show_table(df_tgt, max_height=300)

# zoom on crowded target floor/right-bottom cluster with labels
zt = (tgt_pix[:, 0] > 250) & (tgt_pix[:, 1] > 280)
if zt.sum() > 0:
    fig, ax = plt.subplots(1, 2, figsize=(18, 8))
    ax[0].scatter(xs_v[pick], ys_v[pick], c=Dt_inf[ys_v[pick], xs_v[pick]], s=1.2,
                  cmap='viridis', alpha=0.4)
    for typ, c in [('B', '#1f77ff'), ('C', '#ff2222'), ('P', '#22aa22')]:
        m = zt & (tgt['T'] == typ)
        if m.any(): ax[0].scatter(tgt_pix[m, 0], tgt_pix[m, 1], c=c, s=50, marker='s',
                                  edgecolors='black', linewidths=0.5, label=f'T type {typ}')
    for i in np.nonzero(zt)[0]:
        u, v = tgt_pix[i]
        ax[0].text(u + 4, v - 4, f'T{i}', fontsize=7.0, color='white',
                   bbox=dict(boxstyle='round,pad=0.06', fc='black', ec='none', alpha=0.55))
    ax[0].set_xlim(250, 640); ax[0].set_ylim(480, 280); ax[0].set_aspect('equal')
    ax[0].set_title(f'target point-cloud projection zoom (right-bottom, {int(zt.sum())} points)')
    ax[0].legend(loc='upper right', fontsize=8)
    im = ax[1].imshow(np.where(vt, Dt_inf, np.nan), cmap='turbo')
    for typ, c in [('B', '#1f77ff'), ('C', '#ff2222'), ('P', '#22aa22')]:
        m = zt & (tgt['T'] == typ)
        if m.any(): ax[1].scatter(tgt_pix[m, 0], tgt_pix[m, 1], c=c, s=50, marker='s',
                                  edgecolors='black', linewidths=0.5)
    ax[1].set_xlim(250, 640); ax[1].set_ylim(480, 280)
    ax[1].set_title('same zoom over target dense depth map')
    plt.tight_layout(); _show(fig)'''))

cells.append(md(r'''## ③ 初始匹配假设与 seed（accepted else top_gate）

匹配在 3D 结构变化关键点上进行：点对几何描述子（旋转/尺度不变量 + abs 法向项）→ base/full 法向 KD-tree bank → 去重投票 → 3 点相似 RANSAC（proposal budget 12000）→ 1-1 精化；候选假设逐个计算独立 G0 观测门控 score（support>=8）。seed = 通过门控中的最高分（否则 top_gate）。

下面左图 = 源图像平面（RGB），右图 = 目标稠密点云投影到深度相机平面；彩色连线连接 seed 初始对应 S#↔T#。'''))

cells.append(code(r'''# helper: full-RGB correspondence conversion for local seed/round data
def convert_corr(c, adjusted=False):
    cc = dict(c)
    ps = list(c.get('pix_s', [0, 0])); pt = list(c.get('pix_t', [0, 0]))
    rgb = dense_to_rgb(ps)
    cc['pix_s'] = [float(rgb[0]), float(rgb[1])]
    cc['pix_s_dense'] = [float(ps[0]), float(ps[1])]
    cc['pix_t'] = [float(pt[0]), float(pt[1])]
    cc['adjusted'] = bool(adjusted)
    si = int(c.get('s_idx', -1)); ti = int(c.get('t_idx', -1))
    cc.setdefault('s_label', f'S{si}'); cc.setdefault('t_label', f'T{ti}')
    return cc

seed_corrs = [convert_corr(c, adjusted=False) for c in seed_matches]
# draw background target cloud projection
ys_t, xs_t = np.nonzero(vt)
pick_t = np.random.RandomState(1).choice(len(ys_t), min(15000, len(ys_t)), replace=False)
type_col = {'B': '#1f77b4', 'C': '#e6194b', 'P': '#2ca02c'}

def draw_corr_panel(corrs, title, tag_labels=True, line_alpha=0.55):
    fig, ax = plt.subplots(1, 2, figsize=(21, 8.4), gridspec_kw={'width_ratios': [1.35, 1.0]})
    ax[0].imshow(img)
    ax[1].scatter(xs_t[pick_t], ys_t[pick_t], s=1.2, c='#c8c8c8', alpha=0.6)
    ax[1].set_xlim(0, Wt); ax[1].set_ylim(Ht, 0); ax[1].set_aspect('equal')
    ax[0].set_title('source RGB plane (image-side keypoints)')
    ax[1].set_title('target point cloud projected to depth camera plane (cloud-side keypoints)')
    ax[0].axis('off'); ax[1].axis('off')
    for i, c in enumerate(corrs):
        ps = c['pix_s']; pt = c['pix_t']
        col = type_col.get(str(c.get('type_s', 'B')), '#444444')
        if c.get('s_new') or c.get('t_new'):
            col = '#ff8c00'
        ax[0].plot(ps[0], ps[1], 'o', color=col, ms=5.0, mec='black', mew=0.35, zorder=5)
        ax[1].plot(pt[0], pt[1], 's', color=col, ms=5.0, mec='black', mew=0.35, zorder=5)
        if tag_labels:
            ax[0].text(ps[0] + 4, ps[1] - 4, str(c.get('s_label', 'S?')), fontsize=5.6, color='white',
                       bbox=dict(boxstyle='round,pad=0.06', fc='black', ec='none', alpha=0.5), zorder=6)
            ax[1].text(pt[0] + 3, pt[1] - 3, str(c.get('t_label', 'T?')), fontsize=5.6, color='white',
                       bbox=dict(boxstyle='round,pad=0.06', fc='black', ec='none', alpha=0.5), zorder=6)
        fig.add_artist(ConnectionPatch(xyA=(ps[0], ps[1]), coordsA=ax[0].transData,
                                       xyB=(pt[0], pt[1]), coordsB=ax[1].transData,
                                       color=col, lw=0.9, alpha=line_alpha))
    ax[0].plot([], [], 'o', color=type_col['B'], label='B')
    ax[0].plot([], [], 'o', color=type_col['C'], label='C')
    ax[0].plot([], [], 'o', color=type_col['P'], label='P')
    ax[0].plot([], [], 'o', color='#ff8c00', label='mutual new/adjusted event')
    ax[0].legend(loc='upper right', fontsize=8)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout(); _show(fig)

n_seed_true = sum(gt_err(c['xs'], c['xt']) <= 0.15 for c in seed_corrs)
draw_corr_panel(seed_corrs,
    f'Initial seed correspondences | seed={("accepted0" if seed is accepted0 else "top_gate0")} | '
    f'seed gate score={seed["score"]:.3f} | {len(seed_corrs)} corrs | [GT offline] pos<=0.15m: {n_seed_true}/{len(seed_corrs)}')
rows = []
for c in seed_corrs:
    e = gt_err(c['xs'], c['xt'])
    rows.append(dict(s_label=c['s_label'], t_label=c['t_label'], type_s=c['type_s'], type_t=c['type_t'],
                     src_kind_s=c.get('src_kind_s', ''), sam3=c.get('sam3_prompt_s', ''),
                     dist_m=round(float(c.get('dist', 0)), 4), angle_deg=round(float(c.get('angle_deg', 0)), 2),
                     gt_err_m=round(e, 4), gt_true=bool(e <= 0.15)))
show_table(pd.DataFrame(rows), max_height=320)
print('seed matches:', len(seed_corrs), '| GT true:', n_seed_true, '| rate %.3f' % (n_seed_true / max(len(seed_corrs), 1)))'''))

cells.append(md(r'''## ④ 双分支互助调整关键结构采样（R→T 与 T→R 对称提出 + 闭环验证）

- **R→T**：把源端结构变化关键点按当前 T 投影到目标稠密平面，在 6 px 半径内吸附到最近类型兼容的目标结构事件（未截断事件集：端点/junction/RDP 转角/类型切换；若落在已有采样点 1.5px 内复用，否则作为新增事件点重新计算 3D/切向/法向）。
- **T→R**：把目标原始点（及 R→T 诱导点）按 T⁻¹ 投影回源平面，吸附到源结构事件（稠密事件 + SAM3 轮廓角点）。
- 双向独立提出候选后，做 `s→t` 与 `t→s` 往返闭环验证与两侧 1-1 去重；对切向一致性按正确坐标约定比较 `R·u_source` 与 `u_target`（≤30°），类型兼容；稳健拟合只用当前位姿下位置/方向一致的内点（≤0.12m, ≤25°），同时纳入未被替换且同样重验通过的初始 anchor 对应。
- 非退化提交：候选必须通过冻结 G0 门控且 gate score 不低于当前状态；拒绝则保留原状态；提交后的新增事件写入采样状态并进入下一轮。'''))

cells.append(code(r'''# visualize round-0 dual-branch adjustment: projections, arrows, snapped events, new IDs
def dense_uv_to_rgb_arr(uv):
    uv = np.asarray(uv, float)
    return np.stack([Ks[0,0]*((uv[:,0]-Kd[0,2])/Kd[0,0])+Ks[0,2],
                     Ks[1,1]*((uv[:,1]-Kd[1,2])/Kd[1,1])+Ks[1,2]], 1)

fig, ax = plt.subplots(1, 2, figsize=(22, 9.0), gridspec_kw={'width_ratios': [1.35, 1.0]})
ax[0].imshow(img)
ax[1].scatter(xs_t[pick_t], ys_t[pick_t], s=1.2, c='#c8c8c8', alpha=0.5)
ax[0].set_title('source RGB plane: dual-branch adjustment (T→R back-snap arrows)')
ax[1].set_title('target point-cloud plane: dual-branch adjustment (R→T snap arrows)')
ax[0].axis('off'); ax[1].axis('off')

# seed keypoints (small)
ax[0].scatter(src_rgb_pix[:, 0], src_rgb_pix[:, 1], s=10, c='#888888', alpha=0.45, label='seed sampled S#')
ax[1].scatter(tgt_pix[:, 0], tgt_pix[:, 1], s=10, c='#888888', alpha=0.45, label='seed sampled T#')

pairs0 = out0['pairs']
# projections
T0inv = np.linalg.inv(out0.get('T', T_seed)) if False else MU._invert_sim(T_seed)
for p in pairs0:
    ss = p['src_snap']; ts = p['tgt_snap']
    new_s = bool(p['s_new']); new_t = bool(p['t_new'])
    # source snap on RGB
    rs = dense_to_rgb(ss['uv'])
    rt = ts['uv']
    ax[0].plot(rs[0], rs[1], 'o' if not new_s else '*', color='#2ca02c' if not new_s else '#ff8c00',
               ms=6 if not new_s else 11, mec='black', mew=0.4, zorder=5)
    ax[1].plot(rt[0], rt[1], 's' if not new_t else '*', color='#1f77b4' if not new_t else '#ff8c00',
               ms=6 if not new_t else 11, mec='black', mew=0.4, zorder=5)
    ax[0].text(rs[0] + 4, rs[1] - 4, str(p['s_label']), fontsize=6.2, color='white',
               bbox=dict(boxstyle='round,pad=0.06', fc='black', ec='none', alpha=0.5), zorder=6)
    ax[1].text(rt[0] + 3, rt[1] - 3, str(p['t_label']), fontsize=6.2, color='white',
               bbox=dict(boxstyle='round,pad=0.06', fc='black', ec='none', alpha=0.5), zorder=6)
    # R->T arrow: project src_snap.x by T into target plane -> target snap
    Yt, ut, vt_, zt = MU._project_sim(ss['x'][None, :], T_seed, K)
    if zt[0] > 0.1 and np.isfinite(ut[0]):
        ax[1].plot(ut[0], vt_[0], 'x', color='#1f77b4', ms=5, alpha=0.7)
        ax[1].annotate('', xy=(rt[0], rt[1]), xytext=(ut[0], vt_[0]),
                       arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=1.0, alpha=0.8))
    # T->R arrow: project tgt_snap.x by T_inv into source plane -> src snap
    Xs, us, vs_, zs = MU._project_sim(ts['x'][None, :], T0inv, K)
    if zs[0] > 0.1 and np.isfinite(us[0]):
        rs_proj = dense_to_rgb([us[0], vs_[0]])
        ax[0].plot(rs_proj[0], rs_proj[1], 'x', color='#d62728', ms=5, alpha=0.7)
        ax[0].annotate('', xy=(rs[0], rs[1]), xytext=(rs_proj[0], rs_proj[1]),
                       arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.0, alpha=0.8))
# legend proxies
ax[1].plot([], [], 'x', color='#1f77b4', label='R→T projection (in target plane)')
ax[0].plot([], [], 'x', color='#d62728', label='T→R projection (in source plane)')
ax[0].plot([], [], 'o', color='#2ca02c', label='snapped existing event')
ax[0].plot([], [], '*', color='#ff8c00', ms=11, label='NEW induced event (S+/T+)')
ax[0].legend(loc='upper right', fontsize=8)
ax[1].legend(loc='upper right', fontsize=8)
ax[0].set_xlim(0, Ws); ax[0].set_ylim(Hs, 0)
ax[1].set_xlim(0, Wt); ax[1].set_ylim(Ht, 0); ax[1].set_aspect('equal')
fig.suptitle(f'Dual-branch mutual adjustment round0 | T_seed | mutual pairs={len(pairs0)} | '
             f'new source events={out0["info"].get("n_new_src",0)}, new target events={out0["info"].get("n_new_tgt",0)}', fontsize=13)
plt.tight_layout(); _show(fig)
print('round0 info:', out0['info'])
print('round0 fit_ok:', out0['info'].get('fit_ok'), '| inliers used:', out0['info'].get('n_inlier'),
      '| mutual snapped pairs:', len(pairs0), '| anchor kept:', out0['info'].get('n_anchor_kept'))'''))

cells.append(code(r'''# Mutual adjusted pairs table + gate/commit decisions (including round1 if any)
rows = []
for p in pairs0:
    ss = p['src_snap']; ts = p['tgt_snap']
    rows.append(dict(
        s_label=p['s_label'], t_label=p['t_label'], origin=p['origin'],
        s_new=bool(p['s_new']), t_new=bool(p['t_new']),
        type_s=ss['type'], type_t=ts['type'],
        snap_dist_t_px=round(float(p['d_t']), 2), snap_dist_s_px=round(float(p['d_s']), 2),
        angle_deg=round(float(p['angle']), 2),
        s_orig=p['s_orig_label'], t_orig=p['t_orig_label'],
        gt_err_m=round(gt_err(ss['x'], ts['x']), 4),
    ))
print('Mutual adjusted pairs (round0, 1-1 closed-loop):', len(rows))
show_table(pd.DataFrame(rows), max_height=360)

# Gate/decision log table
log_rows = []
for i, l in enumerate(mres_opt['log']):
    inf = l.get('info', {}) or {}
    log_rows.append(dict(
        round=l.get('round', i), committed=l.get('committed'),
        prev_gate=round(float(l.get('prev_score') or 0), 4),
        candidate_gate=round(float(l.get('gate_score') or 0), 4),
        gate_pass=l.get('gate_pass'),
        n_mutual_pairs=inf.get('n_mutual'), n_anchor_kept=inf.get('n_anchor_kept'),
        n_new_src_proposed=inf.get('n_new_src'), n_new_tgt_proposed=inf.get('n_new_tgt'),
        scale=round(float(inf.get('scale', 1.0)), 4),
        added_src_state=l.get('added_src_state'), added_tgt_state=l.get('added_tgt_state'),
        state_src_points=l.get('state_src_points'), state_tgt_points=l.get('state_tgt_points'),
        reasons=','.join(l.get('reasons') or []),
    ))
print('Mutation decision log (mres_opt):')
show_table(pd.DataFrame(log_rows), max_height=240)
print('Round0 reproduced same gates? out0 gate:', round(eval_gate(out0['T'])['score'], 4),
      '| seed gate:', round(eval_gate(T_seed)['score'], 4),
      '| out0 accepted gate:', round(eval_gate(out0['T'])['pass_'], 4))
if out1 is not None:
    print('Round1 state clouds points:', len(cur_src['P']), len(cur_tgt['P']),
          '| round1 pairs:', len(out1['pairs']), '| new:', out1['info'].get('n_new_src'), out1['info'].get('n_new_tgt'),
          '| gate:', round(eval_gate(out1['T'])['score'], 4))
    rows1 = []
    for p in out1['pairs']:
        ss = p['src_snap']; ts = p['tgt_snap']
        rows1.append(dict(s_label=p['s_label'], t_label=p['t_label'], origin=p['origin'],
                          s_new=bool(p['s_new']), t_new=bool(p['t_new']),
                          snap_t=round(float(p['d_t']),2), snap_s=round(float(p['d_s']),2),
                          angle_deg=round(float(p['angle']),2)))
    print('Round1 adjusted pairs:')
    show_table(pd.DataFrame(rows1), max_height=260)'''))

cells.append(md(r'''## ⑤ 最终 accepted 对应：图像侧关键结构点 ↔ 点云侧关键结构点

最终 accepted 位姿及对应来自 sealed results（已通过冻结 G0 门控并与当前代码哈希一致）。左图源 RGB 平面标注最终使用的 S#/S+ 点（含互助调整/新增事件），右图目标稠密点云投影到深度相机平面标注 T#/T+ 点；彩色连线连接最终 1-1 对应。橙色星号 = 互助阶段新增/吸附生成的事件点。'''))

cells.append(code(r'''sel_acc = rec['selections']['accepted']
final_corrs = sel_acc['correspondences'] if sel_acc is not None else []
n_final_true = sum(gt_err(c['xs'], c['xt']) <= 0.15 for c in final_corrs)
draw_corr_panel(final_corrs,
    f'FINAL accepted correspondences | source={sel_acc["source"] if sel_acc else None} | '
    f'{len(final_corrs)} corrs | gate score={sel_acc["gate_score"]:.3f} | '
    f'[GT offline] RRE={m_pair["rre"]:.2f}°, RTE={m_pair["rte"]:.3f}m, IR={m_pair["ir"]:.3f} ({n_final_true}/{len(final_corrs)})',
    tag_labels=True, line_alpha=0.6)
rows = []
for c in final_corrs:
    e = gt_err(c['xs'], c['xt'])
    rows.append(dict(
        s_label=c.get('s_label'), t_label=c.get('t_label'),
        origin=c.get('corr_origin', 'initial' if not c.get('adjusted') else 'mutual'),
        adjusted=c.get('adjusted'), kept_initial=c.get('kept_initial', False),
        s_new=c.get('s_new', False), t_new=c.get('t_new', False),
        type_s=c.get('type_s'), type_t=c.get('type_t'),
        src_kind_s=c.get('src_kind_s', ''), sam3_s=c.get('sam3_prompt_s', ''),
        dist_m=round(float(c.get('dist', 0)), 4),
        angle_deg=round(float(c.get('angle_deg', 0)), 2),
        snap_t=round(float(c.get('snap_dist_t', 0)), 2),
        snap_s=round(float(c.get('snap_dist_s', 0)), 2),
        gt_err_m=round(e, 4), gt_true=bool(e <= 0.15),
    ))
print('Final correspondences table:')
show_table(pd.DataFrame(rows), max_height=360)
print('Final correspondence origin counts:', Counter([r['origin'] for r in rows]))
print('Final correspondences GT true:', n_final_true, '/', len(final_corrs))'''))

cells.append(md(r'''## ⑥ 3D 对齐与全流程状态汇总（plotly 点云）

将最终 accepted 位姿变换到目标相机坐标系的源侧关键点（含互助吸附点）与目标点云关键点绘制 3D 图；连线为最终 accepted 对应。另给出本 pair 的决策与指标汇总（GT 只用于离线评分）。'''))

cells.append(code(r'''# 3D plotly: final accepted pose alignment
T_acc = np.asarray(sel_acc['T'], float)
fig3 = go.Figure()
# target dense point cloud background sample
ys_bg, xs_bg = np.nonzero(vt)
idx_bg = np.random.RandomState(2).choice(len(ys_bg), min(6000, len(ys_bg)), replace=False)
u_bg = xs_bg[idx_bg]; v_bg = ys_bg[idx_bg]; z_bg = Dt_inf[v_bg, u_bg]
x_bg = (u_bg - K[0,2]) / K[0,0] * z_bg
y_bg = (v_bg - K[1,2]) / K[1,1] * z_bg
fig3.add_trace(go.Scatter3d(x=x_bg, y=y_bg, z=z_bg, mode='markers',
                            marker=dict(size=1.5, color=z_bg, colorscale='Viridis', opacity=0.35),
                            name='target dense depth cloud (sample)'))
# final correspondence 3D endpoints
xs_all = np.stack([np.asarray(c['xs'], float) for c in final_corrs]) if final_corrs else np.zeros((0,3))
xt_all = np.stack([np.asarray(c['xt'], float) for c in final_corrs]) if final_corrs else np.zeros((0,3))
xs_aligned = xs_all @ T_acc[:3, :3].T + T_acc[:3, 3] if len(xs_all) else xs_all
fig3.add_trace(go.Scatter3d(x=xt_all[:,0], y=xt_all[:,1], z=xt_all[:,2], mode='markers',
                            marker=dict(size=5, color='royalblue', line=dict(color='black', width=0.5)),
                            name='target keypoints T#/T+'))
fig3.add_trace(go.Scatter3d(x=xs_aligned[:,0], y=xs_aligned[:,1], z=xs_aligned[:,2], mode='markers',
                            marker=dict(size=5, color='orange', symbol='diamond', line=dict(color='black', width=0.5)),
                            name='source keypoints S#/S+ transformed by accepted pose'))
for i in range(len(final_corrs)):
    fig3.add_trace(go.Scatter3d(x=[xs_aligned[i,0], xt_all[i,0]],
                                y=[xs_aligned[i,1], xt_all[i,1]],
                                z=[xs_aligned[i,2], xt_all[i,2]],
                                mode='lines', line=dict(color='rgba(80,80,80,0.55)', width=2),
                                showlegend=False))
fig3.update_layout(title=f'EdgePX v2 3D alignment | {PAIR_ID} | accepted source={sel_acc["source"]} | '
                         f'RRE={m_pair["rre"]:.2f}°, RTE={m_pair["rte"]:.3f}m',
                   scene=dict(xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)', aspectmode='data'),
                   height=650, margin=dict(l=0, r=0, t=40, b=0))
fig3.show()'''))

cells.append(code(r'''# Summary table for this pair + dev/test aggregates from sealed metrics
summary = pd.DataFrame([
    dict(item='pair', value=PAIR_ID),
    dict(item='source dense depth shape / holes(+inf)', value=f'{Ds_inf.shape} / {np.isinf(Ds_inf).mean():.3f}'),
    dict(item='target dense depth shape / holes(+inf)', value=f'{Dt_inf.shape} / {np.isinf(Dt_inf).mean():.3f}'),
    dict(item='source keypoints (SAM3 / dense)', value=f'{s_info["n_points"]} ({s_info["n_sam3"]} / {s_info["n_dense"]})'),
    dict(item='target keypoints', value=f'{t_info["n_points"]}'),
    dict(item='initial hypothesis gate pass / total eval (25 cap)', value=f'{len(passing)} / {len(eval_hyps)}'),
    dict(item='seed', value='accepted0' if seed is accepted0 else 'top_gate0'),
    dict(item='seed gate score', value=round(float(seed['score']), 4)),
    dict(item='mutual changed / accepted (runner)', value=f'{rec["mutual_summary"].get("changed")} / {rec["mutual_summary"].get("accepted")}'),
    dict(item='mutual committed rounds', value=sum(1 for l in rec['mutual_log'] if l.get('committed'))),
    dict(item='mutual new src/tgt events (committed rounds)', value=f'{rec["mutual_summary"].get("n_new_src")} / {rec["mutual_summary"].get("n_new_tgt")}'),
    dict(item='accepted source', value=sel_acc['source']),
    dict(item='accepted correspondences (mutual / anchor kept / other initial kept)',
         value=f'{sum(1 for c in final_corrs if c.get("corr_origin")=="mutual")} / {sum(1 for c in final_corrs if c.get("corr_origin")=="initial_kept" and c.get("adjusted")==False)} / {sum(1 for c in final_corrs if c.get("corr_origin")=="initial_kept" and c.get("kept_initial"))}'),
    dict(item='accepted gate score', value=round(float(sel_acc['gate_score']), 4)),
    dict(item='[GT] RRE / RTE', value=f'{m_pair["rre"]:.2f}° / {m_pair["rte"]:.3f}m'),
    dict(item='[GT] IR / IN / IR_gtd', value=f'{m_pair["ir"]:.3f} / {m_pair["inliers"]} / {m_pair["ir_gt"]:.3f}'),
    dict(item='pair total time (s)', value=round(float(rec.get('pair_total_time_s', 0)), 3)),
])
show_table(summary, max_height=520)
print('dev24 aggregate MAIN (sealed):')
agg = metrics['selectors']['accepted']
print(' accepted: nPose=%d wrongAcc=%s IR=%.3f IN=%.2f FMR=%.3f IR_dir=%.3f IR_gtd=%.3f RR=%.3f RRE=%.2f RTE=%.3f FPS=%.3f' % (
    agg['n_pose'], agg['n_wrong_accepted'], agg['IR'], agg['IN'], agg['FMR'], agg['IR_dir'], agg['IR_gt'],
    agg['RR'], agg['RRE_mean'], agg['RTE_mean'], agg['FPS']))
print(' test24 was also evaluated with the same frozen code/config; see output/freereg_edgepx/formal_v2/test24_*_metrics.json.')'''))

cells.append(md(r'''## ⑦ 本阶段结论与局限（如实记录）

- v2 前端按用户要求改为稠密深度图（空洞=+inf，不补全）+ 法向图；结构变化关键点只在端点/junction/RDP 转角/类型切换/SAM3 简化轮廓转角(≥45°)处采样，平滑直边中段不再撒点（第②节图直接验证）。
- 双分支互助调整实现了对称 R→T/T→R 候选、往返闭环验证、两侧 1-1、正确切向约定、稳健内点拟合（互助对 + 重验 anchor）、提交采样状态进入下一轮、以及非退化 G0 提交；第④节展示实际投影/吸附移动和新增 S+/T+ 事件。
- 本 pair 的 accepted 来自 mutual 提交，accepted 对应为 1-1 且 GT 位置精度 IR=0.973（36/37）。
- 已知局限/诚实披露：
  1. test24（gap5，身份基线 RR=0.083）上当前方法 top_gate/accepted 仍接近身份基线（accepted RR=0.042，test24 不是完全盲测），大视角差下结构变化点匹配仍需加强；dev24 相邻帧较好（accepted RR=0.375，top_gate RR=0.875）。
  2. 门控 G0 的 raw_holdout 与数据集稠密深度补全输入可能存在重叠，不能宣称完全独立 holdout；所有结果按冻结门控口径报告，top_gate 另列。
  3. 源/目标均使用数据集提供的稠密深度图（按用户要求）；这改变了原始纯 RGB→depth 的源输入协议，需在后续正式实验中明确口径并保留公平对照。
  4. 遗留可改进：junction 多入射边方向集合的显式建模、互助提交与位姿误差下降不完全等价（gate 分数只是验收选择器）、FPS 约 0.12-0.14 pairs/s，需优化源/目标骨架与法向图计算耗时。'''))

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, str(NB_PATH))
print('written', NB_PATH, 'cells', len(cells))
