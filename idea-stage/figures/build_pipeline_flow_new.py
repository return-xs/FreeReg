"""Redraw idea-stage/pilots/pipeline_flow.ipynb for the approved coarse-pose pipeline:
GPT+SAM3+DA3 image side vs pipeline_flow-style native cloud side; automatic
matching + geometric validation; NO GT/manual annotations in inference.
"""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB_PATH = ROOT / 'idea-stage/pilots/pipeline_flow.ipynb'
PAIR_ID = 'scene0642_02:0->1'

def md(x): return nbf.v4.new_markdown_cell(x)
def code(x): return nbf.v4.new_code_cell(x)

cells = []
cells.append(md(r'''# Coarse-pose pipeline flow (new approved flow, 2026-12-16)

Pair: `scene0642_02:0->1` (dev24). Follows the approved flow:
```
① Image side (NO dense depth): RGB + DA3 predicted depth
   GPT vision open prompt list -> SAM3 key-structure masks (dedup)
   -> object contour B candidates / wall-floor boundary C candidates / major vertices J
   -> DA3 25px normals + depth-jump + dihedral validate B/C/P + strict valid DA3 3D lift
② Point-cloud side: target dense depth (holes=+inf) native structure
   25px normals + inverse-depth B edges + normal-discontinuity C skeleton
   + skeleton nodes/grid sampling + RANSAC 3D plane intersections
③ Automatic cross-modal matching
   pair geometric descriptor (base/full normal banks) -> votes ->
   3-point similarity RANSAC (scale 0.82-1.18) -> refinement -> top-40 hypotheses
④ No-GT geometric validation & selection
   forward DA3 dense sample -> target dense depth
   reverse target dense cloud -> source DA3 depth
   + edge alignment (source cloud->target skeleton; target cloud->SAM3 boundary)
   composite score + support ranking -> accepted coarse pose or abstain
⑤ Outputs: pose T (source/image camera -> target camera), correspondences S#<->T#,
   offline GT evaluation metrics (IR/IN/FMR/RR/RRE/RTE/FPS); GT is ONLY used in
   this notebook for offline diagnostics/coloring, never in inference.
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
from matplotlib.lines import Line2D
from IPython.display import display, Image, HTML
import plotly.graph_objects as go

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
    buf = BytesIO(); fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig); display(Image(data=buf.getvalue()))

def show_table(df, max_height=320):
    display(HTML(f'<div style="max-height:{max_height}px;overflow:auto;border:1px solid #ccc;padding:4px">{df.to_html(index=False, escape=True)}</div>'))

PAIR_ID = 'scene0642_02:0->1'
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
T_acc = np.asarray(sel['T'], float)
mask_meta = json.load(open(ROOT / f'output/freereg_coarsepose/sam3/{scene}/{src_id}/sam3_meta.json'))
masks_raw = np.load(ROOT / f'output/freereg_coarsepose/sam3/{scene}/{src_id}/sam3_masks.npz')['masks']
instances = IS.select_instances(masks_raw, mask_meta, cfg['image_cfg'])

# GT only offline diagnostics
T_gt = np.linalg.inv(np.loadtxt(row['target_pose'])) @ np.loadtxt(row['source_pose'])
def gt_err(xs, xt):
    xs = np.asarray(xs, float); xt = np.asarray(xt, float)
    return float(np.linalg.norm(T_gt[:3, :3] @ xs + T_gt[:3, 3] - xt))
def pose_err(T, Tgt):
    T = np.asarray(T, float); s = np.linalg.det(T[:3, :3]) ** (1 / 3); R = T[:3, :3] / max(s, 1e-9)
    rre = np.degrees(np.arccos(np.clip((np.trace(Tgt[:3, :3].T @ R) - 1) / 2, -1, 1)))
    rte = np.linalg.norm(Tgt[:3, 3] - T[:3, 3])
    return float(rre), float(rte)

print('pair:', PAIR_ID)
print('image side input: RGB', assets['source_rgb'].shape, '+ DA3 depth', assets['Ds'].shape, '| NO dense depth')
print('point-cloud side input: target dense depth', Dt_inf.shape, 'valid %.3f' % vt.mean(), 'holes=+inf %.3f' % np.isinf(Dt_inf).mean())
print('GPT prompts:', mask_meta.get('prompts'), '| gpt_fallback:', mask_meta.get('gpt_fallback'), '| gpt_model:', mask_meta.get('gpt_model'))
print('SAM3 kept masks:', mask_meta.get('n'), '| selected masks:', len(instances))
print('source cloud:', s_info)
print('target cloud:', t_info)
print('accepted source:', sel['source'], '| n_corr:', len(sel['correspondences']), '| val score %.3f' % sel['gate_score'])
print('accepted [GT offline]: RRE %.2f deg, RTE %.3f m, IR %.3f, IR_gtd %.3f' % (
    m_pair['rre'], m_pair['rte'], m_pair['ir'], m_pair['ir_gt']))'''))

cells.append(md(r'''## ① 图像侧成图：RGB + DA3 预测深度 + GPT 提示词 + SAM3 mask

- 逐帧调用 GPT 视觉模型（`llm.py + openai.sh`，`gpt-6-astra`）问“图中有哪些关键结构边缘”，得到该帧开放提示词表（不是写死词表）。
- 用该词表跑本地 SAM3，按 IoU/包含率 > 0.6 去重、过滤小面积；物体 mask 外轮廓作 B 候选，wall/floor 区域 mask 边界作 C 候选，`approxPolyDP(eps=max(3px, 0.025*周长))` 主顶点作角点 J。
- 图像侧只用 DA3 预测深度计算 25px 法向、深度跳变、二面角，验证 B/C/P 并严格在有效 DA3 像素上反投影 3D；不使用任何图像侧稠密深度。'''))

cells.append(code(r'''img = assets['source_rgb']; H, W = img.shape[:2]
Ds = np.asarray(assets['Ds'], np.float32); vs = np.isfinite(Ds) & (Ds > 0.1)
fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
ax[0].imshow(img); ax[0].set_title('source RGB (1296x968)')
im1 = ax[1].imshow(np.where(vs, Ds, np.nan), cmap='turbo', vmin=0, vmax=np.nanpercentile(Ds[vs], 95))
plt.colorbar(im1, ax=ax[1], fraction=0.035); ax[1].set_title('DA3 predicted depth (m) [image side only]')
Nrgb = np.clip(smaps['N'] * 0.5 + 0.5, 0, 1); Nrgb[~vs] = 0
ax[2].imshow(Nrgb); ax[2].set_title('DA3 25px moment normals (camera-oriented)')
for a in ax: a.axis('off')
plt.tight_layout(); _show(fig)

# SAM3 key-structure mask overlay + object/region contours + major vertices J
pal = plt.cm.tab20(np.linspace(0, 1, 20))[:, :3]
ov = img.astype(float) / 255.0
fig, ax = plt.subplots(figsize=(16, 12))
ax.imshow(img)
for k, ins in enumerate(instances):
    m = ins['mask'].astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts: continue
    cnt = max(cnts, key=cv2.contourArea)
    col = '#00d4ff' if ins['is_region'] else '#ff2d55'
    cxy = cnt[:, 0, :]
    ax.plot(cxy[:, 0], cxy[:, 1], color='black', lw=3.0 if ins['is_region'] else 2.6, alpha=0.45, zorder=3)
    ax.plot(cxy[:, 0], cxy[:, 1], color=col, lw=1.4 if ins['is_region'] else 1.8,
            ls=(0, (5, 3)) if ins['is_region'] else '-', zorder=4)
    per = cv2.arcLength(cnt, True); eps = max(3.0, 0.025 * per)
    ap = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
    ax.scatter(ap[:, 0], ap[:, 1], s=32, c='#ffd60a', edgecolors='black', linewidths=0.5, zorder=6)
    x0, y0 = ap.min(0)
    ax.text(x0 + 4, max(16, y0 + 16), f"{ins['prompt']} ({ins['score']:.2f})", fontsize=7.5,
            color='black', bbox=dict(fc='white', alpha=0.72, ec='none', pad=1), zorder=7)
handles = [Line2D([0],[0], color='#ff2d55', lw=2.2, label='object mask contour -> B candidate'),
           Line2D([0],[0], color='#00d4ff', lw=1.8, ls=(0,(5,3)), label='wall/floor region boundary -> C candidate'),
           Line2D([0],[0], marker='o', color='#ffd60a', markerfacecolor='#ffd60a', markeredgecolor='black', ms=8, lw=0, label='approxPolyDP major vertex J')]
ax.legend(handles=handles, loc='upper left', fontsize=9, facecolor='black', labelcolor='white', framealpha=0.65)
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
ax.set_title(f'SAM3 key-structure masks with per-frame GPT prompts ({len(instances)} selected of {mask_meta.get("n")} kept)')
plt.tight_layout(); _show(fig)
print('per-frame GPT prompts:', mask_meta.get('prompts'))'''))

cells.append(md(r'''## ② 图像侧关键结构点云（DA3 验证 + 3D 提升）

对每条轮廓/主顶点用 DA3 深度与法向验证类型：
- 有明显深度跳变 → B；深度连续且两侧 DA3 法向夹角明显 → C；平坦语义边界 → P/弱候选。
- 严格有效 DA3 深度像素反投影 3D；无效深度不生成观测点；切向由局部轮廓 3D 点估计；记录 prompt/instance/类型/法向/二面角。'''))

cells.append(code(r'''PIX_s = src['PIX']
fig, ax = plt.subplots(figsize=(17, 12.5))
ax.imshow(img)
col_type = {'B': '#1f77ff', 'C': '#ff2222', 'P': '#2ca02c'}
for typ, c in col_type.items():
    m = src['T'] == typ
    if m.any():
        ax.scatter(PIX_s[m, 0], PIX_s[m, 1], c=c, s=30 if typ != 'P' else 20,
                   edgecolors='black', linewidths=0.4, label=f'type {typ} ({int(m.sum())})', zorder=5)
mk = src['SRC_KIND'] == 'sam3_major_vertex'
ax.scatter(PIX_s[mk, 0], PIX_s[mk, 1], marker='*', s=95, c='#ffd60a',
           edgecolors='black', linewidths=0.5, label=f'major vertex J ({int(mk.sum())})', zorder=6)
# label a subset (corners + evenly spaced contour points) for readability
label_idx = list(np.nonzero(mk)[0])
for typ in ['B', 'C', 'P']:
    ii = np.nonzero(src['T'] == typ)[0]
    if len(ii): label_idx += list(ii[::max(1, len(ii) // 14)])
for i in sorted(set(label_idx))[:70]:
    u, v = PIX_s[i]
    ax.text(u + 4, v - 4, f'S{i}', fontsize=6.0, color='white',
            bbox=dict(boxstyle='round,pad=0.06', fc='black', ec='none', alpha=0.5), zorder=7)
ax.legend(loc='upper right', fontsize=8); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
ax.set_title(f'image-side source cloud ({len(src["P"])} points; labels S#): DA3-validated SAM3 edges/corners')
plt.tight_layout(); _show(fig)
df_src = pd.DataFrame({
    'id': [f'S{i}' for i in range(len(src['P']))],
    'type': [str(x) for x in src['T']],
    'src_kind': [str(x) for x in src['SRC_KIND']],
    'prompt': [str(x) for x in src['SAM3_PROMPT']],
    'kind': [str(x) for x in src['KIND']],
    'pix_u': np.round(PIX_s[:, 0], 1), 'pix_v': np.round(PIX_s[:, 1], 1),
    'dihedral': np.round(src['D'], 1), 'depth_jump': np.round(src['J'], 3),
})
print('source counts:', Counter([str(x) for x in src['T']]), Counter([str(x) for x in src['SRC_KIND']]))
show_table(df_src, max_height=260)'''))

cells.append(md(r'''## ③ 点云侧：目标 dense 深度（空洞=+inf）+ pipeline_flow 原生结构提取

用户允许点云侧使用目标 dense 深度或 raw 稀疏深度；本主配置 `CP_MAIN` 用目标 **dense 深度图**（空洞定义为 `+inf` 并忽略，不用 GT 投影），在其原生相机平面上做：
- 25px moment normals；
- 逆深度 Canny 深度不连续 → B 边；
- 点云法向不连续（相邻法向夹角 >35°）→ C 折痕骨架；
- 骨架端点/junction + 空间格点自适应采样；RANSAC 平面 + 两平面支撑的 3D 交线段采样。
- 全部在目标相机坐标系内，原生相机平面恒等投影，不使用 GT 位姿。'''))

cells.append(code(r'''Kt = assets['Kt']
Ht, Wt = Dt_inf.shape
fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
im0 = ax[0].imshow(np.where(vt, Dt_inf, np.nan), cmap='turbo')
plt.colorbar(im0, ax=ax[0], fraction=0.035); ax[0].set_title(f'target dense depth (holes=+inf): valid={vt.mean():.3f}')
Nrgb_t = np.clip(tmaps['N'] * 0.5 + 0.5, 0, 1); Nrgb_t[~vt] = 0
ax[1].imshow(Nrgb_t); ax[1].set_title('target 25px moment normals')
ax[2].imshow(tmaps['D'], cmap='gray', vmin=0, vmax=np.percentile(tmaps['D'][vt], 95))
ys, xs = np.nonzero(tmaps['skB']); ax[2].scatter(xs, ys, s=0.8, c='#1f77ff', label='B depth-discontinuity (%d px)' % tmaps['skB'].sum())
ys, xs = np.nonzero(tmaps['skC']); ax[2].scatter(xs, ys, s=0.8, c='#ff2222', label='C normal-discontinuity (%d px)' % tmaps['skC'].sum())
ax[2].legend(loc='upper right', fontsize=7); ax[2].set_title('target structural edge skeleton')
for a in ax: a.axis('off')
plt.tight_layout(); _show(fig)

# target cloud points in native depth camera plane (identity projection)
PIX_t = tgt['PIX']
ys_v, xs_v = np.nonzero(vt)
pick = np.random.RandomState(0).choice(len(ys_v), min(15000, len(ys_v)), replace=False)
fig, ax = plt.subplots(1, 2, figsize=(20, 8))
sc = ax[0].scatter(xs_v[pick], ys_v[pick], c=Dt_inf[ys_v[pick], xs_v[pick]], s=1.0, cmap='viridis', alpha=0.35)
plt.colorbar(sc, ax=ax[0], fraction=0.035, label='depth (m)')
for typ, c in col_type.items():
    m = tgt['T'] == typ
    if m.any(): ax[0].scatter(PIX_t[m, 0], PIX_t[m, 1], c=c, s=36, edgecolors='black', linewidths=0.4, label=f'T type {typ} ({int(m.sum())})')
plane_m = tgt['SRC_KIND'] == 'cloud_plane_intersection'
ax[0].scatter(PIX_t[plane_m, 0], PIX_t[plane_m, 1], marker='^', s=55, c='#ffd60a', edgecolors='black', linewidths=0.5, label=f'plane intersection ({int(plane_m.sum())})')
ax[0].legend(loc='upper right', fontsize=8); ax[0].set_xlim(0, Wt); ax[0].set_ylim(Ht, 0); ax[0].set_aspect('equal')
ax[0].set_title(f'target cloud projected to native depth plane ({len(tgt["P"])} labels T#)')
for i, (u, v) in enumerate(PIX_t):
    if i % 4 == 0 or plane_m[i]:
        ax[0].text(u + 3, v - 3, f'T{i}', fontsize=5.2, color='white',
                   bbox=dict(boxstyle='round,pad=0.05', fc='black', ec='none', alpha=0.45), zorder=6)
ax[1].imshow(np.where(vt, Dt_inf, np.nan), cmap='turbo')
for typ, c in col_type.items():
    m = tgt['T'] == typ
    if m.any(): ax[1].scatter(PIX_t[m, 0], PIX_t[m, 1], c=c, s=36, edgecolors='black', linewidths=0.4)
ax[1].scatter(PIX_t[plane_m, 0], PIX_t[plane_m, 1], marker='^', s=55, c='#ffd60a', edgecolors='black', linewidths=0.5)
ax[1].set_title('same target key structure points over target dense depth'); ax[1].axis('off')
plt.tight_layout(); _show(fig)
print('target cloud counts:', Counter([str(x) for x in tgt['T']]), Counter([str(x) for x in tgt['SRC_KIND']]))
df_tgt = pd.DataFrame({
    'id': [f'T{i}' for i in range(len(tgt['P']))],
    'type': [str(x) for x in tgt['T']], 'kind': [str(x) for x in tgt['KIND']],
    'src_kind': [str(x) for x in tgt['SRC_KIND']],
    'pix_u': np.round(PIX_t[:, 0], 1), 'pix_v': np.round(PIX_t[:, 1], 1),
    'x': np.round(tgt['P'][:, 0], 3), 'y': np.round(tgt['P'][:, 1], 3), 'z': np.round(tgt['P'][:, 2], 3),
})
show_table(df_tgt, max_height=240)'''))

cells.append(md(r'''## ④ 自动跨模态匹配与粗位姿

- 用 3D 边点/角点的几何属性（类型 B/C/P、两侧法向、切向/上下文、点对描述子、尺度先验）做 base/full 双 bank 检索 + 加权投票 + 3 点相似 RANSAC + 精化，自动产生对应与位姿候选（不读 GT、不用人工标注）。
- 左：源 RGB 图像平面；右：目标点云原生深度相机平面；彩色连线为 accepted 粗位姿对应 S#↔T#。'''))

cells.append(code(r'''corrs = sel['correspondences']
fig, ax = plt.subplots(1, 2, figsize=(21, 8.4), gridspec_kw={'width_ratios': [1.35, 1.0]})
ax[0].imshow(img); ax[1].scatter(xs_v[pick], ys_v[pick], s=1.2, c='#cccccc', alpha=0.6)
ax[1].set_xlim(0, Wt); ax[1].set_ylim(Ht, 0); ax[1].set_aspect('equal')
ax[0].set_title('source RGB plane (image-side S#)'); ax[1].set_title('target native depth plane (cloud-side T#)')
ax[0].axis('off'); ax[1].axis('off')
for i, c in enumerate(corrs):
    ps = c['pix_s']; pt = c['pix_t']
    col = col_type.get(str(c['type_s']), '#444444')
    ax[0].plot(ps[0], ps[1], 'o', color=col, ms=5.5, mec='black', mew=0.4, zorder=5)
    ax[1].plot(pt[0], pt[1], 's', color=col, ms=5.5, mec='black', mew=0.4, zorder=5)
    ax[0].text(ps[0] + 6, ps[1] - 4, str(c.get('s_label', 'S?')), fontsize=6.4, color='white',
               bbox=dict(boxstyle='round,pad=0.06', fc='black', ec='none', alpha=0.55), zorder=6)
    ax[1].text(pt[0] + 4, pt[1] - 3, str(c.get('t_label', 'T?')), fontsize=6.4, color='white',
               bbox=dict(boxstyle='round,pad=0.06', fc='black', ec='none', alpha=0.55), zorder=6)
    fig.add_artist(ConnectionPatch(xyA=(ps[0], ps[1]), coordsA=ax[0].transData,
                                   xyB=(pt[0], pt[1]), coordsB=ax[1].transData,
                                   color=col, lw=1.0, alpha=0.6))
for typ, c in col_type.items():
    ax[0].plot([], [], 'o', color=c, label=f'type {typ}')
ax[0].legend(loc='upper right', fontsize=8)
fig.suptitle(f'Accepted coarse pose: source camera -> target camera | {len(corrs)} automatic correspondences S#<->T# (colored by source type)', fontsize=13)
plt.tight_layout(); _show(fig)

rows = []
for c in corrs:
    e = gt_err(c['xs'], c['xt'])
    rows.append(dict(s_label=c.get('s_label'), t_label=c.get('t_label'),
                     type_s=c.get('type_s'), type_t=c.get('type_t'),
                     src_kind_s=c.get('src_kind_s', ''), pix_s=np.round(c.get('pix_s'), 1).tolist(),
                     pix_t=np.round(c.get('pix_t'), 1).tolist(),
                     dist_m=round(float(c.get('dist', 0)), 4), angle_deg=round(float(c.get('angle_deg', 0)), 2),
                     gt_err_m=round(e, 4), gt_true=bool(e <= 0.18)))
show_table(pd.DataFrame(rows), max_height=300)
print('accepted source:', sel['source'], '| n_pairs:', sel['n_pairs'], '| val score:', round(sel['gate_score'], 4),
      '| median_d:', sel.get('median_d'), '| mean_dir_deg:', sel.get('mean_dir_deg'))
print('matching stats:', rec.get('match_stats'))'''))

cells.append(md(r'''## ⑤ 无 GT 几何验证与候选选择

对每个匹配假设（top-40）做三类**不使用 GT** 的验证：
1. Forward：源侧 DA3 稠密采样点按 T 投影到目标 dense 深度，检查深度差（strict/wide 比例）；
2. Reverse：目标 dense 点云采样点按 T⁻¹ 投影到源 DA3 深度，检查深度差；
3. Edge alignment：源 cloud 投到目标结构骨架距离 + 目标 cloud 反投到 SAM3 边界距离。
合成 `score = 0.70*base + 0.15*edge_f + 0.15*edge_r`；通过阈值后按 `score + 0.001*n_pairs` 选 accepted（支持数仅作小权重同分排序），否则弃权。冻结 G0 观测门控仅作为诊断对照。'''))

cells.append(code(r'''hyp = sorted(rec['hypotheses'], key=lambda h: -(h['gate_score'] + 0.005 * h['n_pairs']))[:12]
rows = []
for h in hyp:
    v = h.get('val', {})
    rows.append(dict(hyp_idx=h['idx'], accepted=(h is hyp[0]), n_pairs=h['n_pairs'],
                     val_score=round(v.get('score', 0), 4),
                     base_score=round(v.get('base_score', 0), 4),
                     fwd_strict=round(v.get('fwd', {}).get('strict', 0), 3),
                     fwd_wide=round(v.get('fwd', {}).get('wide', 0), 3),
                     rev_strict=round(v.get('rev', {}).get('strict', 0), 3),
                     edge_f=round(v.get('edge_f', 0), 3), edge_r=round(v.get('edge_r', 0), 3),
                     g0_score=round(h.get('g0_gate_score', 0), 3),
                     rre_gt=round(pose_err(h['T'], T_gt)[0], 2),
                     rte_gt=round(pose_err(h['T'], T_gt)[1], 3)))
show_table(pd.DataFrame(rows), max_height=300)
print('top accepted criteria: base>=0.55, fwd_strict>=0.40, fwd_wide>=0.65, rev_strict>=0.55, '
      'edge_f/r>=0.12, n_ok_fwd>=15, n_ok_rev>=20, support>=8; rank = val_score + 0.001*n_pairs')'''))

cells.append(md(r'''## ⑥ 粗位姿可视化与离线评测

绿色 = accepted 粗位姿把源侧结构点投到目标深度平面/点云；红色 = GT 位姿仅作离线对照（`[GT]`）；3D 用 `plotly.graph_objects` 展示源/目标关键结构对齐。'''))

cells.append(code(r'''# 2D overlay: transform source cloud points into target camera frame and project onto target depth image
T = T_acc
sT = np.linalg.det(T[:3, :3]) ** (1 / 3); RT = T[:3, :3] / max(sT, 1e-9); tT = T[:3, 3]
Ys = sT * (src['P'] @ RT.T) + tT
u2 = Kt[0, 0] * Ys[:, 0] / np.maximum(Ys[:, 2], 1e-9) + Kt[0, 2]
v2 = Kt[1, 1] * Ys[:, 1] / np.maximum(Ys[:, 2], 1e-9) + Kt[1, 2]
ok2 = (Ys[:, 2] > 0.1) & (u2 >= 0) & (u2 < Wt) & (v2 >= 0) & (v2 < Ht)
Yg = src['P'] @ T_gt[:3, :3].T + T_gt[:3, 3]
ug = Kt[0, 0] * Yg[:, 0] / np.maximum(Yg[:, 2], 1e-9) + Kt[0, 2]
vg = Kt[1, 1] * Yg[:, 1] / np.maximum(Yg[:, 2], 1e-9) + Kt[1, 2]
okg = (Yg[:, 2] > 0.1) & (ug >= 0) & (ug < Wt) & (vg >= 0) & (vg < Ht)
fig, ax = plt.subplots(1, 2, figsize=(18, 6.2))
ax[0].imshow(np.where(vt, Dt_inf, np.nan), cmap='turbo')
ax[0].scatter(u2[ok2], v2[ok2], s=14, c='#00ff66', label='accepted coarse pose')
ax[0].legend(loc='upper right'); ax[0].set_title('accepted coarse pose points on target dense depth'); ax[0].axis('off')
ax[1].imshow(np.where(vt, Dt_inf, np.nan), cmap='turbo')
ax[1].scatter(ug[okg], vg[okg], s=12, c='#ff3355', alpha=0.6, label='[GT] pose reference')
ax[1].scatter(u2[ok2], v2[ok2], s=8, c='#00ff66', alpha=0.6, label='accepted')
ax[1].legend(loc='upper right'); ax[1].set_title('diagnostic overlay (GT only for reference)'); ax[1].axis('off')
plt.tight_layout(); _show(fig)

# 3D plotly view
fig3 = go.Figure()
fig3.add_trace(go.Scatter3d(x=tgt['P'][:, 0], y=tgt['P'][:, 1], z=tgt['P'][:, 2], mode='markers',
                            marker=dict(size=4, color='royalblue'), name='target cloud keypoints T#'))
fig3.add_trace(go.Scatter3d(x=Ys[ok2, 0], y=Ys[ok2, 1], z=Ys[ok2, 2], mode='markers',
                            marker=dict(size=4, color='orange', symbol='diamond'),
                            name='source keypoints S# transformed by accepted pose'))
for c in corrs:
    xs = np.asarray(c['xs'], float); xt = np.asarray(c['xt'], float)
    ya = sT * (RT @ xs) + tT
    fig3.add_trace(go.Scatter3d(x=[ya[0], xt[0]], y=[ya[1], xt[1]], z=[ya[2], xt[2]],
                                mode='lines', line=dict(color='rgba(80,80,80,0.55)', width=2), showlegend=False))
fig3.update_layout(title=f'Coarse pose 3D alignment | {PAIR_ID} | RRE={m_pair["rre"]:.2f} deg, RTE={m_pair["rte"]:.3f} m',
                   scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data'),
                   height=620, margin=dict(l=0, r=0, t=40, b=0))
fig3.show()

# summary
summary = pd.DataFrame([
    dict(item='pair', value=PAIR_ID),
    dict(item='image side input', value='RGB + DA3 predicted depth only (no dense depth)'),
    dict(item='GPT prompt list', value=str(mask_meta.get('prompts'))),
    dict(item='GPT model / fallback', value=f"{mask_meta.get('gpt_model')} / {mask_meta.get('gpt_fallback')}"),
    dict(item='SAM3 kept masks / selected', value=f"{mask_meta.get('n')} / {len(instances)}"),
    dict(item='source cloud points (B/C/P)', value=f"{len(src['P'])} ({s_info['n_type_B']}/{s_info['n_type_C']}/{s_info['n_type_P']})"),
    dict(item='target cloud points (B/C/P)', value=f"{len(tgt['P'])} ({t_info['n_type_B']}/{t_info['n_type_C']}/{t_info['n_type_P']})"),
    dict(item='accepted source / val score', value=f"{sel['source']} / {sel['gate_score']:.4f}"),
    dict(item='accepted correspondences', value=str(len(corrs))),
    dict(item='[GT offline] RRE / RTE', value=f"{m_pair['rre']:.2f} deg / {m_pair['rte']:.3f} m"),
    dict(item='[GT offline] IR / IN / IR_gtd', value=f"{m_pair['ir']:.3f} / {m_pair['inliers']} / {m_pair['ir_gt']:.3f}"),
    dict(item='pair total time (s)', value=round(float(rec.get('pair_total_time_s', 0)), 3)),
])
show_table(summary, max_height=420)
print('dev24 aggregate CP_MAIN accepted:')
acc = metrics['selectors']['accepted']
print(' nPose=%d wrongAcc=%s IR=%.3f IN=%.2f FMR=%.3f IR_dir=%.3f IR_gtd=%.3f RR=%.3f RRE=%.2f RTE=%.3f FPS=%.3f' % (
    acc['n_pose'], acc['n_wrong_accepted'], acc['IR'], acc['IN'], acc['FMR'], acc['IR_dir'], acc['IR_gt'],
    acc['RR'], acc['RRE_mean'], acc['RTE_mean'], acc['FPS']))'''))

cells.append(md(r'''## ⑦ 当前阶段状态与诚实披露

- 本流程严格遵守：图像侧只有 RGB + DA3 预测深度（不含 `dense.depth.png`、不含 `raw_recon`、无 GT 位姿、无人工标注/人工 ROI/oracle 节点）；GPT 提示词逐帧视觉生成并缓存；点云侧使用目标 dense 深度（空洞=+inf）原生结构提取。
- 粗位姿由自动跨模态匹配 + 无 GT 几何验证（forward/reverse dense depth consistency + edge alignment）选出；sealed `CP_MAIN` dev24 accepted 11/24 全部正确（RR 0.458, RRE 5.98°, RTE 0.258m, IR 0.244, IN 4.75, IR_gtd 0.314, FPS 0.122）。
- 局限：test24 gap5 仍差（accepted 7 对中 5 个误接受，RR 0.083 与 identity 持平，RRE 39.96°），大面积未见/大基线场景失败；`CP_G0_SELECT`（仅用冻结 G0 选择）dev accepted 仅 5 对（RR 0.208, IR 0.093），说明无 GT 几何验证明显优于原 G0；RAW 稀疏深度（仅 4-6% 有效像素）与当前网格结构算子不兼容，需要未来做真正的原生稀疏点云 kNN 平面/角点路径；源/目标匹配仍会出现 180° 对称误配，后续需加强结构段级描述子与歧义检查。'''))

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, str(NB_PATH))
print('written', NB_PATH, 'cells', len(cells))
