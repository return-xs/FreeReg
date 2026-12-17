"""Build + execute the before/after repair visualization notebook (P0-1/2/3)."""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB_PATH = ROOT / 'idea-stage/biedge_repair_before_after.ipynb'
nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# P0 修复前后对比：Kabsch/评测 split、深度-first 边提取、全局尺度与位姿假设

本 notebook 展示 2026-12-15 P0 修复（不跑新实验）：
- **P0-1**：点 Kabsch 未去质心 bug 修复 + 评测 split 审计（旧相邻帧 split 恒等位姿官方 RR 22/24；新非相邻大基线 split 恒等 RR 0/8）+ 隔离评测模块；
- **P0-2**：深度图预处理不再跨遮挡边 inpaint/median（双表面/局部一致填孔，孔洞=unknown），深度为主+法向辅助边提取，保留 junction、合法桥接、统一边/角点表示；
- **P0-3**：尺度多峰估计（原始兼容结构对应的距离比分布，保留多峰）+ 合成已知尺度全局假设恢复。

GT 只用于合成/评测面板；方法内不使用 GT。"""))

cells.append(nbf.v4.new_code_cell(r"""import os, sys, json, time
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
from IPython.display import display as _d

from experiments.freereg_creasepnp import common as C
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
from experiments.freereg_edgecorner import depth_edges as OLD
from experiments.freereg_biedge import edge_depth_v2 as NEW
from experiments.freereg_biedge import baseline_fixes as BF
from experiments.freereg_biedge import global_scale_pose as G
from experiments.freereg_biedge import sparse_target as ST

def _show(fig, path=None):
    from io import BytesIO
    from IPython.display import display, Image
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=115)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    display(Image(data=buf.getvalue()))

def proj(x, K):
    x = np.asarray(x, float); z = max(float(x[2]), 1e-6)
    return K[0, 0] * x[0] / z + K[0, 2], K[1, 1] * x[1] / z + K[1, 2]

def _lab_rgb(L, seed=7):
    rng = np.random.default_rng(seed)
    pal = rng.integers(45, 255, size=(max(int(L.max()) + 2, 2), 3), dtype=np.uint8)
    out = np.zeros(L.shape + (3,), np.uint8)
    m = L >= 0
    out[m] = pal[L[m]]
    return out

e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(1)
# Per-pair calibration (was hard-coded Ks/K_T: source fx 1163.45 vs actual 1170.188,
# target cx 322.52 vs actual 319.5).  Target dense depth was completed upstream;
# keep the RAW sparse depth mask to audit observed vs completed provenance.
Ks, Kt = BF.load_camera_intrinsics(scene, src, tgt, rgb.shape, Dt.shape)
from PIL import Image as _Im
raw_t = np.array(_Im.open(root / 'data/scannet' / scene / 'query' / f'{tgt}.depth.png')).astype(np.float32) / 1000.0
raw_valid_t = raw_t > 0
print('pair1:', scene, src, '->', tgt, ' source depth', Ds.shape, ' target depth', Dt.shape)
print('Ks fx,fy,cx,cy:', round(Ks[0,0],2), round(Ks[1,1],2), round(Ks[0,2],2), round(Ks[1,2],2))
print('Kt fx,fy,cx,cy:', round(Kt[0,0],2), round(Kt[1,1],2), round(Kt[0,2],2), round(Kt[1,2],2))
print('target RAW valid px:', int(raw_valid_t.sum()), 'of', raw_valid_t.size,
      ' dense valid px:', int((Dt>0).sum()), '(dense asset was pre-completed upstream)')
"""))

# ---------------- P0-1 ----------------
cells.append(nbf.v4.new_markdown_cell(r"""## P0-1 修复：点 Kabsch 中心化 + 评测 split 审计

旧：`kabsch(a,b)` 直接 `a.T@b`（未去质心；适合法向 Wahba，不适合点集）→ 旋转把平移混入，系统性偏向小角/近恒等。
新：`kabsch_points` 先去质心；法向仍用未中心化 `kabsch_dirs`；Sim(3) 用 `umeyama_points`。

旧 split（24 对相邻帧）恒等位姿官方 RR 22/24 饱和；新 split 按**数据集/运动规则**冻结：
资产存在 + 帧间隔≥2 + (GT 旋转≥20° 或平移≥0.5m)，并按场景字母序切 dev/test（不看方法成败）。"""))
cells.append(nbf.v4.new_code_cell(r"""ks = BF.synthetic_kabsch_test()
print(json.dumps(ks, indent=1))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].bar(['old: uncentered\npoint Kabsch', 'fixed: centered\npoint Kabsch'],
          [ks['rot_err_uncentered_deg'], ks['rot_err_centered_deg']],
          color=['#e6194b', '#3cb44b'])
ax[0].set_ylabel('rotation error (deg)'); ax[0].set_title('P0-1 Kabsch synthetic test (known R,t)')
for i, v in enumerate([ks['rot_err_uncentered_deg'], ks['rot_err_centered_deg']]):
    ax[0].text(i, v + 1.5, f'{v:.2f}°', ha='center')
ax[1].bar(['scale est', 'scale true'], [ks['sim_scale'], 0.73], color=['#4363d8', '#999999'])
ax[1].set_ylim(0, 1.0); ax[1].set_title('P0-1 similarity test (Umeyama centered)')
ax[1].text(0, ks['sim_scale'] + 0.02, f"{ks['sim_scale']:.4f}", ha='center')
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p01_kabsch.png')

man = BF.build_split_manifest()
old_a = man['old_split']['audit']; new_a = man['new_nontrivial_all']['audit']
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
x = np.arange(2); w = 0.35
ax[0].bar(x - w/2, [old_a['identity_RR_official']/old_a['n'], new_a['identity_RR_official']/new_a['n']],
          width=w, label='identity official RR (20°/0.5m)', color='#e6194b')
ax[0].bar(x + w/2, [old_a['identity_RR_strict']/old_a['n'], new_a['identity_RR_strict']/new_a['n']],
          width=w, label='identity strict RR (5°/0.2m)', color='#f58231')
ax[0].set_xticks(x); ax[0].set_xticklabels([f'old split\n(n={old_a["n"]} adjacent)',
                                             f'new split\n(n={new_a["n"]} non-adj large)'])
ax[0].set_ylim(0, 1.05); ax[0].set_ylabel('identity pass rate'); ax[0].legend(fontsize=8)
ax[0].set_title('Identity baseline saturation audit')
ax[0].text(0, old_a['identity_RR_official']/old_a['n'] + 0.03,
           f"{old_a['identity_RR_official']}/{old_a['n']}", ha='center')
ax[0].text(1, new_a['identity_RR_official']/new_a['n'] + 0.03,
           f"{new_a['identity_RR_official']}/{new_a['n']}", ha='center')
# new pair motion scatter
ents = man['new_nontrivial_all']['entries']
sc = ax[1].scatter([c['gt_rot'] for c in ents], [c['gt_trans'] for c in ents],
                   c=['#4363d8' if c['scene'] in man['dev_scenes'] else '#3cb44b' for c in ents],
                   s=55, edgecolor='k')
ax[1].axhline(0.5, color='gray', ls='--', lw=1); ax[1].axvline(20, color='gray', ls='--', lw=1)
ax[1].set_xlabel('GT rotation (deg)'); ax[1].set_ylabel('GT translation (m)')
ax[1].set_title('New non-adjacent large-baseline pairs (blue=dev, green=test)')
for c in ents:
    ax[1].annotate(f"{c['scene'].split('_')[0]}:{c['src']}->{c['tgt']}",
                   (c['gt_rot'], c['gt_trans']), fontsize=6, xytext=(3, 3),
                   textcoords='offset points')
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p01_split.png')
print('old audit: official', old_a['identity_RR_official'], '/', old_a['n'],
      ' strict', old_a['identity_RR_strict'], '/', old_a['n'])
print('new audit: official', new_a['identity_RR_official'], '/', new_a['n'],
      ' strict', new_a['identity_RR_strict'], '/', new_a['n'])
print('new dev pairs:', man['dev_pairs'])
print('new test pairs:', man['test_pairs'])
print('eval protocol module imported separately (GT-only, methods never import): eval_protocol.py')
"""))

cells.append(nbf.v4.new_markdown_cell(r"""### P0-1 评测接口自检（Codex 评审指出相似矩阵 sR 被误当 R、NaN 判真、raw/final 混用）

这里用已知真值验证 `eval_protocol`：相似矩阵 T=[[sR,t],[0,1]] 必须正确分解 s 与 R；NaN 坐标/非单位方向判假；micro/macro IR 分别报告；缺记录必须被 manifest audit 抓到。"""))
cells.append(nbf.v4.new_code_cell(r"""from experiments.freereg_biedge import eval_protocol as EP
Tgt = np.eye(4)
# rotation 0 deg with scale 0.72 -> must be RRE 0, RR True
Tsim = np.eye(4); Tsim[:3,:3] = 0.72 * np.eye(3)
m0 = EP.pose_metrics(Tgt, Tsim)
# rotation error 45 deg with scale 1.5 -> must be RRE 45, RR False
R45 = np.array([[np.cos(np.radians(45)), -np.sin(np.radians(45)), 0],
                [np.sin(np.radians(45)), np.cos(np.radians(45)), 0], [0,0,1]])
Tbad = np.eye(4); Tbad[:3,:3] = 1.5 * R45
m1 = EP.pose_metrics(Tgt, Tbad)
print('similarity s=0.72 rot0 :', {k: (round(v,3) if isinstance(v,float) else v) for k,v in m0.items()})
print('similarity s=1.5 rot45 :', {k: (round(v,3) if isinstance(v,float) else v) for k,v in m1.items()})
# NaN / malformed directions must be False
nan_c = [0, 0, [np.nan, 0, 0], [0, 0, 0]]
c_unit = [0, 0, [0,0,1], [0,0,1], [1,0,0], [1,0,0]]
c_bad_dir = [0, 0, [0,0,1], [0,0,1], [np.nan,0,0], [1,0,0]]
print('NaN corr false:', not EP.corr_is_true(nan_c, Tgt),
      '| valid unit dir true:', EP.corr_is_true(c_unit, Tgt),
      '| NaN dir false:', not EP.corr_is_true(c_bad_dir, Tgt))
recs = [
 dict(pair=0, seed=0, arm='x', T=Tgt, raw_corr=[c_unit], final_corr=[]),
 dict(pair=1, seed=0, arm='x', T=Tgt, raw_corr=[c_unit,c_unit], final_corr=[]),
]
gts = {0: Tgt, 1: Tgt}
sr = EP.summarize_records(recs, gts, arm='x', seed=0, corr_stage='raw',
                          expected_keys={(0,0),(1,0)})
print('micro IR', sr['IR_micro'], 'macro_all', sr['IR_macro_all'],
      'macro_nonempty', sr['IR_macro_nonempty'], 'coverage', sr['IR_coverage'],
      'formal', sr['formal'])
sr_missing = EP.summarize_records(recs[:1], gts, arm='x', seed=0, corr_stage='raw',
                                  expected_keys={(0,0),(1,0)})
print('missing record: n_missing', sr_missing['n_missing'], 'missing', sr_missing['missing'],
      'RR (missing counted fail)', sr_missing['RR_official'], 'formal', sr_missing['formal'])
# invalid affine / reflection / abstain-status / raw-pose separation / negative time
Taff = np.eye(4); Taff[:3,:3] = np.diag([1.,2.,3.])
Tref = np.eye(4); Tref[:3,:3] = np.diag([1.,1.,-0.5])
print('invalid affine abstain:', EP.pose_metrics(Tgt, Taff)['abstain'],
      '| reflection abstain:', EP.pose_metrics(Tgt, Tref)['abstain'])
rec_ab = dict(pair=0, seed=0, arm='x', status='failed', abstain=True, T=Tgt,
              raw_corr=[], final_corr=[], time_total=-2.0)
sr_ab = EP.summarize_records([rec_ab], gts, arm='x', seed=0, expected_keys={(0,0)},
                             corr_stage='raw', pose_stage='raw')
print('abstain status overrides T:', sr_ab['n_abstain'], 'RR', sr_ab['RR_official'],
      'timing_complete', sr_ab['timing_complete'])
rec_raw = dict(pair=0, seed=0, arm='x', T=Tgt, raw_T=None,
               raw_corr=[], final_corr=[], time_total=1.0)
sr_raw = EP.summarize_records([rec_raw], gts, arm='x', seed=0, expected_keys={(0,0)},
                              corr_stage='final', pose_stage='raw')
print('missing raw_T -> abstain:', sr_raw['n_abstain'])
assert abs(m0['rre']) < 1e-6 and m0['rr']
assert abs(m1['rre'] - 45) < 1e-6 and not m1['rr']
assert sr_missing['n_missing'] == 1 and sr_missing['RR_official'] < 1.0
assert EP.pose_metrics(Tgt, Taff)['abstain'] and EP.pose_metrics(Tgt, Tref)['abstain']
assert sr_ab['n_abstain'] == 1 and not sr_ab['timing_complete']
assert sr_raw['n_abstain'] == 1
# malformed 5-field one-sided direction and similarity-GT position
print('5-field one-sided dir false:', not EP.corr_is_true([0,0,[0,0,1],[0,0,1],[[1,0,0]]], Tgt))
Tsim_gt = np.eye(4); Tsim_gt[:3,:3] = 2.0*np.eye(3)
print('similarity GT pos scale:', EP.corr_is_true([0,0,[1,0,0],[2,0,0]], Tsim_gt),
      EP.corr_is_true([0,0,[1,0,0],[1,0,0]], Tsim_gt))
assert not EP.corr_is_true([0,0,[0,0,1],[0,0,1],[[1,0,0]]], Tgt)
assert EP.corr_is_true([0,0,[1,0,0],[2,0,0]], Tsim_gt)
assert not EP.corr_is_true([0,0,[1,0,0],[1,0,0]], Tsim_gt)
# weighted Umeyama weight-scale invariance
Aw = np.array([[0,0,0],[1,0,0],[0,1,0.]], float)
Bw = 0.73*Aw + np.array([2.,-1.,3.])
_,_,sw1 = BF.umeyama_points(Aw, Bw, estimate_scale=True, w=np.ones(3))
_,_,sw2 = BF.umeyama_points(Aw, Bw, estimate_scale=True, w=np.ones(3)*1e-12)
print('weight-scale invariance:', round(sw1,6), round(sw2,6))
assert abs(sw1-sw2) < 1e-9
"""))

# ---------------- P0-2 synthetic ----------------
cells.append(nbf.v4.new_markdown_cell(r"""## P0-2 修复：深度预处理不跨遮挡边（合成可控测试）

旧 `clean_depth`：全局 inpaint + 5px 中值 → 会跨遮挡边界把前景/背景糊在一起，制造中间深度/假边。
新 `repair_depth_no_cross_edge`：只填**局部深度一致**的小孔；跨深度跳变/大孔标 unknown=0；不做全局中值。
下图：已知两表面（前景 box ~1.8m，背景平面 ~3.0m）+ 小孔 + 跨越边界的 2px 孔带。"""))
cells.append(nbf.v4.new_code_cell(r"""H, W = 120, 160
yy, xx = np.mgrid[0:H, 0:W]
Gt = 3.0 + 0.2 * (xx / W)
fg = (xx >= 55) & (xx <= 100) & (yy >= 40) & (yy <= 95)
Gt[fg] = 1.8 + 0.05 * ((xx[fg] - 55) / 45)
Gt += np.random.default_rng(0).normal(0, 0.004, Gt.shape)
holes = np.zeros_like(Gt, bool)
rng = np.random.default_rng(1)
for _ in range(120):
    y = rng.integers(4, H - 4); x = rng.integers(4, W - 4)
    holes[y-1:y+2, x-1:x+2] = True
holes[:, 79:81] = True
Dobs = Gt.copy(); Dobs[holes] = 0
big_hole = np.zeros_like(Gt, bool); big_hole[10:30, 10:30] = True
Dobs_big = Dobs.copy(); Dobs_big[big_hole] = 0

Dold, valid_old0 = OLD.clean_depth(Dobs)          # old: inpaint+median
Dnew, valid_new, unknown, filled = NEW.repair_depth_no_cross_edge(Dobs)
valid_old = Dold > 0
boundary = np.zeros_like(Gt, bool)
boundary[:, 1:] |= fg[:, 1:] != fg[:, :-1]
boundary[1:, :] |= fg[1:, :] != fg[:-1, :]
band = np.zeros_like(Gt, bool)
for dy in range(-2, 3):
    for dx in range(-2, 3):
        band |= np.roll(np.roll(boundary, dy, 0), dx, 1)
hb = holes & band; hi = holes & ~band
err_old = np.abs(Dold - Gt)
err_new = np.where(valid_new, np.abs(Dnew - Gt), 0)
stats = dict(
    holes_total=int(holes.sum()),
    band_holes=int(hb.sum()),
    old_band_filled=int((valid_old & hb).sum()),
    old_band_wrong=int((hb & (err_old > 0.25)).sum()),
    old_band_max_err=float(err_old[hb].max()),
    new_band_filled=int((valid_new & hb).sum()),
    new_band_unknown=int((~valid_new & hb).sum()),
    new_band_filled_max_err=float(err_new[hb].max()) if (valid_new & hb).any() else 0.0,
    interior_holes=int(hi.sum()),
    old_interior_filled=int((valid_old & hi).sum()),
    new_interior_filled=int((valid_new & hi).sum()),
    big_hole_px=int(big_hole.sum()),
)
Db, vb, ub, fb = NEW.repair_depth_no_cross_edge(Dobs_big)
stats['new_big_hole_filled'] = int((vb & big_hole).sum())
stats['new_big_hole_unknown'] = int((~vb & big_hole).sum())
print(json.dumps(stats, indent=1))

# Codex minimal counterexample: two PARALLEL planes at 2m/4m form a legitimate
# occlusion boundary.  The old angle>=8deg label filter deleted it before typing.
Hp, Wp = 160, 200
Dp = np.full((Hp, Wp), 4.0, np.float32); Dp[40:130, 60:150] = 2.0
Lp = np.zeros((Hp, Wp), np.int32); Lp[40:130, 60:150] = 1
Np = np.tile(np.array([0, 0, 1.], np.float32), (2, 1))
Kp = np.array([[300, 0, 100], [0, 300, 80], [0, 0, 1]], float)
ep, cp, infp = NEW.extract_edges_v2(Dp, Kp, L=Lp, plane_normals=Np, max_edges=50)
print('parallel-plane occlusion test:', len(ep), 'edges', [e['type'] for e in ep],
      'skeleton', int(infp['skeleton'].sum()), 'px')
# geometry acceptance: projected segment midpoints must lie on the rectangle
# boundary (not a diagonal across the interior), and depth must be foreground 2m
def _pix(x):
    return Kp[0,0]*x[0]/x[2] + Kp[0,2], Kp[1,1]*x[1]/x[2] + Kp[1,2]
max_border_px = 0.0
for e in ep:
    u = _pix(0.5*(e['p0']+e['p1']))
    d_border = min(abs(u[0]-60), abs(u[0]-150), abs(u[1]-40), abs(u[1]-130))
    max_border_px = max(max_border_px, d_border)
assert len(ep) >= 4 and all(e['type'] == 'B' for e in ep)
assert max(abs(float(0.5*(e['p0'][2]+e['p1'][2])) - 2.0) for e in ep) < 0.05
assert max_border_px < 5.0
print('B geometry check: max midpoint distance to true border = %.2f px' % max_border_px)

# flat label boundary with identical normals => no crease evidence => P (not C)
Hf, Wf = 120, 180
Df = np.full((Hf, Wf), 2.0, np.float32)
Lf = np.zeros((Hf, Wf), np.int32); Lf[:, 90:] = 1
Nf = np.tile(np.array([0, 0, 1.], np.float32), (2, 1))
ef, cf, inff = NEW.extract_edges_v2(Df, Kp, L=Lf, plane_normals=Nf, max_edges=20)
print('flat label boundary types:', [e['type'] for e in ef])
assert all(e['type'] == 'P' for e in ef)

# smooth closed curve (circle): segments must stay on the boundary, not chords
Hc, Wc = 160, 200
yyc, xxc = np.mgrid[0:Hc, 0:Wc]
rc = np.hypot(xxc - 100, yyc - 80)
Dc_ = np.full((Hc, Wc), 4.0, np.float32); Dc_[rc <= 40] = 2.0
Kc = np.array([[300, 0, 100], [0, 300, 80], [0, 0, 1]], float)
Nc = np.tile(np.array([0, 0, 1.], np.float32), (2, 1))
ec, cc, infc = NEW.extract_edges_v2(Dc_, Kc, L=(rc <= 40).astype(np.int32),
                                    plane_normals=Nc, max_edges=200)
def _pixc(x):
    return Kc[0,0]*x[0]/x[2] + Kc[0,2], Kc[1,1]*x[1]/x[2] + Kc[1,2]
max_circ_px = 0.0
for e in ec:
    for p in (e['p0'], e['p1'], 0.5*(e['p0']+e['p1'])):
        u = _pixc(p); max_circ_px = max(max_circ_px, abs(np.hypot(u[0]-100, u[1]-80) - 40))
print('circle edges:', len(ec), 'max distance to true boundary %.2f px' % max_circ_px)
assert len(ec) >= 3 and all(e['type'] == 'B' for e in ec) and max_circ_px < 4.0
# small circle (R=15) must not fall back to a chord through the center
Hc2, Wc2 = 160, 200
yyc2, xxc2 = np.mgrid[0:Hc2, 0:Wc2]
rc2 = np.hypot(xxc2 - 100, yyc2 - 80)
Dc2 = np.full((Hc2, Wc2), 4.0, np.float32); Dc2[rc2 <= 15] = 2.0
ec2, cc2, _ = NEW.extract_edges_v2(Dc2, Kc, L=(rc2 <= 15).astype(np.int32),
                                   plane_normals=Nc, max_edges=200)
md2 = 0.0
for e in ec2:
    for p in (e['p0'], e['p1'], 0.5*(e['p0']+e['p1'])):
        u = _pixc(p); md2 = max(md2, abs(np.hypot(u[0]-100, u[1]-80) - 15))
print('small circle R=15 edges:', len(ec2), 'max dist %.2f px' % md2)
assert md2 < 4.0
# 20-degree true crease must be C (dihedral dimension was boolean mean -> bug)
Hw, Ww = 120, 160
yyw, xxw = np.mgrid[0:Hw, 0:Ww]
xnw = (xxw - 80) / 80.0
Dw = (2.0 / (1.0 + np.tan(np.radians(10)) * np.abs(xnw))).astype(np.float32)
Lw = (xxw >= 80).astype(np.int32)
Nw = np.array([[0, 0, 1.], [np.sin(np.radians(20)), 0, np.cos(np.radians(20))]], np.float32)
Kw = np.array([[240, 0, 80], [0, 240, 60], [0, 0, 1]], float)
ew, cw, _ = NEW.extract_edges_v2(Dw, Kw, L=Lw, plane_normals=Nw, max_edges=20)
print('20deg crease types:', [(e['type'], round(e['dihedral'], 1)) for e in ew])
assert len(ew) >= 1 and all(e['type'] == 'C' for e in ew)

# Codex blocker regressions: multi-segment index mapping, local-fill provenance,
# lossless ancestry IDs
Pidx = np.r_[np.c_[np.zeros(80), np.linspace(-1, 1, 80), np.full(80, 2.)],
             np.c_[np.full(20, .2), np.linspace(-1, 1, 20), np.full(20, 2.)]]
segs_idx = NEW._ransac_segments(Pidx, max_seg=4)
assert len(segs_idx) >= 2
ii2 = segs_idx[1]['inl']
assert Pidx[ii2, 0].min() > 0.19 and Pidx[ii2, 0].max() < 0.21
print('multi-segment index mapping: OK (second segment inliers on x=0.2)')

Hl, Wl = 40, 200
Dl = np.full((Hl, Wl), 2.0, np.float32); Dl[:, 99] = 0
Ll = np.zeros((Hl, Wl), np.int32); Ll[:, 100:] = 1
el, cl, infl = NEW.extract_edges_v2(Dl, Kp, L=Ll, plane_normals=Nf, max_edges=20)
print('local-fill provenance:', [(e['provenance'], round(e['raw_support_frac'], 2),
                                  round(e['local_fill_frac'], 2)) for e in el])
assert len(el) >= 1 and all(e['provenance'] == 'completed_local_fill' for e in el)

Hb, Wb = 400, 100
Db = np.full((Hb, Wb), 2.0, np.float32); Db[:, 50:] = 4.0
Lb = (Db > 3).astype(np.int32)
Kb = np.array([[300, 0, 50], [0, 300, 200], [0, 0, 1]], float)
eb, cb, infb = NEW.extract_edges_v2(Db, Kb, L=Lb, plane_normals=Nf, max_edges=20)
print('lossless ID test: edges', len(eb), 'id counts', [len(e['fit_px_ids']) for e in eb],
      'ancestry_px', [e['ancestry_px'] for e in eb])
assert any(len(e['fit_px_ids']) >= 200 and e['ancestry_px'] == len(e['fit_px_ids']) for e in eb)

fig, ax = plt.subplots(2, 3, figsize=(16, 8))
panels = [
    ('ground truth depth (occlusion two-surface)', Gt, 'turbo', None),
    ('observed depth (holes=0, stripe crosses boundary)', Dobs, 'turbo', None),
    ('old clean_depth: inpaint+median fills across edge', Dold, 'turbo', None),
    ('new repair: tiny consistent holes only; big/cross-edge unknown', np.where(valid_new, Dnew, np.nan), 'turbo', 'bad'),
    ('old fill error |D-Dgt| (band wrong fills visible)', err_old * (Dold > 0), 'inferno', 'magma'),
    ('new filled / unknown map (green=raw/filled, black=unknown)', np.where(valid_new, 1.0, 0.0), 'gray', 'gray'),
]
for a, (t, im, cm, _) in zip(ax.ravel(), panels):
    h = a.imshow(im, cmap=cm); a.set_title(t, fontsize=9); a.axis('off')
    plt.colorbar(h, ax=a, fraction=0.04)
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p02_depth_synthetic.png')

fig, ax = plt.subplots(figsize=(7, 3.8))
labels = ['old: cross-edge\nwrong fills', 'old: band holes\nfilled', 'new: band holes\nfilled', 'new: band holes\nunknown\npreserved']
vals = [stats['old_band_wrong'], stats['old_band_filled'], stats['new_band_filled'], stats['new_band_unknown']]
ax.bar(labels, vals, color=['#e6194b', '#f58231', '#3cb44b', '#4363d8'])
for i, v in enumerate(vals):
    ax.text(i, v + 1.5, str(v), ha='center')
ax.set_ylabel('hole pixels'); ax.set_title('Synthetic occlusion boundary: old smears across edge, new keeps unknown')
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p02_depth_bar.png')
"""))

# ---------------- P0-2 real pair1 ----------------
cells.append(nbf.v4.new_markdown_cell(r"""## P0-2 修复：pair1 真实深度图边提取 前后对比

旧 v1 `depth_edges.py`（inpaint+median、粗骨架、无真正 junction/桥接）；新 v2 `edge_depth_v2.py`（不跨边修孔、valid 法向、NMS 法向脊、crossing-number 真 junction、受限共线桥接、统一边/角点/uncertainty/provenance）。"""))
cells.append(nbf.v4.new_code_cell(r"""S = M.fit_planes_labels(Ls, Ds, Ks, max_planes=14)
T = M.fit_planes_labels(Lt, Dt, Kt, max_planes=14)
Ls_m = np.full_like(Ls, -1)
for pi, p in enumerate(S):
    for lab in p['labels']: Ls_m[Ls == lab] = pi
Lt_m = np.full_like(Lt, -1)
for pi, p in enumerate(T):
    for lab in p['labels']: Lt_m[Lt == lab] = pi
NS = np.stack([p['n'] for p in S]); NT = np.stack([p['n'] for p in T])

# equal timing scope: edges + corners (label/plane fitting excluded for both)
t0 = time.time(); es_old, inf_s_old = OLD.extract_depth_edges(Ds, Ks, L=Ls_m, plane_normals=NS, is_source=True); cs_old = OLD.edge_corners_depth(es_old, inf_s_old['Df'], Ks); t_so = time.time() - t0
t0 = time.time(); et_old, inf_t_old = OLD.extract_depth_edges(Dt, Kt, L=Lt_m, plane_normals=NT, is_source=False); ct_old = OLD.edge_corners_depth(et_old, inf_t_old['Df'], Kt); t_to = time.time() - t0
t0 = time.time(); es_new, cs_new, inf_s = NEW.extract_edges_v2(Ds, Ks, L=Ls_m, plane_normals=NS, is_source=True, view_ns='source_da3'); t_sn = time.time() - t0
t0 = time.time(); et_new, ct_new, inf_t = NEW.extract_edges_v2(Dt, Kt, L=Lt_m, plane_normals=NT, is_source=False, raw_valid=raw_valid_t, raw_depth=raw_t, view_ns='target_dense'); t_tn = time.time() - t0

def diag(edges, sk, corners, time_s, unknown_px=0, bridge_px=0):
    from scipy import ndimage as ndi
    lab, ncomp = ndi.label(sk, structure=np.ones((3, 3)))
    sizes = ndi.sum(sk, lab, range(1, ncomp + 1)) if ncomp else np.array([])
    cn = NEW.crossing_number(sk)
    return dict(skeleton_px=int(sk.sum()), n_components=int(ncomp),
                mean_comp_px=round(float(sizes.mean()), 1) if len(sizes) else 0.0,
                max_comp_px=int(sizes.max()) if len(sizes) else 0,
                endpoints=int((sk & (cn == 1)).sum()),
                junctions=int((sk & (cn >= 3)).sum()),
                n_edges=len(edges), n_B=sum(1 for x in edges if x['type'] == 'B'),
                n_C=sum(1 for x in edges if x['type'] == 'C'),
                n_P=sum(1 for x in edges if x['type'] == 'P'),
                mean_edge_len=round(float(np.mean([x['length'] for x in edges])), 2) if edges else 0.0,
                median_edge_len=round(float(np.median([x['length'] for x in edges])), 2) if edges else 0.0,
                n_corners=len(corners),
                bridge_px=int(bridge_px), unknown_px=int(unknown_px),
                time_s=round(time_s, 2))

rows = {
    'source OLD': diag(es_old, inf_s_old['skeleton'], cs_old, t_so),
    'source NEW': diag(es_new, inf_s['skeleton'], cs_new, t_sn, int(inf_s['unknown'].sum()), int(inf_s['bridge_mask'].sum())),
    'target OLD': diag(et_old, inf_t_old['skeleton'], ct_old, t_to),
    'target NEW': diag(et_new, inf_t['skeleton'], ct_new, t_tn, int(inf_t['unknown'].sum()), int(inf_t['bridge_mask'].sum())),
}
print(f"{'arm':12s} {'skpx':>6s} {'comp':>5s} {'meanC':>7s} {'maxC':>6s} {'end':>5s} {'junc':>5s} {'edges':>5s} {'B':>3s} {'C':>3s} {'medLen':>6s} {'corner':>6s} {'bridge':>6s} {'unk':>6s} {'s':>5s}")
for k, v in rows.items():
    print(f"{k:12s} {v['skeleton_px']:6d} {v['n_components']:5d} {v['mean_comp_px']:7.1f} {v['max_comp_px']:6d} {v['endpoints']:5d} {v['junctions']:5d} {v['n_edges']:5d} {v['n_B']:3d} {v['n_C']:3d} {v['n_P']:3d} {v['median_edge_len']:6.2f} {v['n_corners']:6d} {v['bridge_px']:6d} {v['unknown_px']:6d} {v['time_s']:5.2f}")
json.dump(rows, open('output/freereg_biedge/p02_edge_diag_pair1.json', 'w'), indent=1)
from collections import Counter as _Ctr
for nm, ee in [('source NEW', es_new), ('target NEW', et_new)]:
    prov = _Ctr(x['provenance'] for x in ee)
    raw_fr = [x.get('raw_support_frac', 1.0) for x in ee]
    print(f'{nm} provenance:', dict(prov), 'raw_support>=0.25:', sum(f>=0.25 for f in raw_fr), '/', len(ee),
          'median raw_frac:', round(float(np.median(raw_fr)), 3) if raw_fr else None)
"""))

cells.append(nbf.v4.new_code_cell(r"""# source old vs new skeleton overlay
ut = Kt[0, 0] * (Dt * 0)  # placeholder; compute target native pixel coords below
Hd, Wd = Dt.shape
vs = Dt > 0
yy, xx = np.mgrid[0:Hd, 0:Wd]
fig, ax = plt.subplots(2, 2, figsize=(18, 10.5))
# source old/new
for row, (sk_new, title, col) in enumerate([
        (inf_s_old['skeleton'], f"OLD source skeleton ({int(inf_s_old['skeleton'].sum())} px, {rows['source OLD']['n_corners']} corners)", '#ff3355'),
        (inf_s['skeleton'], f"NEW source skeleton ({int(inf_s['skeleton'].sum())} px, {rows['source NEW']['n_corners']} corners)", '#00e5ff')]):
    ax[row, 0].imshow(rgb)
    ys, xs = np.nonzero(sk_new)
    ax[row, 0].scatter(xs, ys, s=0.7, c=col)
    if row == 1:
        sk_s = inf_s['skeleton']
        ys2, xs2 = np.nonzero(sk_s & inf_s['d_sk']); ax[row, 0].scatter(xs2, ys2, s=0.7, c='#ffd700', label='skeleton B (depth jump)')
        ys2, xs2 = np.nonzero(sk_s & ~inf_s['d_sk']); ax[row, 0].scatter(xs2, ys2, s=0.7, c='#ff8c00', label='skeleton C/P (crease/label)')
        ax[row, 0].legend(fontsize=7, markerscale=4, loc='lower right')
    ax[row, 0].set_title(title, fontsize=10); ax[row, 0].axis('off')
# target old/new on derived depth-grid colors (cloud native plane scatter downsample)
sub = (slice(None, None, 1), slice(None, None, 1))
for row, (sk_new, title, col) in enumerate([
        (inf_t_old['skeleton'], f"OLD target skeleton ({int(inf_t_old['skeleton'].sum())} px, {rows['target OLD']['n_corners']} corners)", '#ff3355'),
        (inf_t['skeleton'], f"NEW target skeleton ({int(inf_t['skeleton'].sum())} px, {rows['target NEW']['n_corners']} corners)", '#00e5ff')]):
    # depth image turbo with skeleton overlay (clean readable)
    ax[row, 1].imshow(inf_t['Dc'] if row == 1 else inf_t_old['Df'], cmap='turbo')
    ys, xs = np.nonzero(sk_new)
    ax[row, 1].scatter(xs, ys, s=0.8, c=col)
    ax[row, 1].set_title(title, fontsize=10); ax[row, 1].axis('off')
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p02_pair1_edges.png')
"""))

cells.append(nbf.v4.new_code_cell(r"""# before/after continuity metrics + corners
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
cats = ['source OLD', 'source NEW', 'target OLD', 'target NEW']
cols = ['#e6194b', '#3cb44b', '#e6194b', '#3cb44b']
for k, (metric, title) in enumerate([('n_components', 'skeleton components (fewer = less fragmented)'),
                                     ('median_edge_len', 'median finite edge length (m)'),
                                     ('n_corners', 'corners (junction + intersection)')]):
    vals = [rows[c][metric] for c in cats]
    ax[k].bar(cats, vals, color=cols)
    ax[k].set_title(title, fontsize=10); ax[k].tick_params(axis='x', rotation=25)
    for i, v in enumerate(vals):
        ax[k].text(i, v * 1.02 + max(vals) * 0.01, f'{v:.1f}', ha='center', fontsize=8)
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p02_pair1_metrics.png')

# corners visualization new vs old
fig, ax = plt.subplots(2, 2, figsize=(18, 10.5))
ax[0, 0].imshow(rgb)
for c in cs_old:
    u = proj(c['x'], Ks); ax[0, 0].plot(u[0], u[1], 'o', mfc='none', mec='#e6194b', ms=7, mew=1.4)
ax[0, 0].set_title(f'OLD source corners ({len(cs_old)})', fontsize=10); ax[0, 0].axis('off')
ax[0, 1].imshow(rgb)
for c in cs_new:
    u = proj(c['x'], Ks)
    ts = set(c['types']); col = '#ffd700' if ts == {'C'} else ('#f58231' if 'C' in ts and 'B' in ts else '#3cb44b')
    ax[0, 1].plot(u[0], u[1], 'o', ms=4.5 + 1.0 * min(c['degree'], 4), mfc=col, mec='black', mew=0.5)
ax[0, 1].set_title(f'NEW source corners ({len(cs_new)}, color by type)', fontsize=10); ax[0, 1].axis('off')
for row, (cs_x, ttl) in enumerate([(ct_old, f'OLD target corners ({len(ct_old)})'),
                                    (ct_new, f'NEW target corners ({len(ct_new)})')]):
    ax[1, row].imshow(inf_t['Dc'] if row == 1 else inf_t_old['Df'], cmap='turbo')
    for c in cs_x:
        u = proj(c['x'], Kt)
        col = '#e6194b' if row == 0 else ('#ffd700' if set(c['types']) == {'C'} else '#3cb44b')
        ax[1, row].plot(u[0], u[1], 'o', ms=5 if row == 0 else 4.5 + 1.0*min(c['degree'],4),
                        mfc='none' if row == 0 else col, mec=col if row == 0 else 'black', mew=1.4 if row == 0 else 0.5)
    ax[1, row].set_title(ttl, fontsize=10); ax[1, row].axis('off')
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p02_pair1_corners.png')
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## P0-4 稀疏 target 点云支撑与精化（本轮新增）

目标侧点云非常稀疏：pair1 原始 target 深度 `10.depth.png` 只有 **11,312 / 307,200 = 3.7%** 有效像素；
上游 `dense.depth.png` 是 fill_in_fast 补全（并改写了 2,233 个原始有效像素 >15cm）。
因此 target 边提取结果全部是 `completed_upstream`，不能把补全边界直接当原始观测。

本轮在不使用 GT、不训练的前提下，用 **原始稀疏 target 点云** 做两件事：
1. **支撑验证**：对每条 dense-derived target 边，统计其 3D 管道（r=5cm）内的原始 target 点、沿边长度覆盖率和原始像素祖先；
2. **几何精化**：原始点足够（≥4）且方向一致（≤15°）时，用原始点 PCA 重拟合直线端点（不超出原端点 8cm）。
并把原始点局部 PCA 法向与边方向的兼容性纳入验证（局部平面 rms≤3cm 且 |n·u|≤0.5 的点占比 ≥0.7；管道 r=3cm）。另以 shuffled-depth 控制（打乱 raw 深度值破坏几何、保留像素/深度边缘分布）验证区分度。
未通过原始支撑的边保留但标 `raw_verified=False`；后续 P1 merge 只把 `raw_verified` / `raw_px_ids` / `raw_normal_consistency` 当可验证原始证据。"""))
cells.append(nbf.v4.new_code_cell(r"""# P0-4: target sparse raw point support & refinement
t0 = time.time()
et_sparse = ST.verify_edges_with_raw(et_new, raw_t, Kt, tube=0.03, min_pts=4,
                                      min_coverage=0.25, min_normal_consistency=0.7,
                                      frame_key=f'{scene}:{tgt}')
ver_sum = ST.summarize_raw_verification(et_sparse)
print('target raw point support:', json.dumps(ver_sum, indent=1),
      'time %.2fs' % (time.time() - t0))
# shuffled-depth control: destroy geometry while keeping raw pixel/depth marginals
ys_r, xs_r = np.nonzero(raw_t > 0); vals_r = raw_t[ys_r, xs_r]
ctrl = []
for sd in range(3):
    rng_c = np.random.default_rng(sd)
    raw_c = np.zeros_like(raw_t); raw_c[ys_r, xs_r] = vals_r[rng_c.permutation(len(vals_r))]
    vc = ST.summarize_raw_verification(ST.verify_edges_with_raw(
        et_new, raw_c, Kt, tube=0.03, min_pts=4, min_coverage=0.25,
        min_normal_consistency=0.7))
    ctrl.append(vc['verified'])
print('shuffled-depth control verified:', ctrl, 'mean', round(float(np.mean(ctrl)), 1))
ct_sparse = ST.verify_corners_with_raw(ct_new, raw_t, Kt, radius=0.05, k=6, frame_key=f'{scene}:{tgt}')
print('target corners raw support: verified %d/%d' % (
    sum(c['raw_verified'] for c in ct_sparse), len(ct_sparse)),
    [(c['raw_support_pts'], c['raw_verified']) for c in ct_sparse])
for e in et_sparse:
    print('  id=%2d type=%s len=%.2f raw_pts=%2d cov=%.2f verified=%s refined=%s' % (
        e['id'], e['type'], e['length'], e['raw_support_pts'], e['raw_coverage'],
        e['raw_verified'], e['raw_geometry_refined']))

# structural raw type checks: plane-internal fake C must NOT verify; B must
# show raw depth separation across sides; empty raw cloud must be safe
_e_fake = dict(id=0, type='C', p0=np.array([-.2, 0, 1.]), p1=np.array([.2, 0, 1.]),
               u=np.array([1., 0, 0]), length=.4, sigma=.03)
_Hf, _Wf = 120, 160
_Kf = np.array([[240, 0, 80], [0, 240, 60], [0, 0, 1]], float)
_rngf = np.random.default_rng(0)
_rawf = np.zeros((_Hf, _Wf), np.float32)
_yyf = _rngf.integers(20, 100, 600); _xxf = _rngf.integers(20, 140, 600)
_rawf[_yyf, _xxf] = 1.0
_vf = ST.verify_edges_with_raw([_e_fake], _rawf, _Kf)[0]
print('plane-internal fake C verified:', _vf['raw_verified'], 'type_ok:', _vf['raw_type_ok'])
assert not _vf['raw_verified'] and not _vf['raw_type_ok']
# clustered 3mm support must fail span criterion
_Pc = np.array([[0.125, 0, 2.], [.126, 0, 2.], [.127, 0, 2.], [.128, 0, 2.]])
_RNc = np.tile(np.array([0, 0, 1.]), (4, 1)); _RFc = np.ones(4, bool)
_stc = ST._support_stats(_Pc, _RNc, _RFc, np.zeros(4, int), np.zeros(4, int),
                         np.array([0., 0, 2.]), np.array([1., 0, 0]), 1.0, 0.03)
print('3mm cluster span/gap/coverage:', round(_stc['span'], 3),
      round(_stc['max_gap'], 2), _stc['coverage'])
assert _stc['span'] < 0.25 and _stc['max_gap'] > 0.5
# empty raw cloud returns initialized unverified records
_ve = ST.verify_edges_with_raw([_e_fake], np.zeros((_Hf, _Wf), np.float32), _Kf)[0]
assert _ve['raw_verified'] is False and _ve['raw_support_pts'] == 0
# B: parallel planes pass, same plane fails
_Hb, _Wb = 160, 200
_Kb2 = np.array([[300, 0, 100], [0, 300, 80], [0, 0, 1]], float)
_rngb = np.random.default_rng(0); _rawb = np.zeros((_Hb, _Wb), np.float32)
_yb = _rngb.integers(20, 140, 400); _xb_left = _rngb.integers(20, 100, 200); _xb_right = _rngb.integers(100, 180, 200)
_rawb[_yb[:200], _xb_left] = 2.0; _rawb[_yb[200:], _xb_right] = 4.0
_p0b = np.array([0., -.2, 2.]); _p1b = np.array([0., .2, 2.])
_ub = (_p1b - _p0b) / np.linalg.norm(_p1b - _p0b)
_eb = dict(type='B', p0=_p0b, p1=_p1b, u=_ub, length=np.linalg.norm(_p1b - _p0b))
_Pb, _yb2, _xb2 = ST.raw_target_points(_rawb, _Kb2); _RNb, _RFb = ST.raw_point_normals(_Pb)
_okb, _infob = ST._raw_type_supported(_eb, _Pb, _RNb, _RFb, _yb2, _xb2, _rawb, _Kb2)
_rawb_same = np.zeros_like(_rawb); _rawb_same[_yb[:200], _xb_left] = 2.0; _rawb_same[_yb[200:], _xb_right] = 2.0
_Pbs, _ybs, _xbs = ST.raw_target_points(_rawb_same, _Kb2); _RNs, _RFs = ST.raw_point_normals(_Pbs)
_oks, _infos = ST._raw_type_supported(_eb, _Pbs, _RNs, _RFs, _ybs, _xbs, _rawb_same, _Kb2)
print('B raw type check: parallel=%s gap=%.2f, same_plane=%s' % (_okb, _infob.get('side_depth_gap', 0), _oks))
assert _okb and not _oks

fig, ax = plt.subplots(2, 2, figsize=(17, 10))
ax[0, 0].imshow(raw_t, cmap='turbo'); ax[0, 0].set_title('raw sparse target depth (3.7% valid)'); ax[0, 0].axis('off')
ax[0, 1].imshow(Dt, cmap='turbo'); ax[0, 1].set_title('upstream dense fill (baseline input)'); ax[0, 1].axis('off')
# dense skeleton colored by raw verification
ax[1, 0].imshow(Dt, cmap='turbo')
ys_s, xs_s = np.nonzero(inf_t['skeleton'])
ax[1, 0].scatter(xs_s, ys_s, s=0.8, c='#ffd700')
for e in et_sparse:
    col = '#3cb44b' if e['raw_verified'] else '#e6194b'
    p0 = np.asarray(e['p0']); p1 = np.asarray(e['p1'])
    u0 = (Kt[0,0]*p0[0]/p0[2]+Kt[0,2], Kt[1,1]*p0[1]/p0[2]+Kt[1,2])
    u1 = (Kt[0,0]*p1[0]/p1[2]+Kt[0,2], Kt[1,1]*p1[1]/p1[2]+Kt[1,2])
    ax[1,0].plot([u0[0],u1[0]],[u0[1],u1[1]], '-', lw=1.4, c=col)
ax[1,0].set_title('target edges: green=raw-verified, red=low raw support'); ax[1,0].axis('off')
# refined vs original: show displacement of midpoints in pixels
ax[1, 1].imshow(Dt, cmap='turbo')
for e0, e1 in zip(et_new, et_sparse):
    p = np.asarray(e0['p0']); q = np.asarray(e0['p1'])
    u0 = (Kt[0,0]*p[0]/p[2]+Kt[0,2], Kt[1,1]*p[1]/p[2]+Kt[1,2])
    u1 = (Kt[0,0]*q[0]/q[2]+Kt[0,2], Kt[1,1]*q[1]/q[2]+Kt[1,2])
    ax[1,1].plot([u0[0],u1[0]],[u0[1],u1[1]], '-', lw=0.8, c='#ffffff', alpha=0.6)
    if e1['raw_geometry_refined']:
        p = np.asarray(e1['p0']); q = np.asarray(e1['p1'])
        u0 = (Kt[0,0]*p[0]/p[2]+Kt[0,2], Kt[1,1]*p[1]/p[2]+Kt[1,2])
        u1 = (Kt[0,0]*q[0]/q[2]+Kt[0,2], Kt[1,1]*q[1]/q[2]+Kt[1,2])
        ax[1,1].plot([u0[0],u1[0]],[u0[1],u1[1]], '-', lw=1.2, c='#00e5ff')
ax[1,1].set_title('white=before dense edges, cyan=raw-point refined geometry'); ax[1,1].axis('off')
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p04_target_sparse.png')
"""))

cells.append(nbf.v4.new_code_cell(r"""# P0-4 multi-pair diagnostic on frozen dev split (target side only; no GT used)
from PIL import Image as _PILImage
dev_rows = []
for _idx in [3473, 3640, 3853]:
    _e = BF.load_cache_pair('full', _idx)
    _scene, _src, _tgt = _e['pair']
    _rawp = root / 'data/scannet' / _scene / 'query' / f'{_tgt}.depth.png'
    _densep = root / 'data/scannet' / _scene / 'query' / f'{_tgt}.dense.depth.png'
    _labp = root / 'output/freereg_creasepnp/edgeviz' / f'tgt_labels_{_scene}_{_tgt}.npz'
    if not (_rawp.exists() and _densep.exists() and _labp.exists()):
        print('skip missing assets', _scene, _src, _tgt); continue
    _raw = np.array(_PILImage.open(_rawp)).astype(np.float32) / 1000.0
    _Dt = np.array(_PILImage.open(_densep)).astype(np.float32) / 1000.0
    _Dt[_Dt < 0.05] = 0
    _Lt = np.load(_labp)['L']
    _Ks, _Kt = BF.load_camera_intrinsics(_scene, _src, _tgt, (968, 1296), (480, 640))
    _Tp = M.fit_planes_labels(_Lt, _Dt, _Kt, max_planes=14)
    _Ltm = np.full_like(_Lt, -1)
    for _pi, _pp in enumerate(_Tp):
        for _lab in _pp['labels']:
            _Ltm[_Lt == _lab] = _pi
    _NT = np.stack([_pp['n'] for _pp in _Tp])
    _t0 = time.time()
    _et, _ct, _it = NEW.extract_edges_v2(_Dt, _Kt, L=_Ltm, plane_normals=_NT,
                                         raw_valid=_raw > 0, raw_depth=_raw,
                                         view_ns='target_dense')
    _t1 = time.time()
    _et2 = ST.verify_edges_with_raw(_et, _raw, _Kt)
    _vs = ST.summarize_raw_verification(_et2)
    _row = dict(scene=_scene, pair=f'{_src}->{_tgt}',
                raw_valid_pct=round(float((_raw > 0).mean() * 100), 1),
                dense_valid=int((_Dt > 0).sum()),
                overwritten_gt15cm=int(((_raw > 0) & (np.abs(_Dt - _raw) > 0.15)).sum()),
                edges=len(_et), verified=_vs['verified'], refined=_vs['refined'],
                corners=len(_ct), time_s=round(_t1 - _t0, 2))
    dev_rows.append(_row)
    print(_row)
_clean = [r for r in dev_rows]
if _clean:
    print('dev aggregate: verified %d/%d (%.1f%%), refined %d' % (
        sum(r['verified'] for r in _clean), sum(r['edges'] for r in _clean),
        100.0 * sum(r['verified'] for r in _clean) / sum(r['edges'] for r in _clean),
        sum(r['refined'] for r in _clean)))
"""))

# ---------------- P0-3 ----------------
cells.append(nbf.v4.new_markdown_cell(r"""## P0-3 修复：尺度多峰估计 + 全局假设（合成验证）

- 旧：默认 `s=1`，或单一众数硬压。
- 新：首次 warp 前，从**未引导**兼容结构对应的成对距离比构造加权分布，保留多峰/峰宽/支持度（`scale_peaks`）；合成单尺度和双峰尺度测试验证。
- 全局位姿：稀疏兼容图上定预算 RANSAC + Umeyama 估计 (R,t,s)，尺度必须落在峰值区间内，保留 top-K 假设；无 GT 进方法。"""))
cells.append(nbf.v4.new_code_cell(r"""# old pilot scale distribution (old extractor corners) vs new multi-peak estimator (new corners)
t0 = time.time()
es_oldp = M.extract_edges(S, Ls, Ds, Ks, rgb=rgb, is_source=True)
et_oldp = M.extract_edges(T, Lt, Dt, Kt, rgb=None, is_source=False)
CS_old = M.extract_corners(S, es_oldp, is_source=True)
CT_old = M.extract_corners(T, et_oldp, is_source=False)
r_old, w_old, _ = G.pairwise_scale_samples(CS_old, CT_old, topk=10, max_cost=0.85)
print('old corners', len(CS_old), len(CT_old), 'ratio samples', len(r_old))
# new estimator on new corners: cap to top 45 corners per side for speed (same for old? old all)
pk_new = G.scale_peaks(cs_new, ct_new, topk=10, max_cost=0.85)
print('new scale distribution: samples', pk_new['n_samples'],
      'peaks', [(round(p['center'], 3), round(p['sigma'], 3), round(p['rel_support'], 2)) for p in pk_new['peaks']])

fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
bins = np.linspace(0.5, 1.5, 51); centers = 0.5 * (bins[:-1] + bins[1:])
if len(r_old):
    ho, _ = np.histogram(r_old, bins=bins, weights=w_old)
    ax[0].bar(centers, ho / max(ho.max(), 1e-9), width=bins[1]-bins[0], color='#888888', alpha=0.8)
    mode = centers[int(np.argmax(ho))]
    ax[0].axvline(mode, color='#e6194b', ls='--', lw=2, label=f'old single mode={mode:.2f}')
    ax[0].legend(fontsize=8)
ax[0].set_title('OLD pilot: single-mode ratio histogram (assumed s~1)', fontsize=10)
ax[0].set_xlabel('ratio  ||x_si-x_sk|| / ||x_tj-x_tl||'); ax[0].set_ylabel('normalized weight')

if pk_new.get('peaks'):
    ax[1].plot(pk_new['centers'], pk_new['dens'] / max(pk_new['dens'].max(), 1e-9),
               color='#4363d8', lw=1.8, label='weighted smoothed density')
    for p in pk_new['peaks']:
        ax[1].axvline(p['center'], color='#3cb44b', ls='--', lw=1.6)
        ax[1].text(p['center'], 1.02, f"peak {p['center']:.2f}\n±{p['sigma']:.2f} (support {p['rel_support']:.2f})",
                   ha='center', fontsize=7)
    ax[1].legend(fontsize=8)
ax[1].set_title('NEW: unguided multi-peak scale distribution (pair1)', fontsize=10)
ax[1].set_xlabel('ratio D_s / D_t'); ax[1].set_ylabel('normalized density')
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p03_scale.png')

syn1 = G.synthetic_scale_pose_test()
syn2 = G.synthetic_bimodal_scale_test()
# range-endpoint peak test (strong peak at 0.31 must not be hidden by 1.2)
A0 = np.array([[0,0,2],[1,0,2],[0,1,2],[0,0,3.]])
A1 = np.array([[10,0,2],[11,0,2],[10,1,2.]])
B0 = A0 / .31
B1 = (A1 - [10,0,0]) / 1.2 + [1000,0,0]
CS_e, CT_e = [], []
for i, x in enumerate(np.vstack([A0, A1])):
    CS_e.append(dict(x=x, types=['C'], angles=[20*i], dihedrals=[], dirs=[], degree=1, sup=1, edge_ids=[]))
for i, x in enumerate(np.vstack([B0, B1])):
    CT_e.append(dict(x=x, types=['C'], angles=[20*i], dihedrals=[], dirs=[], degree=1, sup=1, edge_ids=[]))
pk_e = G.scale_peaks(CS_e, CT_e, topk=10, max_cost=.1)
print('endpoint-peak test peaks:', [round(p['center'], 3) for p in pk_e['peaks']])
assert any(abs(p['center'] - .31) < 0.03 for p in pk_e['peaks'])
print('synthetic single-scale:', json.dumps(syn1, indent=1))
print('synthetic bimodal:', json.dumps(syn2, indent=1))
"""))

cells.append(nbf.v4.new_code_cell(r"""# P0-3 summary figure: synthetic scale/pose recovery + bimodal peak retention
syn1 = G.synthetic_scale_pose_test()
syn2 = G.synthetic_bimodal_scale_test()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.0))
ax[0].bar(['true ratio', 'estimated peak', 'recovered target/source s'],
          [syn1['true_ratio_ds_over_dt'], syn1['peaks'][0], syn1['best_scale']],
          color=['#999999', '#4363d8', '#3cb44b'])
for i, v in enumerate([syn1['true_ratio_ds_over_dt'], syn1['peaks'][0], syn1['best_scale']]):
    ax[0].text(i, v + 0.02, f'{v:.3f}', ha='center')
ax[0].set_title('Synthetic single-scale: scale & pose recovered\n'
                f"RRE={syn1['rre_deg']:.2f}°, RTE={syn1['rte_m']:.3f} m, inliers={syn1['n_inlier']}", fontsize=9)
ax[1].bar(['true r1', 'true r2', 'peak 1', 'peak 2'],
          [syn2['true_ratios'][0], syn2['true_ratios'][1]] + (syn2['peaks'][:2] + [0,0])[:2],
          color=['#999999', '#999999', '#4363d8', '#3cb44b'])
ax[1].set_title('Synthetic bimodal: multi-peak retained\n%d peaks found' % syn2['n_peaks'], fontsize=9)
plt.tight_layout(); _show(fig, 'idea-stage/figures/biedge_repair_p03_synthetic.png')
print('P0-1/2/3 repairs demonstrated. P1 two-branch cross-modal extraction + ancestry-dedup merge: next stage.')
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 修复清单与状态

| 项 | 修复内容 | 本 notebook 证据 |
|---|---|---|
| P0-1 点 Kabsch | 未去质心 → 中心化 `kabsch_points`；法向保留 Wahba；Sim(3) Umeyama | 合成 71°→0°；库函数测试通过 |
| P0-1 评测 split | 旧相邻帧 split 恒等 RR 22/24；新非相邻大基线 split（资产+帧间隔+运动规则+场景 holdout）恒等 0/8 | 图 + manifest |
| P0-1 隔离评测 | `eval_protocol.py`：RR（弃配失败）/RRE/RTE/IR（0.15m+15°）/FPS；raw/final 分开，GT 只 eval | 模块独立 |
| P0-2 深度修复 | 不跨遮挡边 inpaint/median；局部一致小孔才填，否则 unknown | 合成跨边错误填充 26→0（unknown 87） |
| P0-2 边提取 v2 | 清理深度平面标签为主支撑；valid 25px 法向用于二面角/类型/置信度辅助；真 crossing-number junction；受限共线桥接；统一 schema | pair1 源/目标骨架、段、角点对比 |
| P0-4 sparse target | 原始稀疏点云管道验证 target 边 + 原始点局部法向/平面兼容 + PCA 精化；未验证标 raw_verified=False | raw coverage / raw_pts / normal_consistency / refined 图与表 |
| P0-3 尺度多峰 | 未引导兼容对应距离比 → 加权密度 → 多峰保留；合成单尺度/双峰测试 | 图 + 数值 |
| P0-3 全局 H | 兼容图稀疏 + 定预算 RANSAC + Umeyama (R,t,s) + 峰值区间约束 | 合成 RRE/RTE/scale 恢复 |

**Codex 评审后已补修**：评测接口（similarity T 分解、NaN/方向检查、manifest 完整性、raw/final 分离、micro/macro IR）；输入 provenance（raw 稀疏 mask 保留，dense 上游补全标 completed_upstream 而非 observed_raw）；B 边不再被法向夹角<8° 删除；大孔不侵蚀、桥接检查整条路径；角点外推收窄；per-pair 标定内参；加权 Kabsch 质心；速度热点向量化。

**仍未完成（P1，下一步）**：两条跨模态分支（T→S / R→T）与原始证据祖先去重合并的真实解码器实现；全流程 FPS 优化（当前边提取仍远慢于预算，且含 DA3/平面拟合/分支/合并）。"""))

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, NB_PATH)
print('notebook written', NB_PATH)
