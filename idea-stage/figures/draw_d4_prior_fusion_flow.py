import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

fig, ax = plt.subplots(figsize=(17.4, 9.8))
ax.set_xlim(0, 17.4); ax.set_ylim(0, 9.8); ax.axis('off')

def box(x, y, w, h, t, fc, fs=6.9, ec='#333'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec=ec, lw=1.15))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs)

def arr(x1, y1, x2, y2, l=None, color='#222'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=1.4, color=color))
    if l:
        ax.text((x1+x2)/2, (y1+y2)/2, l, fontsize=6.2, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.12', fc='white', ec='none', alpha=.92))

ax.text(0.25, 9.52, 'D4-PriorFusion: SP priors initialize D4 DE search; unified D4 refinement; D5 sole final selector',
        fontsize=12.0, weight='bold')
ax.text(0.25, 9.16, 'Training-free / GT-free inference / no threshold classification / no dataset branch / only two original structural fields / no M_dual weights',
        fontsize=7.6, color='#333')

# Input
box(0.25, 4.35, 2.80, 3.55,
    'INPUT (one pair)\nsource DA3 depth Ds\ntarget cloud Q\nintrinsics K, H, W\ninference manifest\nGT NEVER read in inference',
    '#dbeafe', 6.9)

# Two fields
box(3.40, 5.05, 3.10, 2.85,
    'D1-D3 STRUCTURE FIELDS\n(original two only)\nS_s: structural_cache/src\n  point_cache_2500\n  P_s, N_s, w_s (2500 pts)\nS_t: structural_cache/\n  tgt_conf_adap_v2\n  filled_target_field\n  P_t, N_t, w_t (2500 pts)',
    '#dcfce7', 6.7)

# D4 outer
ax.add_patch(Rectangle((6.85, 1.65), 5.35, 6.45, fill=False, ls='--', lw=1.45, ec='#1d4ed8'))
ax.text(6.98, 7.78, 'D4-PriorFusion: one unified search / refinement pipeline', fontsize=8.6, weight='bold', color='#1d4ed8')

box(7.05, 6.05, 4.95, 1.55,
    'SP prior hypotheses -> D4 initial population ONLY\n  normal-prior rotations: 64 starts, exp(kappa*(dot^2-1)),\n    kappa=10, 200 unit normals (sign-normalized), 60 steps\n  FFT correlation peaks: voxel .10m, sigma .8, normal_w=2,\n    +/-2m, 8 diverse peaks/R -> <=512 prior poses\n  no prior pool / no prior ICP / no prior quota',
    '#ede9fe', 6.35)

box(7.05, 4.35, 4.95, 1.50,
    'D4 Stage-1 expanded DE search\n  seeds=(0,1,2,3) x sigmas=(.20,.12) = 8 runs\n  each run population: identity + random +\n  INIT_PRIOR_SLOTS=30 slots from prior poses (same budget\n  control D4_INIT_RAND uses random poses in same slots)\n  ContinuousObjective(search); raw + weighted ICP/Umeyama',
    '#e0e7ff', 6.55)

box(7.05, 2.60, 4.95, 1.55,
    'Unified refinement + candidate pool (D4 output)\n  DE raw + ICP refined + identity\n  top stage2_top=4 by D4 sel -> Stage2 translation DE\n  numeric dedup rtol=0, atol=1e-9; full pool (no n_cand_top=20 cut)\n  BASE 13 / EXP & MAIN <=21 candidates\n  every candidate handed to D5 (no source quota)',
    '#dbeafe', 6.45)

# D5 / output
box(12.55, 5.35, 2.35, 2.5,
    'D5: SOLE FINAL SELECTOR\nscore all unique candidates:\nD5(T)=s_sel+0.05*s_search\ns_sel n=400,w_exp=2,w_floor=0\ns_search n=350,w_exp=1,w_floor=.3\nsg=.15, st=.40\nargmax first -> original T\n(no M_dual / 7-channel / extra weights)',
    '#fef3c7', 6.3)

box(12.55, 3.45, 2.35, 1.45,
    'OUTPUT\nsingle T_i2c\nfrom D4 pool\nunchanged\nno post-selection refine',
    '#fee2e2', 6.9)

box(15.25, 5.35, 1.85, 2.5,
    'OFFLINE\nGT EVALUATOR\n(separate)\nreads pose file\n+ GT manifest\nfixed denominator\nAGENTS v2 pose-only',
    '#fce7f3', 6.6)

box(6.95, 0.30, 5.1, 1.08,
    'Removed vs old E2E-DensePool-Mdual: dense_source_grid + raw_target_field;\nseparate SP branch / sp_raw+sp_filled / FixedSourceViewObjective; rot+nn channels;\nM_dual zscore and weights (3,4,4,2,2,2,1); independent anchor stream.',
    '#f1f5f9', 6.15)

box(12.55, 0.30, 4.55, 2.35,
    'Contract checks before metrics\n- only S_s + S_t loaded (no extra fields)\n- normal unit/sign + zero normal handling\n- local nonnegative weight norm; frozen D5 semantics unchanged\n- FFT translation sign + SE(3) direction synthetic test\n- dtype/update/seed/RNG frozen; no GT in inference\n- D4_BASE != current default (5-channel StructBank-MEV)\n  != historical 7-channel M_dual',
    '#f1f5f9', 6.25)

# Arrows: actual execution order
arr(3.05, 6.25, 3.40, 6.45, 'Ds, Q, K')
arr(6.50, 6.55, 6.85, 6.85, 'same two caches')
arr(6.50, 6.15, 7.05, 6.85, 'prior via same caches')
arr(9.52, 6.05, 9.52, 5.85, 'initial population only')
arr(9.52, 4.35, 9.52, 4.15, 'raw + ICP refined')
arr(12.00, 3.35, 12.55, 6.45, 'all D4 candidates -> D5')
arr(14.90, 6.45, 15.25, 6.45, 'pose only')
arr(13.72, 5.35, 13.72, 4.90, 'orig T')
arr(14.90, 4.25, 15.25, 5.75, 'T + GT', color='#990000')

plt.tight_layout()
out = 'idea-stage/figures/d4_prior_fusion_flow.png'
plt.savefig(out, dpi=180, bbox_inches='tight')
print('saved', out)
