"""Draw the actual crossswap control-variant experiment flow before running."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'idea-stage/figures/swap4l_variants_flow.png'


def box(ax, x, y, w, h, title, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle='round,pad=0.012,rounding_size=0.02',
                 linewidth=1.4, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h - 0.045, title, ha='center', va='top',
            fontsize=9.4, weight='bold', color='#17375e')
    ax.text(x + w / 2, y + (h - .085) / 2, '\n'.join(lines), ha='center',
            va='center', fontsize=7.8, color='#1d1d1d', linespacing=1.25)


def arrow(ax, p0, p1, c='#555555'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=11,
                                 linewidth=1.3, color=c, shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(17, 9.6))
ax.set_xlim(0, 1); ax.set_ylim(-0.06, 1); ax.axis('off')
ax.text(.5, .975, 'SwapView-4L: crossswap mechanism-control variants (F0 frozen 56 pairs; training-free)',
        ha='center', va='top', fontsize=14.2, weight='bold')
ax.text(.5, .94,
        'Same frozen candidates and original IDs; vary only normal alignment, fixed structural weight, sample density or intrinsic kNN; GT is offline metrics only',
        ha='center', va='top', fontsize=9.0, color='#555')

box(ax, .02, .75, .22, .15, 'Frozen inputs (no GT in scoring)',
    ['dev56 56 pairs x 13 unique candidates', 'source RGB + DA3 D_s, K_s', 'target cloud Q, K_t',
     'candidate T_s2t from prior 3L pool', 'fixed source/target sample IDs, seed=0'],
    '#eef4ff', '#315a9a')
box(ax, .27, .75, .20, .15, 'Fixed original geometry (once)',
    ['source C_s = BP(D_s,K_s)', 'target Q original points',
     '3D kNN PCA: unit normal n', 'planarity w=(l1-l0)/l2 in [0,1]',
     'camera-facing sign; no per-candidate recompute'],
    '#f4effb', '#6a4a9a')
box(ax, .50, .75, .22, .15, 'Candidate-conditioned visibility only',
    ['render T^-1 Q in source camera', 'render T C_s in target camera',
     'raw z-buffer radius=2; winner original ID',
     'v_i,v_j = 0/1; no splat mass duplication', 'no hole fill in F0 controls'],
    '#fff5e8', '#a96b1d')
box(ax, .75, .75, .23, .15, 'Variant knobs (one at a time)',
    ['normal: undirected |n.m| vs directed max(n.m,0)',
     'weight: uniform 1 vs fixed planarity w_i w_j(no floor)',
     'density: fixed 100/200/400 samples per cloud',
     'intrinsic kNN: k=12/24/48 (normal/weight re-estimated once)'],
    '#eef8f4', '#2f7a5c')

box(ax, .04, .42, .36, .24, 'Pairwise crossswap kernel (per visible original ID pair)',
    ['k_ij = 0.5*(k1_ij + k2_ij), symmetric anisotropic Welsch',
     'log k1/log k2 = -0.5[(r_n/sigma_g)^2 + r_t^2/sigma_t^2] + log(0.2+0.8 align^2)',
     'r_n uses target normal, r_t tangent residual; k1/k2 swap normal source',
     'log k = logaddexp(log k1, log k2) - log 2; align=|n.m| or max(n.m,0)',
     'planarity variant: multiply fixed w_i w_j (zero excluded, no floor)'],
    '#f0f7ff', '#315a9a')
box(ax, .45, .42, .25, .24, 'Fixed-denominator log-likelihood',
    ['logL_cross = log( sum_{i in vis_t, j in vis_s} k_ij * w_i w_j )',
     '             - log(N_t * N_s)',
     'N_t=N_s=fixed sample count; uniform mass m=1/N',
     'visibility only masks pairs; empty visible -> -inf',
     'no visible-count renormalization; no NN denominator'],
    '#f0f7ff', '#315a9a')
box(ax, .75, .42, .23, .24, 'Selection + offline evaluation',
    ['select argmax_T logL_cross(T) per pair',
     'GT never enters selection',
     'unified eval_ours_pair: RR / RRE / RTE / bad_pose',
     'paired W/L/T vs orig and F0 crossswap',
     'report per-stage wall/cross timing; no end-to-end FPS claim'],
    '#eef8f4', '#2f7a5c')

box(ax, .10, .16, .34, .16, 'Arms actually run (fixed 56/728 pool)',
    ['F0 undirected+uniform reused (fix_v2)',
     'main: directed; planarity; density 100/200; kNN 12/48',
     'post-hoc exploratory: density600; directed+planarity',
     'all same original ID domain/seed; density arms nested fixed samples',
     'each arm selects argmax crossswap log only'],
    '#edf2fb', '#3b5f9a')
box(ax, .50, .16, .40, .16, 'Interpretation guardrails',
    ['diagnostic only; no fixed-weight/threshold/kernel-scale tuning',
     'weight/visibility are structural attributes, not new evidence mass',
     'no claim that a variant solves crossswap mechanism if not stable',
     'no default change; F1/F2 and full subset D4/D5 remain separate'],
    '#fff8ee', '#9a6a2f')

box(ax, .20, .028, .60, .068, 'Output',
    ['variant JSON: per-pair selected metrics + paired W/L/T vs orig / F0 crossswap; fixed denominator incl errors; compare, do not cherry-pick'],
    '#f4f4f4', '#666666')

arrow(ax, (.24, .825), (.27, .825))
arrow(ax, (.47, .825), (.50, .825))
arrow(ax, (.72, .825), (.75, .825))
arrow(ax, (.61, .75), (.40, .66))
arrow(ax, (.61, .75), (.57, .66))
arrow(ax, (.40, .42), (.45, .54))
arrow(ax, (.57, .54), (.75, .54))
arrow(ax, (.27, .40), (.27, .32))
arrow(ax, (.70, .40), (.70, .32))
arrow(ax, (.27, .16), (.35, .096))
arrow(ax, (.70, .16), (.65, .096))
ax.text(.02, -0.025,
        'F0 control protocol: source/target original IDs fixed; intrinsic normals/weights fixed once in native frames and rotated by T; points T^-1 q_i and R^T n_i plus visibility depend on T. Uniform mass m=1/N; no training/threshold/GT inference.',
        ha='left', va='bottom', fontsize=7.7, color='#333')
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=170, bbox_inches='tight', facecolor='white')
print('saved', OUT)
