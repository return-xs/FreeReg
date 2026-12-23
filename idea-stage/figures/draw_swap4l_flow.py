"""Draw the actual four-likelihood (4L) experiment flow before running pilots."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'idea-stage/figures/swap4l_flow.png'


def box(ax, x, y, w, h, title, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle='round,pad=0.012,rounding_size=0.02',
                 linewidth=1.4, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h - 0.05, title, ha='center', va='top',
            fontsize=9.7, weight='bold', color='#17375e')
    ax.text(x + w / 2, y + (h - .09) / 2, '\n'.join(lines), ha='center',
            va='center', fontsize=7.9, color='#1d1d1d', linespacing=1.25)


def arrow(ax, p0, p1, c='#555555'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=11,
                                 linewidth=1.3, color=c, shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(17, 9.8))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
ax.text(.5, .975, 'SwapView-4L: four candidate likelihoods + experiment selection (training-free)',
        ha='center', va='top', fontsize=14.5, weight='bold')
ax.text(.5, .94,
        'L_orig + two same-view cross-source terms + one cross-view swapped-field consistency; select subset by frozen-pool diagnostics, not fixed weights',
        ha='center', va='top', fontsize=9.2, color='#555')

box(ax, .02, .77, .20, .13, 'Inputs (no GT)',
    ['source RGB + DA3 D_s, K_s', 'target cloud Q, K_t', 'candidate T_s2t',
     'source cloud C_s = BP(D_s,K_s)'], '#eef4ff', '#315a9a')
box(ax, .25, .77, .22, .13, 'Native obs (fixed queries)',
    ['O_s = F(D_s,K_s)', 'O_t = F(raw ZB(Q,K_t),K_t)',
     'same observed/evidence policy', 'raw z-buffer; F1 fill: estimation only'],
    '#eef8f4', '#2f7a5c')
box(ax, .50, .77, .22, .13, 'Swap renders at T',
    ['A = O_{t->s} = F(ZB(T^-1 Q,K_s))', 'B_t = O_{s->t} = F(ZB(T C_s,K_t))',
     'keep winner/point IDs', 'raw z-buffer; fill F0/F1/F2 separable'],
    '#fff5e8', '#a96b1d')
box(ax, .75, .77, .23, .13, 'Intrinsic ID-anchored source',
    ['sample original IDs fixed mass m_i', 'intrinsic normals/attrs once',
     'intrinsic attrs once; T transforms pts/normals + visibility', 'no mass duplication'],
    '#f4effb', '#6a4a9a')

box(ax, .07, .46, .18, .22, 'L1: L_orig (native)',
    ['fixed O_s queries vs O_t', 'fwd + bwd continuous kernel',
     'log domain; fixed denominators', 'raw F0 baseline comparable'],
    '#edf2fb', '#3b5f9a')
box(ax, .28, .46, .18, .22, 'L2: L_srcview',
    ['fixed O_s queries vs A(T)', 'RGB view sees target cloud',
     'same-camera continuous kernel', 'sparse target coverage disclosed'],
    '#edf2fb', '#3b5f9a')
box(ax, .49, .46, .18, .22, 'L3: L_tgtview',
    ['fixed O_t queries vs B_t(T)', 'pcd view sees source RGB cloud',
     'same tangent plane kernel', 'source DA3 not ground truth'],
    '#edf2fb', '#3b5f9a')
box(ax, .70, .46, .26, .22, 'L4: L_crossswap (ID-anchored 3D)',
    ['A_s = T^-1 Q_sample (visible from src)', 'B_s = C_s_sample (visible from tgt)',
     'fixed mass m_i,m_j; symmetric Welsch kernel', 'L_swap = sum vis_i vis_j m_i m_j k_ij',
     'no grid average / no NN denominator'], '#f0f7ff', '#315a9a')

box(ax, .05, .17, .30, .20, 'Subset scoring (pre-registered)',
    ['for S subset of {orig,srcview,tgtview,crossswap}',
     'J_S^a = (1/|S|) sum_{v in S} log L_v^a',
     'D5_S(T) = J_S^sel + J_S^search, a in {sel,search}',
     'no zscore / no fixed cross-view weights'], '#eef8f4', '#2f7a5c')
box(ax, .40, .17, .26, .20, 'Frozen-pool comparison',
    ['existing dev56 candidate pools', 'all subsets 2^4-1 (15 arms)',
     'same candidates / same validity rules', 'orig-only, best 2L/3L/4L vs 4L'],
    '#fff8ee', '#9a6a2f')
box(ax, .70, .17, .26, .20, 'D4/D5 pilot → selection',
    ['D4/D5 NOT yet run in F0; next after controls',
     'J_S^search multi-scale 24-probe search',
     'all scored probes enter D5 pool',
     'fixed probe + fixed wall-time; independent corpus needed'], '#f4effb', '#6a4a9a')

box(ax, .25, .02, .50, .09, 'Output',
    ['one raw T_s2t per pair → unified eval_ours_pair RR / RRE / RTE / bad_pose; no default change before confirmation'],
    '#f4f4f4', '#666666')

arrow(ax, (.22, .835), (.25, .835))
arrow(ax, (.47, .835), (.50, .835))
arrow(ax, (.72, .835), (.75, .835))
for x in (.16, .37, .58, .83):
    arrow(ax, (x, .77), (min(max(x, .16), .83), .68))
arrow(ax, (.47, .46), (.20, .37), '#2f7a5c')
arrow(ax, (.60, .46), (.55, .37), '#2f7a5c')
arrow(ax, (.20, .17), (.20, .11), '#666')
arrow(ax, (.66, .17), (.50, .11), '#666')
ax.text(.02, .005,
        'Kernel: log k1/log k2 = -0.5[(r_n/sigma_g)^2 + r_t^2/sigma_t^2] + log(0.2+0.8 align^2); log k = logaddexp(log k1, log k2) - log 2; fixed mass/denominators; no threshold classification.',
        ha='left', va='bottom', fontsize=7.8, color='#333')
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=170, bbox_inches='tight', facecolor='white')
print('saved', OUT)
