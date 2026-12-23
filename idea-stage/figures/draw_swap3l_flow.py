"""Draw actual SwapView-3L inference/search flow (training-free, no GT in inference)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'idea-stage/figures/swap3l_flow.png'


def box(ax, xy, w, h, title, lines, fc='#eef4ff', ec='#315a9a'):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015,rounding_size=0.025',
                       linewidth=1.4, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 0.055, title, ha='center', va='top',
            fontsize=10.5, weight='bold', color='#17375e')
    ax.text(x + w / 2, y + (h - 0.10) / 2, '\n'.join(lines), ha='center', va='center',
            fontsize=8.3, color='#1d1d1d', linespacing=1.35)
    return (x, y, w, h)


def arrow(ax, p0, p1, color='#444444', lw=1.5, style='-|>'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=12,
                                 linewidth=lw, color=color,
                                 shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(17, 10.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.5, 0.975, 'SwapView-3L: inference / D4 search / D5 selection (training-free)',
            ha='center', va='top', fontsize=15, weight='bold', color='#111111')
    ax.text(0.5, 0.938,
            'Fixed shared query denominator; no post-render hole filling (radius-2 splat retained); no threshold classification; equal-weight log composite; GT never read in inference',
            ha='center', va='top', fontsize=9.2, color='#555555')

    # inputs
    box(ax, (0.02, 0.73), 0.18, 0.15, 'Inputs (no GT)',
        ['source DA3 depth D_s + K_s', 'target cloud Q + K_t', 'candidate T_s2t from native D4 proposals'],
        fc='#eef4ff', ec='#315a9a')
    box(ax, (0.02, 0.51), 0.18, 0.17, 'Native structural observations',
        ['O_s = F(D_s, K_s)  (raw, no fill)',
         'O_t = F(ZB(Q, K_t), K_t)',
         'fixed query subsets (n=400/350)',
         'x_i, n_i, w_i = max(e_i*c_i, 0)'],
        fc='#f3f7f3', ec='#4f7b4f')
    box(ax, (0.02, 0.26), 0.18, 0.19, 'Swap-view rendering at T',
        ['O_{t->s}(T) = F(ZB(T^-1 Q, K_s))',
         'O_{s->t}(T) = F(ZB(T C_s, K_t))',
         'C_s = full source DA3 cloud',
         'raw z-buffer, no hole fill',
         'recomputed inside every D4 step'],
        fc='#fff5e8', ec='#a96b1d')

    # three likelihoods
    box(ax, (0.27, 0.72), 0.28, 0.16, 'L_native^a(T)',
        ['queries: fixed O_s vs fixed O_t (fwd)',
         'and fixed O_t vs T O_s (bwd)',
         'same Welsch structural kernel',
         'fixed query denominator, log domain'],
        fc='#edf2fb', ec='#3b5f9a')
    box(ax, (0.27, 0.50), 0.28, 0.16, 'L_srcview^a(T)',
        ['query: fixed O_s',
         'target: swapped O_{t->s}(T)',
         'RGB side observes target cloud',
         'same kernel + same fixed denominator'],
        fc='#edf2fb', ec='#3b5f9a')
    box(ax, (0.27, 0.28), 0.28, 0.16, 'L_tgtview^a(T)',
        ['query: fixed O_t',
         'target: swapped O_{s->t}(T)',
         'point-cloud side observes DA3 RGB cloud',
         'same kernel + same fixed denominator'],
        fc='#edf2fb', ec='#3b5f9a')

    # D4 / D5
    box(ax, (0.61, 0.67), 0.35, 0.22, 'D4: true J3 optimizer (nonsmooth, derivative-free)',
        ['J_3^search(T) = (1/3) [ log L_native^search + log L_srcview^search + log L_tgtview^search ]',
         '24-probe budget = two scales (4deg/0.10m, 2deg/0.05m) x 12 axial probes',
         'optional region proposals (native fwd/bwd, srcview, tgtview) share budget',
         'each probe re-renders swap fields + re-runs D1-D3; all probes logged (accept/reject)',
         'ALL scored probes (accepted or rejected) enter final D5 pool'],
        fc='#eef8f4', ec='#2f7a5c')
    box(ax, (0.61, 0.285), 0.35, 0.23, 'D5: equal-weight log likelihood composite',
        ['S_D5(T) = J_3^sel(T) + J_3^search(T)',
         'J_3^a = (1/3) sum_{v in {native,src,tgt}} log L_v^a',
         'regimes a: sel (n=400,e=2,f=0) / search (n=350,e=1,f=.3)',
         'argmax over all scored probes (incl. D4-rejected) -> raw T_s2t',
         'no manual 0.05, z-score, or 7-channel M_dual; kernel/regime params remain'],
        fc='#f4effb', ec='#6a4a9a')
    box(ax, (0.61, 0.07), 0.35, 0.13, 'Output + unified evaluation (offline GT only)',
        ['single pose T_s2t per pair',
         'eval_agreement_v2: RR / RRE / RTE / bad_pose, fixed denominator',
         'FPS = pairs / wall seconds (recorded separately)'],
        fc='#f4f4f4', ec='#666666')

    box(ax, (0.02, 0.075), 0.18, 0.14, 'Similar-region positions (diagnostic)',
        ['per-query UV + winner pid + c_i',
         'native fwd/bwd + srcview + tgtview',
         'weighted Umeyama proposals',
         'response / uniform / shuffle controls'],
        fc='#fff8ee', ec='#9a6a2f')
    arrow(ax, (0.20, 0.15), (0.61, 0.72), color='#9a6a2f', lw=1.1)
    ax.text(0.405, 0.34, 'optional budgeted proposals', ha='center', fontsize=7.8, color='#7a501d', rotation=27)

    # arrows
    arrow(ax, (0.20, 0.805), (0.27, 0.80))
    arrow(ax, (0.20, 0.60), (0.27, 0.58))
    arrow(ax, (0.20, 0.37), (0.27, 0.36))
    arrow(ax, (0.11, 0.73), (0.11, 0.68))
    arrow(ax, (0.11, 0.51), (0.11, 0.45))
    arrow(ax, (0.20, 0.62), (0.27, 0.58))
    arrow(ax, (0.41, 0.72), (0.61, 0.78))
    arrow(ax, (0.41, 0.58), (0.61, 0.76))
    arrow(ax, (0.41, 0.36), (0.61, 0.74))
    arrow(ax, (0.785, 0.68), (0.785, 0.51))
    arrow(ax, (0.785, 0.29), (0.785, 0.20))
    arrow(ax, (0.485, 0.895), (0.70, 0.88), color='#888888', lw=1.2)
    ax.text(0.60, 0.905, 'native D4 proposals seed the fixed-budget L3 refinement', ha='center', fontsize=8, color='#555555')
    ax.text(0.02, 0.015,
            'Kernel: r_n = (p-q_j)·m_j; log kappa = -0.5[(r_n/0.15)^2 + r_t^2/0.40^2] + log(0.2+0.8 a^2); '
            'log L = logsumexp(log omega_i + log v_j + log kappa_i) - log(n_query); no fill = no post-render hole filling (radius-2 splat retained).',
            ha='left', va='bottom', fontsize=8.2, color='#333333')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches='tight', facecolor='white')
    print('saved', OUT)


if __name__ == '__main__':
    main()
