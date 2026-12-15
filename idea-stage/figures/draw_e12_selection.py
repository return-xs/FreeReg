"""E12 plan: selection-first on the E10/E11 point-correspondence route."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15, 8.6))
ax.set_xlim(0, 15)
ax.set_ylim(0, 8.6)
ax.axis('off')

C = {'img': '#dbeafe', 'cloud': '#fde2e2', 'match': '#fff4d6',
     'hyp': '#ede9fe', 'score': '#dcfce7', 'bad': '#fee2e2', 'probe': '#e0f2fe'}


def box(x, y, w, h, text, color, fs=8.4, bold=False, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                                fc=color, ec='#334155', lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')


def arrow(x1, y1, x2, y2, color='#334155', ls='-', lw=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=14, lw=lw, color=color,
                                 shrinkA=2, shrinkB=2, linestyle=ls))


ax.text(0.2, 8.35, 'E12 (plan): selection-first on the point-correspondence route — no new network, '
        'no training', fontsize=12, fontweight='bold', va='top')

# inputs
box(0.2, 6.4, 2.2, 1.1, 'E11 depth-structure\nmatches (top-100)\n+ descriptor scores', C['match'], fs=8.0)
box(0.2, 4.9, 2.2, 1.1, 'point cloud P\n+ render depth\nat each candidate', C['cloud'], fs=8.0)
box(0.2, 3.4, 2.2, 1.1, 'DA3 monocular\ndepth (frozen)', C['img'], fs=8.0)

# hypothesis generation
box(2.9, 6.0, 2.6, 1.6,
    'K-hypothesis generator\n\n3D-3D Umeyama RANSAC\n(multi-seed, scale free)\n'
    '+ PnP (SQPNP) seeds\n-> cluster by (R, centre)', C['hyp'], fs=7.8)
arrow(2.4, 6.95, 2.9, 6.8)
arrow(2.4, 5.45, 2.9, 6.2)

box(6.0, 6.0, 2.5, 1.6,
    'K candidates\n\n$T_1..T_K$\n(dedupe: 2 deg / 0.1 m)\nkeep K <= 8', C['hyp'], fs=7.9)
arrow(5.5, 6.8, 6.0, 6.8)

# scoring
box(9.0, 5.55, 2.9, 2.2,
    'data-only score per candidate\n\n'
    '(a) re-render P at T, per-cand. scale\n'
    '      mean |log z_r - log z_DA3 - a|\n'
    '(b) coverage gate (< 0.25 -> reject)\n'
    '(c) 3D-3D residual of matched pairs\n'
    '(d) descriptor-weighted support\n'
    'no GT, no labels', C['score'], fs=7.6)
arrow(8.5, 6.8, 9.0, 6.9)
ax.plot([2.4, 8.55], [3.95, 3.95], color='#0284c7', lw=1.3, ls='--')
ax.plot([8.55, 8.55], [3.95, 5.55], color='#0284c7', lw=1.3, ls='--')
arrow(8.55, 5.55, 9.0, 5.75, color='#0284c7', ls='--')

box(12.3, 6.3, 2.5, 2.0,
    'select / abstain\n\nrank by (a) with (b) gate\n'
    'margin = s2 - s1\n'
    'no margin -> abstain\n\n'
    'output T or "cannot register"', C['probe'], fs=7.8)
arrow(11.9, 7.3, 12.3, 7.3)

# diagnosis ladder
box(0.2, 0.72, 14.6, 1.45,
    'diagnosis ladder (the same experiment reports all three; optimisation targets the first failing rung):\n'
    '  R1 oracle recall   : solve with the TRUE matches -> is any correct pose achievable at all?   '
    '(E11 p5: 3.65 deg / 0.179 m -> yes; p6: 9-16 deg -> borderline)\n'
    '  R2 recall@K        : is a correct pose inside the K generated candidates?                    '
    '(E11 p5: true 22 inliers vs wrong 24 -> correct cluster exists but loses)\n'
    '  R3 top-1 selection : does the data-only score rank it first, with a margin over the runner-up? '
    '(B1 on planes: GT rank 1 but margin 0.001-0.014 -> weak)\n'
    'success: R2 >= 70% of oracle-positive views, R3 top-1 passes and no regression on the 10+ already-passing views',
    C['probe'], fs=7.6, ls='--')

# what not to touch
box(3.05, 2.25, 2.7, 0.9, 'do NOT re-tune:\nline residual\n(no net gain),\nplane priors\n(closed)', C['bad'], fs=7.4)

# budget note
ax.text(0.2, 0.42, 'budget: K<=8 renders + 4x4 solves per view; front-end unchanged (RoMa 0.43 s/pair, LoFTR 0.26 s) '
        '-> stays inside the 3x FreeReg FPS envelope.', fontsize=8, color='#475569')
ax.text(0.2, 0.12, 'next experiment: 7 pairs x 4 views; report oracle / recall@K / top-1 and per-view pass; '
        'stop rule: if R1 fails on p5/p6, selection cannot help -> return to correspondences.',
        fontsize=8, color='#475569')

plt.savefig('idea-stage/figures/e12_selection_20261210.png', dpi=300,
            bbox_inches='tight', facecolor='white')
print('saved')
