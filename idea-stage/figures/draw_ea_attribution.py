"""E-A: separate DA3 depth bias from plane-association ambiguity on real pairs.

Flow: cloud planes -> GT projection + z-buffer visibility -> one pixel support per
physical patch -> fit the same patch twice (metric render depth vs DA3 depth) ->
known association -> (i) solve (t,s) with GT R, (ii) fit scale only with GT pose,
(iii) fit (t,s,b).  Comparing the two depth sources isolates depth bias.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15, 8.4))
ax.set_xlim(0, 15)
ax.set_ylim(0, 8.4)
ax.axis('off')

C = {'cloud': '#fde2e2', 'img': '#dbeafe', 'fit': '#fff4d6',
     'solve': '#ede9fe', 'good': '#dcfce7', 'bad': '#fee2e2', 'probe': '#e0f2fe'}


def box(x, y, w, h, text, color, fs=8.6, bold=False, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                                fc=color, ec='#334155', lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')


def arrow(x1, y1, x2, y2, color='#334155', ls='-'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=14, lw=1.3, color=color,
                                 shrinkA=2, shrinkB=2, linestyle=ls))


ax.text(0.2, 8.15, 'E-A attribution control: DA3 depth bias vs plane-association ambiguity '
        '(inference-time data only except GT R used offline as the control)',
        fontsize=11.5, fontweight='bold', va='top')

# row 1
box(0.2, 6.4, 2.1, 1.0, 'cloud P\n+ GT pose T', C['cloud'])
box(2.7, 6.4, 2.2, 1.0, 'cloud planes\nRANSAC 3D\n$\\{n_i,d_i,$ pts$\\}$', C['cloud'])
arrow(2.3, 6.9, 2.7, 6.9)
box(5.3, 6.35, 2.35, 1.1, 'project plane pts\nat GT T (K, z-buffer)\nvisible pixels only', C['img'])
arrow(4.9, 6.9, 5.3, 6.9)
box(8.0, 6.3, 2.15, 1.2, 'pixel support\nper physical patch\n(dilated 2 px)', C['fit'])
arrow(7.65, 6.9, 8.0, 6.9)

# two depth sources
box(8.0, 4.85, 2.15, 1.0, 'render depth\n(metric, from P)', C['cloud'], fs=8.2)
box(8.0, 3.55, 2.15, 1.0, 'DA3 depth\n(monocular, scale-free)', C['img'], fs=8.2)
arrow(9.07, 6.3, 9.07, 5.85)
arrow(9.07, 6.3, 9.07, 4.55)

box(10.75, 4.85, 2.25, 1.0, "fit on mask: free SVD $\hat n,\hat d$\nor locked: $d'$ only, with $m=R_{GT}n$", C['fit'], fs=7.4)
box(10.75, 3.55, 2.25, 1.0, "fit on mask: free SVD $\hat n,\hat d$\nor locked: $d'$ only, with $m=R_{GT}n$", C['fit'], fs=7.4)
arrow(10.15, 5.35, 10.75, 5.35)
arrow(10.15, 4.05, 10.75, 4.05)

# known association + three fits
box(0.2, 1.5, 3.0, 1.55,
    'known association $i\\leftrightarrow i$\n(same patch, GT R)\n\n'
    '$s_i=(d_i-m_i^{\\top}t_{GT})/d_i\'$\n(per-plane scale under GT pose)',
    C['solve'], fs=8.2)
# bus: both fits drop to y=3.25, run left, then into the association box
ax.plot([11.9, 11.9], [4.85, 3.25], color='#334155', lw=1.3)
ax.plot([11.9, 11.9], [3.55, 3.25], color='#334155', lw=1.3)
ax.plot([11.9, 1.7], [3.25, 3.25], color='#334155', lw=1.3)
arrow(1.7, 3.25, 1.7, 3.05)

box(3.6, 1.5, 2.75, 1.55,
    'fit with GT R\n$[m^{\\top}\\,d\']\\,[t;s]=d$\n'
    '-> RTE_t, s, cond\n+ per-plane residual', C['solve'], fs=8.2)
arrow(3.2, 2.3, 3.6, 2.3)

box(6.7, 1.5, 2.5, 1.55,
    'fit scale only\n(GT pose fixed)\n\n'
    '$s=\\sum d\'(d-m^{\\top}t)/\\sum d\'^2$', C['solve'], fs=8.2)
arrow(6.35, 2.3, 6.7, 2.3)

box(9.55, 1.5, 2.5, 1.55,
    'fit (t,s,b)\ncommon offset b\n\n'
    'absorbs a global\noffset in $d\'$', C['solve'], fs=8.2)
arrow(9.2, 2.3, 9.55, 2.3)

# four-cell result strip
box(0.2, 0.55, 11.85, 0.85,
    'four cells, same pixels / same association, centre error (m):\n'
    'p5  render GT/est 0.004/0.181 | DA3 GT/est 0.130/0.324\n'
    'p6  0.008/0.134 | 0.115/0.232          p0  0.023/0.090 | 0.374/0.416',
    C['probe'], fs=8.0, ls='--')
box(0.2, 0.08, 5.8, 0.42,
    'free->locked = refit intercept only; it lowers render 6-16x and DA3 5-15x.',
    C['good'], fs=7.4)
box(6.2, 0.08, 5.85, 0.42,
    'paired 2x2 with a shared R_est: depth 11-37 cm, R 8-20 cm, interaction 1-2 cm.',
    C['bad'], fs=7.4)
arrow(10.8, 0.55, 10.8, 0.50, color='#0284c7', ls='--')

# decision + gates
box(12.3, 1.4, 2.55, 2.3,
    'gates\n\n'
    'render 0.4-2 cm (GT R)\n'
    'DA3 11-37 cm (GT R)\n'
    'R_est 2.5-3.3 deg\n'
    'adds 8-20 cm on both\n'
    'interaction 1-2 cm\n'
    '(approximately additive)', C['good'], fs=8.0)
arrow(12.3, 2.3, 12.05, 2.3, color='#0284c7', ls='--')

plt.savefig('idea-stage/figures/ea_attribution_20261210.png', dpi=300,
            bbox_inches='tight', facecolor='white')
print('saved')
