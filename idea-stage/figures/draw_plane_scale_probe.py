"""Where the plane/depth-scale probe sits in the IVR pipeline, and what it does.

Panel A: the actual inference flow of the current training-free I2P pipeline and
the one step under study (hypothesis generation / selection).
Panel B: the probe's data flow — DA3 planes vs cloud planes, known-association
solver (diagnostic), automatic association, the 8 exact box-symmetry solutions,
and the E-A control (same patch + GT R, DA3 depth vs metric render depth).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(16, 11.4))
ax.set_xlim(0, 16)
ax.set_ylim(0, 11.4)
ax.axis('off')

C = {'img': '#dbeafe', 'cloud': '#fde2e2', 'feat': '#e6f4ea',
     'match': '#fff4d6', 'pose': '#ede9fe', 'probe': '#e0f2fe',
     'bad': '#fee2e2', 'good': '#dcfce7', 'grey': '#f1f5f9'}


def box(x, y, w, h, text, color, fs=9, bold=False, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                                fc=color, ec='#334155', lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')


def arrow(x1, y1, x2, y2, text='', color='#334155', ls='-', fs=7.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=14, lw=1.3, color=color,
                                 shrinkA=2, shrinkB=2, linestyle=ls))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.13, text, fontsize=fs,
                ha='center', color='#0f172a')


# ================= Panel A: inference pipeline =================
ax.text(0.15, 10.55, 'A. Current inference pipeline (training-free, one forward pass) — '
        'the step under study: hypothesis generation / selection',
        fontsize=12, fontweight='bold', va='top')

box(0.25, 9.25, 2.05, 0.95, 'RGB image I', C['img'], fs=8.6)
box(0.25, 8.1, 2.05, 0.95, 'point cloud P', C['cloud'], fs=8.6)
box(0.25, 6.9, 2.05, 0.95, 'candidate poses $T_c$\n(rot / t / orbit grid)', C['pose'], fs=8.2)

box(2.75, 9.22, 1.95, 0.96, 'frozen front-end\nRoMa / EfficientLoFTR\n(weights frozen)', C['feat'], fs=8.0)
arrow(2.3, 9.72, 2.75, 9.72)

box(2.75, 8.05, 1.95, 1.05, 'render P at $T_c$\nz-buffer depth + visibility', C['cloud'], fs=8.0)
arrow(2.3, 8.57, 2.75, 8.57)
arrow(2.3, 7.4, 2.75, 8.1)

box(5.0, 8.1, 1.8, 1.55, 'dense matches\n+ 3D support\n(nearest edge or\nrender-depth lift)', C['match'], fs=7.9)
arrow(4.7, 9.6, 5.0, 9.15)
arrow(4.7, 8.6, 5.0, 8.75)

box(7.1, 8.2, 1.75, 1.35, 'RANSAC PnP\nSQPNP, 8 px\nfixed seed', C['pose'], fs=8.1)
arrow(6.8, 8.87, 7.1, 8.87)

box(9.1, 8.2, 1.85, 1.35, 'point-line\nrefinement\nsoft-L1 (reproj +\nline residual)', C['pose'], fs=7.9)
arrow(8.85, 8.87, 9.1, 8.87)

box(11.2, 7.95, 2.25, 1.95, 'VERIFY / SELECT\n\nre-render at $\\hat T$\ncompare with DA3 depth\n'
    'coverage gate\n\nno GT, no labels', C['probe'], fs=8.1)
arrow(10.95, 8.87, 11.2, 8.87)
ax.add_patch(FancyBboxPatch((11.1, 7.85), 2.45, 2.15, boxstyle='round,pad=0.08',
                            fc='none', ec='#0284c7', lw=2.4, ls='--'))

box(13.85, 8.2, 1.9, 1.35, 'pose output\nRRE / RTE\nIR / RR / FPS', C['good'], fs=8.1)
arrow(13.65, 8.87, 13.85, 8.87)

box(11.1, 6.35, 4.65, 1.05,
    'probe in this branch: can planes from DA3 + cloud supply\n'
    'a rotation prior or a scale/translation estimate? if not,\n'
    'the step stays point-correspondence only', C['probe'], fs=8.0, ls='--')
arrow(12.3, 7.85, 12.3, 7.4, color='#0284c7', ls='--')

ax.text(0.25, 5.95, 'FPS budget: frozen front-end + PnP per (pair, candidate pose); the probe adds only '
        'plane fits (RANSAC on depth) and a 4x4 solve — no network, no training.',
        fontsize=8, color='#475569')

# ================= Panel B: probe data flow =================
ax.text(0.15, 5.6, 'B. Plane / depth-scale probe — two solvers and the attribution control',
        fontsize=12, fontweight='bold', va='top')

box(0.25, 3.85, 2.0, 0.9, 'RGB image I', C['img'], fs=8.6)
box(0.25, 2.5, 2.0, 0.9, 'point cloud P', C['cloud'], fs=8.6)
box(2.65, 3.85, 1.9, 0.9, 'DA3 monocular\ndepth $D_{DA3}$', C['feat'], fs=8.2)
arrow(2.25, 4.3, 2.65, 4.3)
box(4.9, 3.85, 2.0, 0.9, 'fit planes\nRANSAC (depth)\n$\\{n_i\',d_i\'\\}$', C['match'], fs=7.9)
arrow(4.55, 4.3, 4.9, 4.3)
box(2.65, 2.5, 1.9, 0.9, 'cloud planes\nRANSAC (3D)\n$\\{n_i,d_i\\}$', C['match'], fs=7.9)
arrow(2.25, 2.95, 2.65, 2.95)

box(7.35, 3.5, 2.55, 1.55, 'S1 known association\n(diagnostic only)\n\nWahba $R$ (GT pairs)\n'
    '$[m^{\\top}\\,d\']\\,[t;s]=d$\nrank(H)=4, s>0', C['pose'], fs=7.8)
arrow(6.9, 4.3, 7.35, 4.3)
arrow(6.9, 3.0, 7.5, 3.55)

box(10.25, 3.35, 2.55, 1.8,
    'S1 result (200 MC)\n'
    '0.5$^{\\circ}$ normal / 1 cm offset:\n'
    'RRE 0.23$^{\\circ}$, RTE 1.1 cm\n'
    's error 0.1%, cond 2.16\n'
    '=> solver correct, but only\nself-consistency', C['good'], fs=7.6)
arrow(9.9, 4.3, 10.25, 4.3)

box(7.35, 1.4, 2.55, 1.75,
    'S2 automatic association\n\nenumerate plane pairs x signs\n'
    '-> $R$ -> greedy 1-1 matching\n-> solve $(t,s)$\n'
    'score = matches, offset RMS', C['bad'], fs=7.6)
arrow(6.9, 2.85, 7.35, 2.5)
arrow(6.9, 4.15, 7.35, 3.05)

box(10.25, 1.4, 2.55, 1.75,
    'S2 result\n\n0.5$^{\\circ}$/1 cm -> 179.7$^{\\circ}$, 1.6 m\n'
    'exhaustive 6! x 2$^6$:\n'
    '8 EXACT solutions, residual 1e-9\n'
    '(3 parallel pairs = 2$^3$ labels)\n'
    '=> residuals cannot separate', C['bad'], fs=7.4)
arrow(9.9, 2.25, 10.25, 2.25)

box(7.35, 0.1, 5.6, 1.2,
    'E-A attribution control (p5/p6/p0): same patch, pixel support, K, GT R;\n'
    'planes from metric render depth vs DA3 depth; solve both; with GT pose\n'
    'fixed fit scale only -> per-plane residual. DA3 wrong => depth bias;\n'
    'DA3 recovers => association.', C['probe'], fs=7.0, ls='--')
arrow(8.6, 1.4, 8.6, 1.3, color='#0284c7', ls='--')
arrow(10.6, 1.4, 10.6, 1.3, color='#0284c7', ls='--')

box(13.1, 2.15, 2.6, 2.2,
    'decision\n\nplanes useful?\nYES -> rotation prior\nNO  -> drop plane route;\n'
    'back to E10/E11 point\ncorrespondence\n(p5 3.65$^{\\circ}$/0.179 m)', C['grey'], fs=7.6)
arrow(12.8, 3.45, 13.1, 3.45)
arrow(12.95, 0.7, 13.15, 2.4, color='#0284c7', ls='--')

ax.text(0.25, 0.12,
        'S2 exact solutions: branch camera centres 1.649 / 1.887 m from GT, matching the analytic branch\n'
        '$\\hat R\\approx RQ^{\\top}$, $\\hat C\\approx c+Q(C-c)$ for 180$^{\\circ}$ box rotations.\n'
        'S1 is not used by the method; GT enters only offline for scoring and for this control.',
        fontsize=7.2, color='#475569', va='bottom')

plt.savefig('idea-stage/figures/plane_scale_probe_20261210.png', dpi=300,
            bbox_inches='tight', facecolor='white')
print('saved')
