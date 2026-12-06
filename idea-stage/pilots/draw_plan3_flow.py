"""Draw the actual inference flow for the partial-OT assignment plan (no training).

Output: idea-stage/figures/plan3_partialot_20261204.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'plan3_partialot_20261204.png'
OUT.parent.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(16, 9.2))
ax.set_xlim(0, 16)
ax.set_ylim(0, 9.2)
ax.axis('off')

C_FROZEN = '#dbeafe'
C_BASE = '#fef3c7'
C_NEW = '#dcfce7'
C_SEL = '#fae8ff'
C_EDGE = '#334155'


def box(x, y, w, h, text, fc, fs=9.5, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.12',
                       linewidth=1.2, edgecolor='#475569', facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', color='#0f172a', wrap=True)


def arrow(x1, y1, x2, y2, style='-|>', ls='-', color=C_EDGE, lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, linewidth=lw, color=color,
                                 linestyle=ls,
                                 connectionstyle=f'arc3,rad={rad}'))


def label(x, y, t, fs=9, color='#475569', ha='center'):
    ax.text(x, y, t, ha=ha, va='center', fontsize=fs, color=color, style='italic')

# Title
ax.text(8, 8.85, 'Partial-OT cross-modal assignment for image-to-point-cloud registration',
        ha='center', va='center', fontsize=15, fontweight='bold', color='#0f172a')
ax.text(8, 8.48, 'Inference only: all backbones frozen, no training, no new weights',
        ha='center', va='center', fontsize=10.5, color='#475569')

# Inputs
box(0.3, 7.35, 2.1, 0.75, 'Source RGB\nimage', C_FROZEN, bold=True)
box(0.3, 6.05, 2.1, 0.75, 'Target point cloud\n(measured depth)', C_FROZEN, bold=True)

# Frozen backbones
box(3.0, 7.45, 2.5, 0.62, 'Frozen DA3\nmetric depth d_s', C_FROZEN)
box(3.0, 6.55, 2.5, 0.62, 'Frozen SD+ControlNet\nlayers 0/4/6', C_FROZEN)
box(3.0, 5.75, 2.5, 0.62, 'Frozen FCGF\ngeometric descriptor', C_FROZEN)
arrow(2.4, 7.72, 3.0, 7.76)
arrow(2.4, 7.55, 3.0, 6.86)
arrow(2.4, 6.42, 3.0, 6.06)

# Feature merge
box(6.0, 6.35, 2.4, 1.35,
    'Per-pair PCA 128\n+ 0.5/0.5 concat\n(descriptor D_s, D_t)', C_FROZEN, fs=9.5)
arrow(5.5, 6.86, 6.0, 7.0)
arrow(5.5, 6.06, 6.0, 6.7)

# Cost matrix
box(9.0, 6.55, 2.2, 0.9, 'Cross-modal cost matrix\nC_ij = ||D_s_i - D_t_j||^2', C_BASE, fs=9)
arrow(8.4, 7.0, 9.0, 7.0)

# Baseline branch
box(9.0, 5.15, 2.2, 0.95, 'A: mutual nearest neighbour\n(argmin_i + argmin_j)', C_BASE, fs=9)
arrow(10.1, 6.55, 10.1, 6.10)

# New branch
box(11.9, 5.05, 3.5, 1.15,
    'B: cost normalisation\n+ top-k candidate edges\n+ ratio test', C_BASE, fs=9)
arrow(11.2, 7.0, 12.3, 6.20, rad=-0.08)

box(11.9, 3.55, 3.5, 1.05,
    'C: unbalanced / partial Sinkhorn\nwith dustbin  (soft mass, many-to-one,\nquality threshold)', C_NEW, fs=9)
arrow(13.65, 5.05, 13.65, 4.60)
arrow(12.3, 5.05, 11.0, 4.62, ls='--', color='#166534')
label(12.05, 4.86, 'B arm output', fs=8, color='#166534')

# Shared post-processing
box(9.0, 3.55, 2.2, 1.05, 'tau=0.3 scale-consistent\nprune (unchanged)', C_BASE, fs=9)
arrow(10.1, 5.15, 10.1, 4.60)
arrow(11.9, 4.05, 11.2, 4.05)

box(6.0, 3.55, 2.4, 1.05, 'RANSAC / PnP\n(unchanged)', C_BASE, fs=9.5)
arrow(9.0, 4.05, 8.4, 4.05)

# Candidate pool
box(3.0, 3.45, 2.4, 1.2,
    'Candidate pool\n(24 hypotheses / pair,\n~9-11 after dedup)', C_SEL, fs=9)
arrow(6.0, 4.05, 5.4, 4.05)

# Selection
box(0.3, 3.45, 2.2, 1.2, 'Existing three-expert\nselection\n(render + sparse)', C_SEL, fs=9)
arrow(3.0, 4.05, 2.5, 4.05)

box(0.3, 2.05, 2.2, 0.8, 'Final pose T\nor failure', C_SEL, fs=10, bold=True)
arrow(1.4, 3.45, 1.4, 2.85)

# Budget / eval strip
box(3.4, 1.85, 6.4, 0.95,
    'Evaluation: 3DMatch / KITTI-DC / ScanNet\n'
    'IR, IN, FMR, RR, RRE, RTE  |  speed <= 3x original FreeReg', C_SEL, fs=8.8)
box(10.2, 1.8, 5.5, 1.05,
    'Arms: A = current MNN;  B = normalise + top-k + ratio (no OT);\n'
    'C = B + partial Sinkhorn.\n'
    'Historical OT plan; +20 gate is void (KITTI max +1).',
    C_NEW, fs=8.0)

# Legend
ax.text(0.35, 1.25, 'Blue: frozen pretrained modules', fontsize=9, color='#1e3a8a')
ax.text(0.35, 0.95, 'Yellow: shared baseline / engineering changes', fontsize=9, color='#92400e')
ax.text(0.35, 0.65, 'Green: cross-domain method (partial OT)', fontsize=9, color='#166534')
ax.text(0.35, 0.35, 'Purple: existing selection / output', fontsize=9, color='#6b21a8')

plt.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches='tight', facecolor='white')
print(OUT)
