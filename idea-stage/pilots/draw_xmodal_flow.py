"""Draw the actual inference flow for the Utonia shared-encoder idea.

Output: idea-stage/figures/xmodal_utonia_20261204.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'xmodal_utonia_20261204.png'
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


ax.text(8, 8.85, 'Frozen 3D foundation model (Utonia / PTv3) for both point clouds',
        ha='center', va='center', fontsize=14.5, fontweight='bold', color='#0f172a')
ax.text(8, 8.48, 'Strict I2P: source RGB + target point cloud; no target RGB, no training',
        ha='center', va='center', fontsize=10.5, color='#475569')

# Inputs
box(0.3, 7.35, 2.1, 0.75, 'Source RGB\nimage', C_FROZEN, bold=True)
box(0.3, 5.95, 2.1, 0.75, 'Target point cloud\n(measured depth)', C_FROZEN, bold=True)

# Source depth -> pseudo cloud
box(3.0, 7.35, 2.4, 0.75, 'Frozen DA3\nmetric depth', C_FROZEN)
box(3.0, 6.35, 2.4, 0.65, 'Source pseudo cloud\n(Xs, source RGB color)', C_FROZEN, fs=9)
arrow(2.4, 7.72, 3.0, 7.72)
arrow(4.2, 7.35, 4.2, 7.00)

# Frozen 3D FM
box(6.0, 6.35, 2.5, 1.45, 'Frozen Utonia / PTv3\nshared 3D encoder\n(tiny/small) + GridSample\n+ feature backfill', C_NEW, fs=10)
box(3.0, 5.25, 2.4, 0.65, 'Target cloud\n+ constant color / normal', C_FROZEN, fs=9)
arrow(2.4, 6.32, 2.9, 5.58)
arrow(5.4, 6.68, 6.0, 6.85)
arrow(5.4, 5.58, 6.0, 6.55)

# Image diffusion features
box(6.0, 7.85, 2.5, 0.65, 'Frozen SD+ControlNet\nlayers 0/4/6\n(source RGB or target depth)', C_FROZEN, fs=9)
arrow(2.4, 7.85, 6.0, 8.05, rad=-0.08)

# Feature merge
box(9.0, 6.35, 2.3, 1.45, 'Per-pair PCA 128\n+ 0.5/0.5 concat\n(image + 3D FM)', C_FROZEN, fs=9.5)
arrow(8.5, 7.05, 9.0, 7.05)
arrow(8.5, 8.05, 9.0, 7.45)

# Matching and pose
box(9.0, 5.15, 2.3, 0.85, 'Mutual NN\n(same as baseline)', C_BASE, fs=9.5)
arrow(10.15, 6.35, 10.15, 6.00)

box(6.0, 4.55, 2.5, 0.85, 'tau=0.3 scale-consistent\nprune (unchanged)', C_BASE, fs=9)
arrow(9.0, 5.55, 8.5, 5.10)

box(3.0, 4.55, 2.4, 0.85, 'RANSAC / PnP\n(unchanged)', C_BASE, fs=9.5)
arrow(6.0, 4.97, 5.4, 4.97)

box(0.3, 4.45, 2.2, 1.05, 'Candidate pool\n(24 / pair, ~9-11\nafter dedup)', C_SEL, fs=9)
arrow(3.0, 4.97, 2.5, 4.97)

box(0.3, 3.05, 2.2, 0.8, 'Three-expert\nselection', C_SEL, fs=9)
arrow(1.4, 4.45, 1.4, 3.85)

box(0.3, 1.85, 2.2, 0.8, 'Final pose T\nor failure', C_SEL, fs=10, bold=True)
arrow(1.4, 3.05, 1.4, 2.65)

# Arms
box(3.2, 2.55, 6.2, 1.05,
    'Arms:  A = FCGF both sides (current);  B = Utonia on target only;\n'
    'C = Utonia on both sides.  Same keypoints, image features, prune, solver.\n'
    'Target-depth diffusion path is the same as baseline (not duplicated).\n'
    'Primary: AUC / top-1, then pool upper bound, RR/IR/IN/FMR/RRE/RTE, speed.',
    C_NEW, fs=8.6)
box(9.8, 2.55, 5.9, 1.05,
    'Preconditions: Utonia weights (Pointcept/Utonia), CUDA 12.4 + PTv3 +\n'
    'FlashAttention + spconv env; tiny/small first; speed <= 3x FreeReg.\n'
    'No training; GT only for scoring.  If AUC <= 0.6 or pool +<20, stop.',
    C_NEW, fs=8.6)

# Legend
ax.text(0.35, 1.35, 'Blue: frozen pretrained modules', fontsize=9, color='#1e3a8a')
ax.text(0.35, 1.05, 'Yellow: shared baseline / engineering changes', fontsize=9, color='#92400e')
ax.text(0.35, 0.75, 'Green: new 3D foundation-model branch', fontsize=9, color='#166534')
ax.text(0.35, 0.45, 'Purple: existing selection / output', fontsize=9, color='#6b21a8')

plt.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches='tight', facecolor='white')
print(OUT)
