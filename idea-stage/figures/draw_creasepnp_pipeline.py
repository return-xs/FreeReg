"""v4 pipeline diagram: GT-free 2D-3D crease PnP with bilateral patch support.

This is a *plan* figure: it shows the data path the P0-P3 experiments will run.
No experiment is executed by this script.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, x, y, w, h, text, fc, ec='0.3', fs=8.0, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            weight='bold' if bold else 'normal', linespacing=1.25)


def arrow(ax, p, q, color='0.35', style='-|>', lw=1.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(16.0, 9.2))
ax.set_xlim(0, 16); ax.set_ylim(0, 9.2); ax.axis('off')

C_SRC = '#e8f0fb'; C_TGT = '#fdece3'; C_MID = '#fff6d6'
C_GATE = '#e9f7ea'; C_OUT = '#f3eef9'; C_ARM = '#eeeeee'

ax.text(0.35, 8.95, 'v4  GT-free 2D-3D crease PnP  (no GT / no annotation / no task training / no source sensor depth)',
        fontsize=12.5, weight='bold')

# ---------------- source ------------------------------------------------
box(ax, 0.3, 7.55, 2.1, 0.8, 'source RGB\nI', C_SRC, bold=True)
box(ax, 0.3, 6.45, 2.1, 0.8, 'mono depth\nD_s (DA3/Zoe)', C_SRC)
box(ax, 0.3, 5.35, 2.1, 0.8, 'scale-invariant\npreprocess  D vs cD', C_SRC)
box(ax, 0.3, 4.15, 2.1, 0.8, 'normals + plane\nlabels', C_SRC)
box(ax, 0.3, 2.85, 2.1, 1.0, '2D crease\ncandidates\n+ source patches', C_SRC, bold=True)
arrow(ax, (1.35, 7.55), (1.35, 7.25))
arrow(ax, (1.35, 6.45), (1.35, 6.15))
arrow(ax, (1.35, 5.35), (1.35, 4.95))
arrow(ax, (1.35, 4.15), (1.35, 3.85))

# ---------------- target ------------------------------------------------
box(ax, 13.6, 7.55, 2.1, 0.8, 'target measured\ndepth / cloud', C_TGT, bold=True)
box(ax, 13.6, 6.45, 2.1, 0.8, '3D points\n(metric)', C_TGT)
box(ax, 13.6, 5.35, 2.1, 0.8, 'connected\nsurface patches', C_TGT)
box(ax, 13.6, 4.15, 2.1, 0.8, 'finite creases\n(adjacency +\ncommon boundary)', C_TGT, bold=True)
box(ax, 13.6, 2.85, 2.1, 1.0, 'bilateral holdout\npoints  P_a / P_b\n(not used in fit)', C_TGT, bold=True)
arrow(ax, (14.65, 7.55), (14.65, 7.25))
arrow(ax, (14.65, 6.45), (14.65, 6.15))
arrow(ax, (14.65, 5.35), (14.65, 4.95))
arrow(ax, (14.65, 4.15), (14.65, 3.85))

# ---------------- coarse proposal --------------------------------------
box(ax, 5.0, 7.45, 6.0, 0.9,
    'A  frozen cross-modal matcher  (FreeReg diffusion+FCGF / MatchAnything-RoMa)\n'
    '2D-3D proposals  (u_i, Y_i)  ->  hierarchical PnP 20 -> 10 -> 5 px',
    C_MID, bold=True)
arrow(ax, (2.4, 7.95), (5.0, 7.9))
arrow(ax, (13.6, 7.95), (11.0, 7.9))

# ---------------- arms --------------------------------------------------
box(ax, 4.55, 6.55, 1.55, 0.7, 'B\nsame proposal table\nunified PnP', C_ARM, fs=7.4)
box(ax, 6.25, 6.55, 1.55, 0.7, 'C0\npoint+line, fixed\nidentity, no re-assoc', C_ARM, fs=7.4)
box(ax, 7.95, 6.55, 1.55, 0.7, 'C_res\nre-assoc, accept\nby line residual', C_ARM, fs=7.4)
box(ax, 9.65, 6.55, 1.55, 0.7, 'C_sup\nre-assoc, accept by\nbilateral support', C_GATE, fs=7.4, bold=True)
box(ax, 11.35, 6.55, 1.55, 0.7, 'D\nfixed u,Y; only\npoint-line residual', C_ARM, fs=7.4)
arrow(ax, (8.0, 7.45), (5.3, 7.25))
arrow(ax, (8.0, 7.45), (7.0, 7.25))
arrow(ax, (8.0, 7.45), (8.7, 7.25))
arrow(ax, (8.0, 7.45), (10.4, 7.25))
arrow(ax, (8.0, 7.45), (12.1, 7.25))

# ---------------- upgrade gate -----------------------------------------
box(ax, 5.0, 4.65, 6.0, 1.25,
    'CREASE UPGRADE GATE  (main claim)\n'
    'finite patch adjacency + common boundary + extrapolation/support/fit\n'
    'AND bilateral holdout support: P_a and P_b project inside the corresponding\n'
    'source patches (normal / depth-order consistent).  Fail -> keep point anchor.',
    C_GATE, fs=7.6, bold=False)
arrow(ax, (10.4, 6.55), (10.4, 5.9))
arrow(ax, (2.4, 3.35), (5.0, 4.9))
arrow(ax, (13.6, 3.35), (11.0, 4.9))

# ---------------- PnL ---------------------------------------------------
box(ax, 5.0, 3.35, 6.0, 0.85,
    '2D-3D crease PnL  (SE(3), no scale)\n'
    'r_k = l^T [ pi(K(R Y_k + t)); 1 ]  for two points on the finite segment',
    C_MID, fs=7.8)
arrow(ax, (8.0, 4.65), (8.0, 4.2))

# ---------------- refinement -------------------------------------------
box(ax, 5.0, 2.05, 6.0, 0.95,
    'P3 refinement (only after P2)\n'
    'crease reprojection DT (scale from measured post-P2 misalignment)\n'
    '+ point reprojection; point / line terms reported separately',
    C_OUT, fs=7.6)
arrow(ax, (8.0, 3.35), (8.0, 3.0))

# ---------------- verification -----------------------------------------
box(ax, 5.0, 0.75, 6.0, 0.95,
    'verification / rejection (diagnostic, not an error guarantee)\n'
    'observability rank/weak dirs + holdout consistency + pose-cluster margin\n'
    'silhouette only if re-rendered at the candidate pose; absolute coverage reported',
    C_OUT, fs=7.4)
arrow(ax, (8.0, 2.05), (8.0, 1.7))

# ---------------- annotations ------------------------------------------
ax.text(0.3, 1.9, 'NOT used:\nGT pose\nhuman annotations\nsource sensor depth\noracle upper bounds',
        fontsize=8.0, color='#a33', ha='left', va='top', linespacing=1.3)
ax.text(0.3, 2.55, 'scope:\nindoor structured\n(ScanNet / 3DMatch)\nKITTI: fallback A',
        fontsize=8.0, color='0.35', ha='left', va='top', linespacing=1.3)
ax.text(13.6, 1.9, 'key falsification:\nC_sup > C_res\n(same candidate / anchors /\noptimizer, only acceptance rule)',
        fontsize=8.0, color='#2a6', ha='left', va='top', linespacing=1.3)

plt.tight_layout()
plt.savefig('idea-stage/figures/creasepnp_pipeline_20261214.png', dpi=150, bbox_inches='tight')
print('saved idea-stage/figures/creasepnp_pipeline_20261214.png')
