"""Model flow diagram for E61: E14's matcher driven by *detected* structural
elements instead of human annotations.

Row 1 : image-side operator chain (structedge.py) -- DA3 depth -> 25 px normals
        -> plane labels -> boundary image -> split patches -> corners -> node.
Row 2 : cloud-side operator chain (planeworld/cloudstruct) -- 3D plane RANSAC
        -> per-point labels / 3D boundary -> patch corners -> node.
Right : the E14 machinery reused verbatim (type gate, relation matrix, LOO
        centroid residual, Umeyama with scale) and the evaluation.
Bottom: the three known failure modes this experiment has to survive.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, x, y, w, h, text, fc, ec='0.3', fs=8.4, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            weight='bold' if bold else 'normal', linespacing=1.3)


def arrow(ax, p, q, color='0.35', lw=1.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=10,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(15.5, 9.8))
ax.set_xlim(0, 15.5); ax.set_ylim(0, 9.8); ax.axis('off')

C_IMG = '#e8f0fb'; C_CLD = '#fdece3'; C_MID = '#fff6d6'; C_EVAL = '#e9f7ea'; C_BAD = '#fbe6e6'

ax.text(0.35, 9.45,
        'E61  E14 matcher on detected structural elements (no annotations, no training)',
        fontsize=12.5, weight='bold')

# ---------------- row 1: image side -----------------------------------------
ax.text(0.3, 8.85, 'image side  (structedge.py)', fontsize=9.2, weight='bold', color='#2b4d7e')
box(ax, 0.30, 7.95, 1.85, 0.65, 'RGB image\n640x480', C_IMG, bold=True, fs=8.0)
box(ax, 2.45, 7.95, 2.05, 0.65, 'DA3 monocular\ndepth (frozen)', C_IMG, fs=8.0)
box(ax, 4.80, 7.95, 2.05, 0.65, '25 px normals\n(windowed plane fit)', C_IMG, fs=8.0)
box(ax, 7.15, 7.95, 2.05, 0.65, 'plane labels\n(proto_planes)', C_IMG, fs=8.0)

box(ax, 7.15, 6.90, 2.05, 0.65, 'boundary image\n(label edges, 18 deg)', C_IMG, fs=8.0)
box(ax, 9.55, 6.90, 2.85, 0.65,
    'split labels by boundary lines\n(not by connected components)', C_MID, fs=7.7)
box(ax, 12.75, 6.90, 2.45, 0.65,
    'per-patch minAreaRect\n-> corners, centroid, normal', C_IMG, fs=7.5)
box(ax, 12.75, 5.95, 2.45, 0.55, 'image nodes (quad)', C_MID, fs=8.2, bold=True)

arrow(ax, (2.15, 8.27), (2.45, 8.27))
arrow(ax, (4.50, 8.27), (4.80, 8.27))
arrow(ax, (6.85, 8.27), (7.15, 8.27))
arrow(ax, (8.18, 7.95), (8.18, 7.55))
arrow(ax, (9.20, 7.22), (9.55, 7.22))
arrow(ax, (12.40, 7.22), (12.75, 7.22))
arrow(ax, (13.97, 6.90), (13.97, 6.50))

# ---------------- row 2: cloud side -----------------------------------------
ax.text(0.3, 5.45, 'cloud side  (planeworld / cloudstruct)', fontsize=9.2,
        weight='bold', color='#8a4a25')
box(ax, 0.30, 4.55, 1.85, 0.65, 'point cloud\n(world frame)', C_CLD, bold=True, fs=8.0)
box(ax, 2.45, 4.55, 2.05, 0.65, '3-D plane RANSAC\n(12 planes max)', C_CLD, fs=8.0)
box(ax, 4.80, 4.55, 2.05, 0.65, 'per-point labels\n+ 3-D boundary', C_CLD, fs=8.0)
box(ax, 7.15, 4.55, 2.85, 0.65,
    'patch corners in the plane frame\n(minAreaRect, inlier support)', C_CLD, fs=7.6)
box(ax, 10.30, 4.55, 2.35, 0.65, 'cloud nodes (quad)', C_MID, fs=8.2, bold=True)

arrow(ax, (2.15, 4.87), (2.45, 4.87))
arrow(ax, (4.50, 4.87), (4.80, 4.87))
arrow(ax, (6.85, 4.87), (7.15, 4.87))
arrow(ax, (10.00, 4.87), (10.30, 4.87))

# ---------------- right column: the matcher --------------------------------
box(ax, 12.75, 4.15, 2.45, 1.05,
    'E14 machinery (verbatim)\n\ntype gate  ·  relation matrix\n'
    '|cos n_i·n_j| , log(d_ij/med)  ·  aspect', C_MID, fs=7.2)
box(ax, 12.75, 3.38, 2.45, 0.62,
    'type-compatible\npermutation enumeration', C_MID, fs=7.6)
box(ax, 12.75, 2.61, 2.45, 0.62,
    'LOO centroid residual\n-> select one assignment', C_MID, fs=7.6)
box(ax, 12.75, 1.84, 2.45, 0.62, 'Umeyama with scale\n-> R, t, s', C_MID, fs=7.8, bold=True)
box(ax, 12.75, 1.07, 2.45, 0.62,
    'evaluation\nRRE / RTE vs GT, 7 pairs', C_EVAL, fs=7.6)

arrow(ax, (13.97, 5.95), (13.97, 5.20))
arrow(ax, (12.65, 4.87), (12.75, 4.80))
arrow(ax, (13.97, 4.15), (13.97, 4.00))
arrow(ax, (13.97, 3.38), (13.97, 3.23))
arrow(ax, (13.97, 2.61), (13.97, 2.46))
arrow(ax, (13.97, 1.84), (13.97, 1.69), ls='--')

# ---------------- note + failures -------------------------------------------
ax.text(0.3, 4.05,
        'Input into E61:  image side = structedge.py output, cloud side = planeworld / cloudstruct output.\n'
        'The matcher is NOT rewritten (E57c/E58 showed what happens if it is).\n'
        'Forbidden: GT T for node construction, sensor depth at inference, human corner annotations.',
        fontsize=8.4, color='0.25', va='top')

box(ax, 0.30, 1.10, 3.95, 1.45,
    'F1 coplanar merge\n\npair0: the two bin tops are one plane.\n'
    'Split faces by boundary lines, not by\nconnected components or DBSCAN.', C_BAD, fs=7.6)
box(ax, 4.45, 1.10, 3.95, 1.45,
    'F2 cloud sparsity\n\nA bin top has 933 points and a 2.05 m^2\n'
    'minAreaRect -> corner error ~10 cm.\nGate corners by inlier support.', C_BAD, fs=7.6)
box(ax, 8.60, 1.10, 3.95, 1.45,
    'F3 parallel-face swap\n\nOpposite walls fit equally well and the\n'
    'free scale absorbs the offset. Require a\none-to-one assignment + normal sign test.', C_BAD, fs=7.6)

plt.savefig('idea-stage/figures/e61_e14_detect.png', dpi=150, bbox_inches='tight',
            facecolor='white')
print('saved idea-stage/figures/e61_e14_detect.png')
