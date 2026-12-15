"""E64 flow diagram: cleaned image edges -> visible corners; rotated cloud view
-> fused planes -> extended-plane intersections -> 8 object corners -> PnP.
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


fig, ax = plt.subplots(figsize=(15.5, 9.6))
ax.set_xlim(0, 15.5); ax.set_ylim(0, 9.6); ax.axis('off')

C_I = '#e8f0fb'; C_C = '#fdece3'; C_M = '#fff6d6'; C_G = '#e9f7ea'

ax.text(0.35, 9.2, 'E64  rotate-observe + plane extension -> object corners (training-free)',
        fontsize=12.5, weight='bold')

# ---------------- image side ------------------------------------------------
ax.text(0.3, 8.6, 'image side: clean the skeleton, keep only visible structure', fontsize=9.2,
        weight='bold', color='#2b4d7e')
box(ax, 0.3, 7.55, 2.3, 0.65, 'RGB + DA3', C_I, bold=True, fs=8.2)
box(ax, 2.9, 7.55, 2.5, 0.65, '25 px side-plane score\n(17 px wide band)', C_I, fs=7.8)
box(ax, 5.7, 7.55, 2.9, 0.65, 'ridge NMS + spur prune\n(<15 px) + visibility gate', C_I, fs=7.6)
box(ax, 8.9, 7.55, 2.5, 0.65, '1-2 px visible skeleton\n<= 6 components', C_I, fs=7.8)
box(ax, 11.7, 7.55, 3.0, 0.65, 'visible corners (4-7 per bin)\nfrom edge intersections', C_M, fs=7.6, bold=True)
for a, b in [((2.6, 7.87), (2.9, 7.87)), ((5.4, 7.87), (5.7, 7.87)),
             ((8.6, 7.87), (8.9, 7.87)), ((11.4, 7.87), (11.7, 7.87))]:
    arrow(ax, a, b)

# ---------------- cloud side ------------------------------------------------
ax.text(0.3, 6.85, 'cloud side: rotate, observe, fuse, extend', fontsize=9.2,
        weight='bold', color='#8a4a25')
box(ax, 0.3, 5.7, 2.3, 0.7, 'ROI point set\n(object level)', C_C, bold=True, fs=8.2)
box(ax, 2.9, 5.7, 2.5, 0.7, 'N azimuths around\nROI centroid (up=gravity)', C_C, fs=7.8)
box(ax, 5.7, 5.7, 2.9, 0.7, 'per-view depth + normals\n+ plane boundaries (25 px)', C_C, fs=7.6)
box(ax, 8.9, 5.7, 2.5, 0.7, '3-D fusion\n1 cm voxel, view count', C_C, fs=7.8)
box(ax, 11.7, 5.7, 3.0, 0.7, 'plane RANSAC\ntop / sides / bottom', C_C, fs=7.8)
for a, b in [((2.6, 6.05), (2.9, 6.05)), ((5.4, 6.05), (5.7, 6.05)),
             ((8.6, 6.05), (8.9, 6.05)), ((11.4, 6.05), (11.7, 6.05))]:
    arrow(ax, a, b)

box(ax, 11.7, 4.55, 3.0, 0.75,
    'extend planes -> 2-plane lines\n-> 3-plane intersections', C_M, fs=7.6, bold=True)
box(ax, 8.4, 4.55, 3.0, 0.75, 'corner validation\ninside bbox + support + views', C_M, fs=7.6)
box(ax, 5.1, 4.55, 3.0, 0.75, '8 corners per bin\n(6-8 recovered)', C_M, fs=7.8, bold=True)
arrow(ax, (13.2, 5.7), (13.2, 5.3))
arrow(ax, (11.7, 4.92), (11.4, 4.92))
arrow(ax, (8.4, 4.92), (8.1, 4.92))

# ---------------- correspondence + pose ------------------------------------
box(ax, 4.6, 2.95, 3.3, 0.9,
    'correspondence on CORNERS\nvisible 4-7  <->  3-D 8\n(no plane patches)', C_M, fs=7.8, bold=True)
box(ax, 8.4, 2.95, 2.6, 0.9, '2D-3D PnP\n(scale from PnP)', C_M, fs=8.0)
box(ax, 11.4, 2.95, 3.3, 0.9, 'coarse pose\nRRE / RTE vs GT', C_G, fs=8.0, bold=True)
arrow(ax, (13.2, 4.55), (12.0, 3.85), color='0.45')
arrow(ax, (11.7, 7.55), (7.5, 3.85), color='0.45', ls='--')
arrow(ax, (7.9, 3.4), (8.4, 3.4))
arrow(ax, (11.0, 3.4), (11.4, 3.4))

# ---------------- gates ------------------------------------------------------
ax.text(0.3, 2.5, 'gates (pre-registered)', fontsize=9.2, weight='bold')
box(ax, 0.3, 1.15, 4.7, 1.2,
    'H1 image cleanup\ncomponents <= 6 · fragments <20 px <= 2\nwidth <= 4 px · precision not lower', C_G, fs=7.6)
box(ax, 5.2, 1.15, 4.7, 1.2,
    'H2 rotation gain\ncorners per bin >= 6 (native <= 3)\ncorner error <= 3 cm vs annotation', C_G, fs=7.6)
box(ax, 10.1, 1.15, 4.7, 1.2,
    'H3 corners beat centroids\nRTE <= 0.18 m (centroid 0.257 m)\nRRE not worse than 7.24 deg', C_G, fs=7.6)

ax.text(0.3, 0.55,
        'Why: a centroid averages 8 constraints into 1; corners keep 4-7 independent 2D-3D constraints, which is what fixes translation.  '
        'Rotation does not invent unscanned surfaces; it makes grazing faces fronto-parallel and lets extended planes meet where no point was sampled.',
        fontsize=8.0, color='0.25', va='bottom')

plt.savefig('idea-stage/figures/e64_rotate_corners.png', dpi=150, bbox_inches='tight',
            facecolor='white')
print('saved idea-stage/figures/e64_rotate_corners.png')
