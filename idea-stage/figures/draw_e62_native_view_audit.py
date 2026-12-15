"""Flow diagram for E62: density / depth / edge audit of the cloud's OWN view.

Top    : the cloud is already in its frame's camera coordinates, so the view is
         the identity projection with the dataset K (no GT pose).
Left   : the dense reference for scoring only -- depth_<cloud_idx>.png of the
         same frame (median |dz| vs the cloud = 8 mm on pair 0).
Right  : the four arms under test.
Bottom : the six gates; any core gate failing stops the densification route.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, x, y, w, h, text, fc, ec='0.3', fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            weight='bold' if bold else 'normal', linespacing=1.3)


def arrow(ax, p, q, color='0.35', lw=1.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=10,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(15.5, 9.4))
ax.set_xlim(0, 15.5); ax.set_ylim(0, 9.4); ax.axis('off')

C_A = '#e8f0fb'; C_B = '#fdece3'; C_C = '#fff6d6'; C_G = '#e9f7ea'; C_X = '#fbe6e6'

ax.text(0.35, 9.0, 'E62  native cloud view: density / depth / edge audit (no GT pose in the method)',
        fontsize=12.5, weight='bold')

# inputs
box(ax, 0.3, 7.6, 2.5, 0.8, 'cloud_XXX.npy\n(camera frame of XXX)', C_A, bold=True, fs=8.2)
box(ax, 3.3, 7.6, 2.5, 0.8, 'identity projection\nwith the dataset K', C_A, fs=8.2)
box(ax, 6.3, 7.6, 2.5, 0.8, 'native depth image\n(sparse z-buffer)', C_A, fs=8.2)
box(ax, 9.6, 7.6, 3.0, 0.8, 'reference: depth_XXX.png\nof the same frame (eval only)', C_G, fs=8.0)

arrow(ax, (2.8, 8.0), (3.3, 8.0))
arrow(ax, (5.8, 8.0), (6.3, 8.0))
arrow(ax, (8.8, 8.0), (9.6, 8.0), ls='--')

# arms
ax.text(0.3, 6.85, 'four arms (same 7 pairs / 5 scenes)', fontsize=9.2, weight='bold')
box(ax, 0.3, 5.9, 3.3, 0.75, 'A  sparse z-buffer\n1 px per point, 640 and 160', C_B, fs=8.0)
box(ax, 3.95, 5.9, 3.3, 0.75, 'B  E22b global linear\ninterpolation (griddata)', C_B, fs=8.0)
box(ax, 7.6, 5.9, 3.3, 0.75, 'C  160x120 + depth-gated\n1 px splat', C_C, fs=8.0)
box(ax, 11.25, 5.9, 3.3, 0.75, 'D  3-D cldn / cld2\nprojected to the native plane', C_B, fs=8.0)

arrow(ax, (7.55, 7.6), (1.95, 6.65))
arrow(ax, (7.55, 7.6), (5.6, 6.65))
arrow(ax, (7.55, 7.6), (9.25, 6.65))
arrow(ax, (7.55, 7.6), (12.9, 6.65))

# metrics
box(ax, 0.3, 4.3, 5.1, 1.1,
    'depth metrics (vs depth_XXX)\ncoverage of valid reference pixels · median |dz| · p90\n'
    'median z_render / z_ref · holes without 3-D support', C_A, fs=7.8)
box(ax, 5.7, 4.3, 5.1, 1.1,
    'edge metrics at 1 % pixel budget\nsil recall @1 px · crease recall @2 px\n'
    'precision drop vs the sparse arm', C_A, fs=7.8)
box(ax, 11.1, 4.3, 3.45, 1.1, 'timing\n<= 3x the direct\n3-D operator', C_A, fs=7.8)

arrow(ax, (1.95, 5.9), (2.2, 5.4)); arrow(ax, (5.6, 5.9), (3.6, 5.4))
arrow(ax, (9.25, 5.9), (6.0, 5.4)); arrow(ax, (12.9, 5.9), (8.6, 5.4))
arrow(ax, (9.25, 5.9), (12.8, 5.4), color='0.55')

# gates
ax.text(0.3, 3.9, 'gates (any core gate failing stops the densification route)', fontsize=9.2,
        weight='bold')
box(ax, 0.3, 2.35, 4.9, 1.35,
    'G1  coverage\nvalid-depth coverage >= 90 %\nno-support new pixels <= 10 %', C_G, fs=7.8)
box(ax, 5.35, 2.35, 4.9, 1.35,
    'G2  depth fidelity\n|median(z_render/z_ref - 1)| <= 2 %\nnon-edge median <= 2 cm, p90 <= 5 cm', C_G, fs=7.8)
box(ax, 10.4, 2.35, 4.9, 1.35,
    'G3  edges at 1 % budget\nsil >= .70 @1 px · crease >= .50 @2 px\n>= 3/5 scenes better, precision -<= .02', C_G, fs=7.8)

box(ax, 0.3, 0.75, 7.4, 1.15,
    'Failure outcome (still publishable): the dense native image is NOT a primary\n'
    'structural input; keep the 3-D operators (cldn / cld2) with a 3-D support index.', C_X, fs=8.2)
box(ax, 8.0, 0.75, 7.0, 1.15,
    'Pass outcome: the native view is accepted -> E61 (matcher on detected\n'
    'elements) may restart, but only after a 2b dropping / rejection mechanism.', C_G, fs=8.2)

plt.savefig('idea-stage/figures/e62_native_view_audit.png', dpi=150, bbox_inches='tight',
            facecolor='white')
print('saved idea-stage/figures/e62_native_view_audit.png')
