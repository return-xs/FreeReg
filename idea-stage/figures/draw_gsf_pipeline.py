"""Draw the GSF inference pipeline (training-free) as a PNG."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, xy, w, h, text, fc='#e8f0fe', ec='#3b5bdb', fs=9):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015,rounding_size=0.015',
                                linewidth=1.2, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)


def arrow(ax, a, b, text='', color='#495057', ls='-', tx=None, ty=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12,
                                 linewidth=1.2, color=color, linestyle=ls,
                                 shrinkA=2, shrinkB=2,
                                 connectionstyle='arc3,rad=0'))
    if text:
        x = tx if tx is not None else (a[0] + b[0]) / 2
        y = ty if ty is not None else (a[1] + b[1]) / 2
        ax.text(x, y, text, ha='center', va='center', fontsize=7.5, color='#343a40',
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9))


fig, ax = plt.subplots(figsize=(15, 8.0))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

# column 1: inputs
box(ax, (0.01, 0.78), 0.16, 0.10, 'Source RGB\n(frozen)', fc='#fff4e6', ec='#e8590c')
box(ax, (0.01, 0.58), 0.16, 0.10, 'Target point cloud\n(depth / LiDAR)', fc='#fff4e6', ec='#e8590c')

# column 2: depth + structure
box(ax, (0.21, 0.78), 0.17, 0.10, 'Frozen monocular\ndepth D_s\n(Zoe / DA3)', fc='#f3f0ff', ec='#7048e8')
box(ax, (0.21, 0.58), 0.17, 0.10, 'Structure extraction\nplanes / normals /\ngravity axis g', fc='#f3f0ff', ec='#7048e8')

# column 3: glance / sweep / early stop
box(ax, (0.43, 0.76), 0.19, 0.12, 'GLANCE\nco-visibility / registrability\nscore s0', fc='#ebfbee', ec='#2b8a3e')
box(ax, (0.43, 0.50), 0.19, 0.18, 'SWEEP\nfor yaw theta_k about g:\n  render P at [R_k | 0]\n  depth scale + 2D corr -> t_k\n  structural score s_k', fc='#e7f5ff', ec='#1971c2', fs=8.5)
box(ax, (0.43, 0.31), 0.19, 0.11, 'EARLY STOP\nmargin(s1, s2) >= tau ?\nelse add views', fc='#fff9db', ec='#f08c00')

# column 4: fixate / select / gate
box(ax, (0.67, 0.50), 0.19, 0.18, 'FIXATE\ntop-K pattern search\n(3 rot + 3 trans)\nscore = structural count', fc='#e7f5ff', ec='#1971c2', fs=8.5)
box(ax, (0.67, 0.31), 0.19, 0.11, 'SELECT\nsupport >= 0.95 max\n then min trim error', fc='#e7f5ff', ec='#1971c2')
box(ax, (0.67, 0.12), 0.19, 0.11, 'GATE\nbest support / coverage\n>= tau_gate ?', fc='#ebfbee', ec='#2b8a3e')

# outputs
box(ax, (0.90, 0.19), 0.09, 0.09, 'POSE\n(R,t)', fc='#d3f9d8', ec='#2b8a3e', fs=8)
box(ax, (0.90, 0.05), 0.09, 0.09, 'ABSTAIN', fc='#ffe3e3', ec='#c92a2a', fs=8)

# arrows
arrow(ax, (0.17, 0.83), (0.21, 0.83))
arrow(ax, (0.17, 0.63), (0.21, 0.63))
arrow(ax, (0.295, 0.78), (0.295, 0.68))
arrow(ax, (0.38, 0.83), (0.43, 0.82))
arrow(ax, (0.38, 0.63), (0.43, 0.63))
arrow(ax, (0.525, 0.76), (0.525, 0.68), 'co-visible', tx=0.57, ty=0.72)
arrow(ax, (0.62, 0.64), (0.67, 0.64), 'top-K', tx=0.645, ty=0.615)
arrow(ax, (0.525, 0.50), (0.525, 0.42), 'scores', tx=0.57, ty=0.46)
# early stop: insufficient -> back to sweep (left loop)
arrow(ax, (0.43, 0.365), (0.39, 0.365), '', color='#f08c00')
ax.add_patch(FancyArrowPatch((0.39, 0.365), (0.39, 0.55), arrowstyle='-', linewidth=1.2,
                             color='#f08c00', linestyle='--'))
arrow(ax, (0.39, 0.55), (0.43, 0.55), 'add views', color='#f08c00', tx=0.405, ty=0.575)
# early stop: enough -> fixate (right, up, right)
arrow(ax, (0.62, 0.365), (0.64, 0.365), 'enough evidence', tx=0.60, ty=0.39)
ax.add_patch(FancyArrowPatch((0.64, 0.365), (0.64, 0.585), arrowstyle='-', linewidth=1.2,
                             color='#495057'))
arrow(ax, (0.64, 0.585), (0.67, 0.585))
arrow(ax, (0.765, 0.50), (0.765, 0.42))
arrow(ax, (0.765, 0.31), (0.765, 0.23))
arrow(ax, (0.86, 0.20), (0.90, 0.235), 'yes', tx=0.88, ty=0.205)
arrow(ax, (0.86, 0.15), (0.90, 0.10), 'no', tx=0.88, ty=0.14)

ax.text(0.01, 0.96, 'GSF: Glance-Sweep-Fixate (training-free, correspondence-free I2P)',
        fontsize=13, fontweight='bold', color='#212529')
ax.text(0.01, 0.015, 'No task-specific training. Frozen monocular depth + measured point cloud. '
        'Scores are depth-consistency support with structural focus.', fontsize=8, color='#495057')

plt.tight_layout()
plt.savefig('idea-stage/figures/gsf_pipeline_20261206.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/gsf_pipeline_20261206.png')
