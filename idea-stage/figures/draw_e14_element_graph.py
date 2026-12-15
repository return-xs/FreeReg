"""E14 structure diagram: element nodes -> structural correspondence -> pose -> refine.

Layout: two input columns (image / cloud), one element-graph column, one
correspondence+pose column, one refinement column, plus the eval protocol strip.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = '#1f2937'
MUTED = '#6b7280'
ACC = '#0f766e'      # image side
ACC2 = '#7c3aed'     # cloud side
WARN = '#b45309'


def box(ax, x, y, w, h, title, body, edge, fc='white', fs=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                                linewidth=1.4, edgecolor=edge, facecolor=fc))
    ax.text(x + w / 2, y + h - 0.045, title, ha='center', va='top', fontsize=fs + 0.8,
            color=edge, fontweight='bold')
    ax.text(x + 0.025, y + h - 0.115, body, ha='left', va='top', fontsize=fs, color=INK,
            linespacing=1.5)


def arrow(ax, p, q, color=MUTED, style='-|>', lw=1.5, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13,
                                 linewidth=lw, color=color,
                                 connectionstyle=f'arc3,rad={rad}'))


fig, ax = plt.subplots(figsize=(15.5, 8.6))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

ax.text(0.5, 0.975, 'E14 · element-node structural correspondence (training-free)',
        ha='center', va='top', fontsize=14.5, color=INK, fontweight='bold')
ax.text(0.5, 0.938, 'the missing work after edge detection: correspond STRUCTURES, not edge pixels',
        ha='center', va='top', fontsize=9.6, color=MUTED)

# ---- column 1: inputs
box(ax, 0.015, 0.575, 0.185, 0.325, 'Image side',
    'RGB I\n\nmultichannel LSD\n(gray / value / sat)\n\nquads, lines, curved\nloops; closed loops\n-> element candidates\n\nlift with depth D\n(DA3, scale s unknown)',
    ACC)
box(ax, 0.015, 0.245, 0.185, 0.30, 'Cloud side',
    'P (metric, colorless)\n\nnormal clusters ->\nplanar patches\n\npatch boundary ->\nquads / rectangles\n\nplane x plane ->\nvertical edges\ncylinders',
    ACC2, fs=7.8)

# ---- column 2: element node
box(ax, 0.235, 0.50, 0.185, 0.40, 'Element = ONE node',
    'canonical frame\n  c   (centroid)\n  n   (normal)\n  e1,e2 (in-plane axes)\n  w,h (extents)\n  type in {quad, line,\n           cylinder}\n\nscale-free attributes:\n  aspect w/h, normal angle\n  to gravity, relation set\n\n(a can\'s round rim is ONE\n point-like node: its centroid)',
    WARN)

# ---- column 3: graph + matching
box(ax, 0.455, 0.60, 0.215, 0.30, 'Element graph G',
    'nodes  V = elements\nedges  E = relations\n  coplanar / parallel /\n  orthogonal / same-height /\n  adjacent / size-ratio\n\ngraph is invariant to pose\nand (mostly) to modality',
    ACC)
box(ax, 0.455, 0.245, 0.215, 0.31, 'Structural matching',
    '1. type + aspect gating\n2. relation-consistent\n   graph matching\n   (n<=8: exhaustive;\n    else spectral/RRWM)\n3. NO identity is given\nthe matcher must recover\nwhich quad is which',
    ACC2)

# ---- column 4: pose
box(ax, 0.705, 0.60, 0.275, 0.30, 'Initial pose from node landmarks',
    'matched nodes -> 3D-3D\ncorrespondences of CENTROIDS\n(one point per element)\n\n>=3 non-collinear nodes\n-> Umeyama (s,R,t)\n  s free iff DA3 depth\n\nRANSAC over node triples\n+ graph-consistency score',
    '#1d4ed8')
box(ax, 0.705, 0.245, 0.275, 0.31, 'Refinement INSIDE elements',
    'after the coarse pose exists:\n  correspond rim / corner samples\n  by cyclic order in the\n  element frame\n  -> edge ICP (point-to-line)\n  -> re-fit (s,R,t)\n\nthis is where sub-pixel\ncorner work belongs',
    '#1d4ed8')

# ---- eval strip
box(ax, 0.015, 0.015, 0.965, 0.185, 'Protocol (frozen before running)', '',
    MUTED, fc='#f9fafb', fs=7.6)
ax.text(0.032, 0.132,
    'GT pose goes ONLY to the scorer; hand-given element identities are labelled as such.\n'
    'solver self-check first: synthetic consistent observations + fixed metric geometry -> noise-free must be numerically exact\n'
    'conditions: (i) E13 corner-PnP  (ii) node-centroid Umeyama  (iii) + inside-element refinement  (iv) whiteboard/edge ALONE (no synergy claim)\n'
    '20 pre-registered perturbations (plane offset, normal, corner jointly) -> require >=18/20 pass\n'
    'metrics: RRE, RTE = ||t_est - t_gt|| (camera-centre error separately); no threshold tuned on mit_76',
    ha='left', va='top', fontsize=7.3, color=INK, linespacing=1.55)

# arrows
arrow(ax, (0.200, 0.72), (0.233, 0.72), ACC)
arrow(ax, (0.200, 0.40), (0.233, 0.45), ACC2)
arrow(ax, (0.420, 0.72), (0.453, 0.75), WARN)
arrow(ax, (0.420, 0.45), (0.453, 0.40), WARN)
arrow(ax, (0.562, 0.595), (0.562, 0.560), ACC, lw=1.2)
arrow(ax, (0.665, 0.75), (0.703, 0.75), '#1d4ed8')
arrow(ax, (0.665, 0.40), (0.703, 0.40), '#1d4ed8')
arrow(ax, (0.842, 0.595), (0.842, 0.560), '#1d4ed8', lw=1.2)

plt.tight_layout()
plt.savefig('idea-stage/figures/e14_element_graph_20261210.png', dpi=160, bbox_inches='tight')
print('saved idea-stage/figures/e14_element_graph_20261210.png')
