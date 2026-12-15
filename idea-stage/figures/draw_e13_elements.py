"""E13: structural-element correspondence — elements (quads/contours), not pixels, are the unit."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15.5, 8.8))
ax.set_xlim(0, 15.5)
ax.set_ylim(0, 8.8)
ax.axis('off')

C = {'img': '#dbeafe', 'cloud': '#fde2e2', 'elem': '#fff4d6',
     'match': '#ede9fe', 'pose': '#dcfce7', 'bad': '#fee2e2', 'probe': '#e0f2fe'}


def box(x, y, w, h, text, color, fs=8.2, bold=False, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                                fc=color, ec='#334155', lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')


def arrow(x1, y1, x2, y2, color='#334155', ls='-', lw=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=14, lw=lw, color=color,
                                 shrinkA=2, shrinkB=2, linestyle=ls))


ax.text(0.2, 8.55, 'E13 (plan): structural elements are the matching unit — a detected element is a '
        'correspondence hypothesis, not a pixel', fontsize=12, fontweight='bold', va='top')

# two channels
box(0.2, 6.55, 2.3, 1.15, 'image\nRGB+DA3 depth\nstructural edges', C['img'], fs=8.0)
box(0.2, 4.95, 2.3, 1.15, 'cloud render\nat candidate pose\ndepth + normal edges', C['cloud'], fs=8.0)

box(2.85, 6.35, 2.55, 1.55,
    'contours -> split at junctions\n-> polygon approx\n-> quads / rects\n'
    '(partial quads allowed:\n3 sides + occlusion)', C['elem'], fs=7.7)
box(2.85, 4.75, 2.55, 1.55,
    'same on the rendered depth,\nthen back-project corners\n-> 3D element\n'
    '(metric size known)', C['elem'], fs=7.7)
arrow(2.5, 7.1, 2.85, 7.1)
arrow(2.5, 5.5, 2.85, 5.5)

# descriptors + context
box(5.85, 5.55, 2.7, 2.35,
    'element descriptor\n\n'
    'shape: side ratios, angles,\naspect, area\n'
    'context: neighbour elements\n(distance, relative angle)\n'
    'depth: metric size (cloud)\n/ relative (image)', C['elem'], fs=7.6)
arrow(5.4, 7.1, 5.85, 6.9)
arrow(5.4, 5.5, 5.85, 6.2)

box(5.85, 3.3, 2.7, 1.85,
    'the bin example\n\n'
    'two bin-top rectangles in the\nimage; the black-bag one is\n'
    'NOT a complete quad ->\n'
    'partial-quad / rim detection\nis required, or it is missed', C['bad'], fs=7.5, ls='--')
arrow(7.2, 5.55, 7.2, 5.15, color='#0284c7', ls='--')

# element matching
box(9.0, 5.35, 2.75, 2.55,
    'element matching\n\n'
    'unary: shape + context\n'
    'pairwise: relative angle /\n distance between elements\n'
    '-> assignment (Hungarian)\n'
    '-> RANSAC over element\n pairs (a wrong element\n is one outlier)', C['match'], fs=7.5)
arrow(8.55, 6.7, 9.0, 6.7)

# correspondence + pose
box(12.2, 5.55, 3.0, 2.3,
    'correspondences from a match\n\n'
    'corners -> 4 well-localised\n 2D-3D pairs per element\n'
    'edge samples parameterised by\n arc length from corners\n'
    '(no sliding: the corner anchors\n the parameter)\n'
    '-> PnP', C['pose'], fs=7.4)
arrow(11.75, 6.7, 12.2, 6.7)

# why it fixes E12
box(0.2, 1.35, 15.0, 1.65,
    'why this fixes the E12 failure:  pixel matches were "on the right edge, not at the right point" '
    '(1-4 px systematic bias, spatially smooth R^2 0.5-0.8).\n'
    'A corner is unique in both directions; a matched quad fixes the edge parameterisation, so the '
    'correspondence stops sliding. Element consensus (how many\n'
    'elements agree) is also a stronger verifier than pixel inlier count, and the context graph gives '
    'extra evidence (two similar bin tops -> check the neighbours).',
    C['probe'], fs=8.0, ls='--')

# context probing loop
box(9.0, 3.05, 2.75, 1.55,
    'context probe (loop)\n\nafter a candidate element match,\n'
    'look for the same neighbour\npattern around it;\n'
    'conflict -> re-open matching', C['probe'], fs=7.5)
arrow(10.4, 5.35, 10.4, 4.6, color='#0284c7', ls='--')
arrow(9.0, 3.8, 8.55, 3.8, color='#0284c7', ls='--')

ax.text(0.2, 0.75, 'evaluation: element recall (does the bag-top rectangle exist in both?), element-match '
        'precision, then pose from corner+edge PnP on 7 pairs x 4 views.',
        fontsize=8, color='#475569')
ax.text(0.2, 0.42, 'stop rule: if element recall on p5/p6 stays below ~4 matched elements, the detector '
        '(not the matcher) is the blocker; report that before touching pose estimation.',
        fontsize=8, color='#475569')

plt.savefig('idea-stage/figures/e13_elements_20261210.png', dpi=300,
            bbox_inches='tight', facecolor='white')
print('saved')
