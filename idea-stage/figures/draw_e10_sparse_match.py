"""Diagram for E10: sparse-target matching — diagnosis + front-end swap."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15, 6.6))
ax.set_xlim(0, 15); ax.set_ylim(0, 6.6); ax.axis('off')

C = {'img': '#dbeafe', 'cloud': '#fde2e2', 'feat': '#e6f4ea',
     'match': '#fff4d6', 'pose': '#ede9fe', 'bad': '#fee2e2'}


def box(x, y, w, h, text, color, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                                fc=color, ec='#374151', lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=14, lw=1.4, color='#374151'))


# inputs
box(0.2, 4.6, 2.7, 1.2, 'RGB photo\nstructural edges\n(v4.3, ~18k px)', C['img'])
box(0.2, 2.5, 2.7, 1.2, 'point cloud\nstructural edges\n(crease + junction)', C['cloud'])
box(0.2, 0.9, 2.7, 1.0, 'candidate pose T_c\n(GT / rotx5 / roty5 / t0.1)', C['pose'], fs=9)

# render
box(3.6, 2.4, 2.4, 1.5, 'render at T_c\nz-buffer depth\n+ visibility check', C['cloud'], fs=9)
arrow(2.9, 3.1, 3.6, 3.1)
arrow(2.9, 1.4, 3.6, 2.45)

# frozen front-end
box(3.6, 4.2, 2.4, 1.6,
    'frozen front-end\nA: EfficientLoFTR\nB: RoMa (DINOv2)\nweights frozen', C['feat'], fs=9)
arrow(2.9, 5.2, 3.6, 5.2)

# anchors
box(6.7, 4.3, 2.3, 1.3, 'source anchors\nall image edge px\nn = 18k', C['img'], fs=9)
box(6.7, 2.4, 2.3, 1.3, 'target anchors\nvisible projected\ncloud edges, n = 378', C['cloud'], fs=9)
arrow(6.0, 5.0, 6.7, 5.0)
arrow(6.0, 3.0, 6.7, 3.0)

# matches + assoc
box(9.6, 3.5, 2.4, 2.1,
    'matches\n(A) mutual NN + ratio\n    0.92\n(B) RoMa conf ≥ 0.2\n\n3D: nearest visible\ncloud edge ≤3 px,\nelse render-depth lift',
    C['match'], fs=8.6)
arrow(9.0, 5.0, 9.6, 4.9)
arrow(9.0, 3.0, 9.6, 3.9)

# PnP + refine
box(12.7, 3.6, 2.1, 1.8, 'RANSAC PnP\nSQPNP, 8 px\nfixed seed', C['pose'], fs=9)
arrow(12.0, 4.6, 12.7, 4.6)
box(12.6, 1.6, 2.3, 1.5,
    'point-line joint\nrefinement (+L)\nsoft-L1 reproj +\nline residuals', C['pose'], fs=8.6)
arrow(13.75, 3.6, 13.75, 3.1)

box(9.6, 1.3, 2.5, 1.6, 'pose T̂\nRRE / RTE\npass = RRE≤5°,\nRTE(t)≤0.1 m', C['pose'], fs=9)
arrow(12.6, 2.3, 12.1, 2.1)

# rejected branch
box(6.7, 0.7, 2.3, 1.2,
    'rejected:\ntop-K pool, displacement\nvote, USAC P3P,\ntranslation RANSAC',
    C['bad'], fs=8.4)
ax.text(11.65, 0.45, 'diagnosis: p5 rank 0.51 (null≈0.03) — descriptor, not assignment;\n'
                     'p6 wrong matches form a coherent consensus',
        fontsize=8.6, color='#374151', ha='center')

ax.text(0.2, 0.2,
        'E10: same anchors/association/PnP; only the frozen front-end changes. '
        'A = LoFTR 10/28; A+L 13/28; B 9/28; B+L 17/28 (1.52°/0.055 m).\n'
        'Sparse pairs: scene0457_022 13.9°→1.5°/0.041 m; scene0457_023 no match → '
        '8.6°/0.553 m (still fails). GT is used only for scoring.',
        fontsize=8.6, color='#374151', va='bottom')
ax.set_title('E10 — sparse rendered-target matching: diagnose assignment, then swap the front-end',
             fontsize=13, pad=8)

plt.tight_layout()
out = 'idea-stage/figures/e10_sparse_match_20261209.png'
plt.savefig(out, dpi=160, bbox_inches='tight')
print('wrote', out)
