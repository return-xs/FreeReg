"""Draw the E0c pipeline: structural edges -> edge-intersection corners -> graph matching."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path('idea-stage/figures/e0c_edge_intersection_pipeline.png')
fig, ax = plt.subplots(figsize=(16, 11.5))
ax.set_xlim(0, 16); ax.set_ylim(0, 11.5); ax.axis('off')

def box(x, y, w, h, title, lines, fc='#eef3fb', ec='#2f5d8a', fs=8.6, tfs=9.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.12',
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w/2, y + h - 0.14, title, ha='center', va='top', fontsize=tfs,
            weight='bold', color='#17324d')
    if lines:
        ax.text(x + w/2, y + h - 0.45, '\n'.join(lines), ha='center', va='top',
                fontsize=fs, color='#22313f', linespacing=1.32)

def arr(x1, y1, x2, y2, color='#2f5d8a'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=15, lw=1.8, color=color))

ax.text(8, 11.35, 'E0c: Training-Free Structural Edge-Intersection Corner Graph (pose-first)',
        ha='center', va='top', fontsize=15, weight='bold', color='#10243a')
ax.text(8, 10.95, 'Key corners = supported intersections of key structural edges — NOT detector keypoints or bare crease endpoints',
        ha='center', va='top', fontsize=10, color='#44576b', style='italic')

# Row 1: inputs
box(0.3, 8.55, 4.7, 2.0, 'SOURCE  (RGB + DA3 metric depth)',
    ['RGB image I  +  DA3 depth D_s',
     'perspective normals N_s (using K_S)',
     'plane labels L_s + connected components',
     'C edges: plane-plane crease segments',
     'B edges: plane boundary segments',
     'I edges: image lines validated by depth jump /',
     '   normal turn (texture lines rejected), lifted to 3D'],
    fc='#eaf6ee', ec='#2e7d4f', fs=8.2)
box(11.0, 8.55, 4.7, 2.0, 'TARGET  (colourless point cloud / depth)',
    ['sensor depth D_t + point cloud',
     'PCA normals N_t',
     'plane labels L_t + connected components',
     'C edges: plane-plane crease segments',
     'B edges: physical plane boundaries',
     '   (FOV / occlusion cuts excluded)',
     'finite support + covariance per edge'],
    fc='#fdf1e6', ec='#a85a1e', fs=8.2)

# Row 2: edge network + context
box(4.0, 6.35, 8.0, 1.95, 'STRUCTURAL EDGE NETWORK  (per side, explicit edges)',
    ['edge e = (line p + t u, finite interval, type C/B/I, dihedral/convexity, support length, incident faces, covariance)',
     'support gate: points on BOTH sides inside covariance-scaled band; near-parallel planes (<20 deg) not intersected',
     'FOV-clipped segment length is never used as a constraint; I-type is geometry-class soft-compatible with C/B',
     'edge endpoints alone are NOT corners; an edge only contributes to a corner when it meets another supported edge'],
    fc='#edf4fc', ec='#2f5d8a', fs=7.8)
arr(2.65, 8.55, 4.0, 7.6); arr(13.35, 8.55, 12.0, 7.6)

# Row 3: corners + signature
box(0.3, 3.95, 7.6, 2.05, 'EDGE INTERSECTIONS = KEY CORNERS',
    ['two non-parallel edges with 3D closest distance < tau(uncertainty),',
     'intersection inside BOTH finite support intervals, and solid adjacency evidence:',
     '   C-C (3-plane corner) | C-B (T-junction / wall-floor junction) | B-B (planar corner)',
     '   I-C / I-I (image structural line junction lifted to 3D via D_s)',
     'reject extension-line fake corners (E64); reject FOV/occlusion T-cuts; deduplicate within covariance',
     'corner signature: position x, ordered incident edge types + undirected directions,',
     '   inter-edge angle, per-edge dihedral/convexity, support length, block-resample stability, adjacency'],
    fc='#fff8e1', ec='#a67c00', fs=8.1)
arr(6.0, 6.35, 4.1, 6.0)

box(8.4, 3.95, 7.3, 2.05, 'FACE / PLANE CONTEXT  (grouped, no double counting)',
    ['plane (n, d, support, covariance); 3-plane / 4-plane context optional',
     'plane constraint used only AFTER a pose is proposed (or as grouped soft term)',
     'corner + its incident directions + shared plane support are ONE observation group:',
     '   each group counted once in scoring / information; no independent-evidence inflation',
     'visibility / support consistency re-checked after pose',
     'multi-modal output: separated pose modes preserved; abstain when unsupported'],
    fc='#f3eefc', ec='#6b4fa0', fs=8.1)
arr(12.0, 6.35, 12.0, 6.0)

# Row 4: matching
box(2.2, 1.55, 11.6, 2.05, 'CORRESPONDENCE: SECOND-ORDER GRAPH MATCHING  (training-free)',
    ['nodes = corners; edges = actual structural edges connecting corners (plus incident-direction frame)',
     '1st-order soft gate: incident edge type combination, inter-edge angle, dihedral / convexity',
     '2nd-order compatibility of pairs (i->j),(k->l): relative distance ratio, undirected edge-angle difference,',
     '   incident-edge direction consistency (u ~ +-u, covariance-normalized), edge type compatibility',
     'sparse compatibility graph (top-k per node) -> fixed-budget RANSAC over compatible triples;',
     'spectral score only for hypothesis ordering, max-clique only offline reference; partial matching allowed',
     'top-K hypotheses kept, no GT anywhere in method'],
    fc='#e8f1ff', ec='#1f4e8c', fs=8.2)
arr(4.1, 3.95, 6.5, 3.60); arr(12.0, 3.95, 9.5, 3.60)

# Row 5: pose + ablation
box(0.3, 0.10, 7.7, 1.35, 'POSE SOLVE + VERIFY',
    ['corner point residual + undirected edge-direction SOFT residual (covariance-normalized, shared-support grouped)',
     'robust IRLS + optional plane refinement -> top-K modality clustering -> pose / ambiguity / abstain'],
    fc='#ffe9e9', ec='#a33', fs=7.4)
box(8.3, 0.10, 7.4, 1.35, 'E0c 2x2 ABLATION + PRE-REGISTERED METRICS',
    ['old primitive (E0b: triple corner + crease endpoint) x {1st, 2nd order};  new edge-intersection x {1st, 2nd order}',
     'same budget/seeds/frozen thresholds; IR = true output correspondences / output correspondences; RR = top-1 20 deg/0.5 m (abstain=fail); RRE/RTE; FPS incl. DA3+extraction+search; GT only in separate eval'],
    fc='#f5f5f5', ec='#555', fs=7.0)
arr(5.5, 1.55, 5.5, 1.45); arr(10.5, 1.55, 10.5, 1.45)

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT, dpi=170, bbox_inches='tight')
print('saved', OUT)
