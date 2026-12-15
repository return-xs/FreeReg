"""Draw the bidirectional cross-modal key structural edge extraction + merge pipeline."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path('idea-stage/figures/e0c_biedge_pipeline.png')
fig, ax = plt.subplots(figsize=(16, 11.5))
ax.set_xlim(0, 16); ax.set_ylim(0, 11.5); ax.axis('off')

def box(x, y, w, h, title, lines, fc='#eef3fb', ec='#2f5d8a', fs=8.3, tfs=9.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.12',
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w/2, y + h - 0.14, title, ha='center', va='top', fontsize=tfs,
            weight='bold', color='#17324d')
    if lines:
        ax.text(x + w/2, y + h - 0.45, '\n'.join(lines), ha='center', va='top',
                fontsize=fs, color='#22313f', linespacing=1.3)

def arr(x1, y1, x2, y2, color='#2f5d8a'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=15, lw=1.8, color=color))

ax.text(8, 11.35, 'Training-Free Bidirectional Cross-Modal Key Structural Edge Extraction + Merge',
        ha='center', va='top', fontsize=14.5, weight='bold', color='#10243a')
ax.text(8, 10.95, 'User direction: target depth/cloud primary -> helps RGB; RGB+DA3 depth primary -> helps target depth; then merge',
        ha='center', va='top', fontsize=9.5, color='#44576b', style='italic')

# Inputs
box(0.3, 8.45, 4.4, 2.15, 'TARGET (primary geometry)',
    ['target dense depth / point cloud (sparse, holes)',
     'depth-first geometry: planes, normals, creases C,',
     'occlusion boundaries B, plane boundaries P;',
     'visibility / two-surface (no cross-edge inpaint);',
     '3D finite segments + uncertainty + provenance',
     'NOTE: observed target edges are the anchor'],
    fc='#fdf1e6', ec='#a85a1e', fs=8.1)
box(11.3, 8.45, 4.4, 2.15, 'SOURCE (appearance + DA3 depth)',
    ['source RGB (high-res but texture/shadow/noise)',
     '+ DA3 metric depth / normals / plane labels;',
     'geometry-validated RGB edge proposals;',
     'price: RGB texture/lighting/shadow false edges',
     'must be gated by geometry support;',
     'source has accurate 2D boundary localization'],
    fc='#eaf6ee', ec='#2e7d4f', fs=8.1)

box(4.9, 8.45, 6.2, 2.15, 'POSE HYPOTHESES + CROSS-VIEW RENDERING',
    ['GLOBAL PATH: raw structure angle/adjacency/normalized-distance compatibility graph;',
     '  bidirectional soft matching -> multi-peak scale + pose hypotheses H; A arm = parallel proposer',
     'H top-K + covariance; Render T->S/S->T with z-buffer + uncertainty band (prior only, NOT independent observation)',
     'No reliable H: pose-free grammar prior mode / abstain; never use GT'],
    fc='#f3eefc', ec='#6b4fa0', fs=7.4)
arr(2.5, 8.45, 5.2, 8.0); arr(13.5, 8.45, 10.8, 8.0)

# Branch 1 left
box(0.3, 4.9, 7.1, 2.75, 'BRANCH T->S  (target geometry primary -> helps RGB)',
    ['1) render target geometry to source view for each pose hypothesis H;',
     '   geometry_support(u,v), expected edge type / 3D direction / visibility',
     '2) RGB + DA3 edges are used ONLY inside geometry-supported uncertainty band:',
     '   - sub-pixel localization + gap filling along supported boundary;',
     '   - texture / lighting / shadow edges outside/incompatible support are REJECTED',
     '3) MUST output raw RGB localization residual r_loc + DA3 consistency; rendered H geometry is prior, not proof;',
     '   ancestry = raw RGB/DA3 pixels; multi-H conflict -> multi-peak/ambiguous/abstain',
     'OUT: SOURCE structural edges + r_loc (continuity, geometry-typed, uncertainty-aware)'],
    fc='#e8f1ff', ec='#1f4e8c', fs=7.9)
arr(5.2, 8.0, 3.8, 7.65)

# Branch 2 right
box(8.6, 4.9, 7.1, 2.75, 'BRANCH R->T  (RGB + DA3 primary -> helps target depth)',
    ['1) source structure evidence: Branch T->S edges + RGB/DA3 validated edges;',
     '   types, 3D direction, dihedral, visibility, uncertainty',
     '2) render source evidence to target view for each pose hypothesis H (z-buffer)',
     '3) complete/clean target depth edges across holes / stripes / breaks:',
     '   - two-surface foreground/background local fits at occlusion boundaries (no cross-edge inpaint)',
     '   - accept completion only with source hint + target local surface/visibility support;',
     '   - reject RGB texture/shadow without target raw support; reject stripe salt-noise;',
     '   MUST output target boundary ownership/gap constraint g_target; holes=unknown (no inpaint);',
     '   provenance: observed_raw vs completed (completed cannot support the H that generated it)',
     'OUT: TARGET structural edges + g_target (metric 3D, provenance/ancestry-tagged)'],
    fc='#fdeee9', ec='#a33', fs=7.9)
arr(10.8, 8.0, 12.2, 7.65)
arr(7.4, 6.25, 8.6, 6.25); arr(8.6, 5.8, 7.4, 5.8)  # branch coupling
ax.text(8.0, 5.55, 'fixed 1-2 iteration coupling\n(no self-confirmation; depth anchor)', ha='center', va='top', fontsize=7.4, color='#555')

# Merge
box(1.2, 1.75, 13.6, 2.95, 'MERGE: uncertainty / visibility / provenance-aware edge-level fusion (NOT union)',
    ['candidates: 3D finite segment + type C/B/P + support + covariance Sigma + RAW-EVIDENCE ANCESTRY + visibility + provenance',
     'sparse compatibility graph: covariance-normalized 3D/2D line distance + undirected direction + type + overlap + visibility; fixed-budget RANSAC',
     'DEDUP by raw ancestry: same-source cluster total weight frozen; NO double boost from same raw evidence;',
     '  distinct raw ancestry consensus -> covariance-weighted sub-pixel/3D fusion (RGB localization + geometry metric)',
     '  geometry-only observed edge -> keep with honest uncertainty; RGB-only no geometry support -> reject (texture/shadow)',
     '  completed edge -> only with raw target support + frozen length/bandwidth cap; cannot support the H that generated it',
     '  conflict / multi-H disagreement -> explain by occlusion/visibility else downgrade or ABSTAIN (ambiguity set)',
     '  gap bridging: collinear/plane-continuous raw-supported chains only; never across depth jump/visibility boundary',
     '  spatial-block holdout acceptance: blocks used for proposal/fitting cannot self-accept; keyness includes pose observability',
     'OUT: both-view structural edge networks + ancestry/provenance/visibility; M3 vs M0 single / M1 union / M2 vote / M4 late fusion'],
    fc='#fff8e1', ec='#a67c00', fs=7.5)
arr(3.8, 4.9, 5.0, 4.5); arr(12.2, 4.9, 11.0, 4.5)

# Downstream
box(1.2, 0.10, 7.0, 1.35, 'DOWNSTREAM (pose-first, training-free)',
    ['structure graph matching / pose hypotheses / refinement; metrics: RRE/RTE + disaster rate + official RR + IR + FPS',
     'GT only in separate eval; non-adjacent large-baseline split; identity & A baselines; provenance/abstention reported'],
    fc='#eaf6ee', ec='#2e7d4f', fs=7.0)
box(8.8, 0.10, 6.0, 1.35, 'FALLBACK / RISK CONTROL',
    ['pose-free grammar prior mode if H unreliable; raw observed depth anchors stay valid;',
     'wrong-H self-proof test first; fix Kabsch & use non-adjacent large-baseline split;',
     'if cross-view warp fails to beat single-branch / pose-free -> stop coupling, keep honest negative result'],
    fc='#f5f5f5', ec='#555', fs=7.0)
arr(8.0, 1.75, 4.7, 1.47); arr(11.8, 1.75, 11.8, 1.47)

plt.savefig(OUT, dpi=170, bbox_inches='tight')
print('saved', OUT)
