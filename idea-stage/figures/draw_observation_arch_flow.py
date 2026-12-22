import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(17.2, 9.8))
ax.set_xlim(0, 17.2); ax.set_ylim(0, 9.8); ax.axis('off')

def box(x, y, w, h, t, fc, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06', fc=fc, ec='#333', lw=1.2))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs)

def arr(x1, y1, x2, y2, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.35, color='#222'))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.08, label, fontsize=6.0, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.14', fc='white', ec='none', alpha=.9))

ax.text(0.2, 9.55, 'SSCOF: Support-Surface Constellation Observation Flow — human-observation architecture (proposed; modules/formulas intentionally open)',
        fontsize=9.9, weight='bold')
ax.text(0.2, 9.24, 'training-free; no task training; inference/hypotheses never read GT/labels; no hard-threshold classification; source RGB+DA3 (+source masks); target colorless cloud (N,3); frozen default unchanged',
        fontsize=6.9)

# Stage A / inputs
box(0.25, 7.45, 3.7, 1.35,
    'SOURCE INPUTS (observed)\nRGB image + frozen DA3 predicted depth\n(+ frozen SAM3 raw soft masks; fixed prompts,\nno project confidence threshold)\nscale/gravity/normal-sign in observation contract',
    '#dbeafe', 6.5)
box(0.25, 5.65, 3.7, 1.5,
    'A. Room frame & support surfaces\nobserved planes / gravity / support cards\n(floor, tabletop, shelf, bed, walls...)\nfields tagged observed vs inferred;\nuncertainty recorded; key structural edges inherited',
    '#dcfce7', 6.4)
box(0.25, 3.75, 3.7, 1.55,
    'B. Source object cards on supports\nvisible mask + DA3 depth -> support assignment\nvisible footprint/height/centroid/axis\nrelative spacing / adjacency / visible occlusion\nprovenance: visible envelope, NOT full object volume',
    '#fef3c7', 6.3)

box(4.35, 7.45, 3.75, 1.35,
    'TARGET INPUT (observed)\ncolorless point cloud (N,3) only\nno RGB, no semantics, no target SAM3,\nno target instance ID / no acquisition view',
    '#e0e7ff', 6.5)
box(4.35, 5.65, 3.75, 1.5,
    'A. Room frame & support surfaces\ngeometry-only dominant planes / gravity\nsupport surfaces; no semantics;\nsupport-missing/wall/floor-only cases\nretained in same flow (structural fallback path)',
    '#dcfce7', 6.4)
box(4.35, 3.75, 3.75, 1.55,
    'B. Occupancy on target supports\nvisible height/occupancy profile above each support\nfixed-budget geometric peaks/blobs (NOT semantic IDs)\nvisible footprint ranges / voids marked unknown\nsplit/merge allowed; no target free-space claim',
    '#fef3c7', 6.3)

# Stage C
box(8.55, 5.55, 4.15, 2.05,
    'C. Support-surface constellation hypotheses\n1) support-surface correspondence / room-frame constraints\n   (gravity + plane normals + observed extents)\n2) fixed-budget salient observed occupancy / object cards\n   geometric intrinsic attributes + relative constellation vectors\n3) generate fixed number of pose hypotheses;\n   split/merge + symmetry/permutation hypotheses allowed\nno semantic identity / no color matching; independent equal-slot budget',
    '#f5d0fe', 6.2)
box(8.55, 3.15, 4.15, 1.95,
    'C-fallback: existing frozen bank\n(StructBank-MEV 14 slots; unchanged default)\nused as fixed-budget fallback / comparison;\nnew constellation hypotheses evaluated under\nequal-slot budget, NOT reranking-only claim',
    '#e0e7ff', 6.2)

# Stage D
box(13.0, 5.35, 3.95, 2.5,
    'D. Explanation ledger (minimal evidence, must change decision)\nfor each candidate pose: fixed evidence ownership/denominator\n(no candidate-dependent shrinking; repeated masks no double vote)\n- observed support/contact consistency (unknown if unobserved)\n- occupancy constellation: footprint/height/spacing/order\n- visible surface / occlusion consistency (no free-space proof)\n- room frame / key structural-edge consistency\nledger: matched / support / conflict / unknown / unexplained;\ndecisions only from observed evidence; contradictions not invented',
    '#d1fae5', 5.75)
box(13.0, 3.15, 3.95, 1.95,
    'E. Fixed one-round local re-observation (removable)\nno threshold trigger: every pair one pre-registered region,\nselected by continuous disagreement across top hypotheses\nre-sample / higher-res source mask+DA3 or re-render target\nvisible surface for ALL candidates on same region;\nmust read previously unprocessed detail; equal-cost random\nre-observe control; same frame = not independent new view',
    '#fee2e2', 5.9)

box(8.55, 1.35, 4.15, 1.45,
    'Observation contract (frozen before modules/formulas)\nfixed coordinate/scale sources (DA3 metric, target native);\nnormal sign, gravity source, observed vs inferred fields;\nfixed evidence denominator per pair; no hard thresholds;\ncontinuous support + fixed budgets; no target free space',
    '#f1f5f9', 6.0)
box(13.0, 1.35, 3.95, 1.45,
    'Output / decision\npose + explanation ledger + unresolved ambiguity\n(no threshold classifier; no GT); default StructBank-MEV frozen;\nnext: architecture feasibility audit (M0) then equal-budget arms\n(struct base / plain geometric graph / constellation / +ledger / +reobserve / random reobserve);\nKILL if no gain over controls / wide CI / latency budget',
    '#fde68a', 5.75)

# arrows
arr(2.1, 7.45, 2.1, 7.15, 'planes/gravity')
arr(2.1, 5.65, 2.1, 5.30, 'supports')
arr(6.2, 7.45, 6.2, 7.15, 'planes/gravity')
arr(6.2, 5.65, 6.2, 5.30, 'supports')
arr(3.95, 6.35, 4.35, 6.35, 'room frame')
arr(3.95, 4.55, 4.35, 4.55, 'support-space layout')
arr(3.95, 4.1, 8.55, 5.9, 'source cards')
arr(8.1, 4.1, 8.55, 5.9, 'target occupancy')
arr(6.2, 3.75, 6.2, 3.30, 'support/occupancy')
arr(8.1, 3.8, 8.55, 4.2, '')
arr(12.7, 6.3, 13.0, 6.3, 'pose hypotheses')
arr(12.7, 4.15, 13.0, 4.3, 'fallback candidates')
arr(14.5, 5.35, 14.5, 5.10, 'ledger')
arr(14.5, 3.15, 14.5, 2.80, 'if needed')
arr(13.0, 4.1, 12.7, 4.1, 're-observe once')
arr(14.0, 5.35, 12.7, 5.65, 'disagreement region')

plt.tight_layout()
plt.savefig('idea-stage/figures/observation_arch_flow_20261221.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/observation_arch_flow_20261221.png')
