import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(16.8, 8.8))
ax.set_xlim(0, 16.8); ax.set_ylim(0, 8.8); ax.axis('off')

def box(x, y, w, h, t, fc, fs=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06', fc=fc, ec='#333', lw=1.2))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs)

def arr(x1, y1, x2, y2, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.35, color='#222'))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.06, label, fontsize=6.0, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.14', fc='white', ec='none', alpha=.9))

ax.text(0.2, 8.55, 'SSCOF M0 Observation Audit — build key-object-layout cards and test observation signal (proposed exploratory audit)',
        fontsize=10.0, weight='bold')
ax.text(0.2, 8.25, 'training-free; frozen SAM3/DA3 inference only; no GT/labels in card construction; GT only offline audit/controls; no threshold classification; no default change; no new module/formula deployed',
        fontsize=6.9)

box(0.25, 6.55, 3.7, 1.45,
    'SOURCE (inference)\nRGB + frozen DA3 predicted depth + fixed K\nfrozen SAM3 raw forward_grounding\n20 fixed prompts x 200 raw queries\nno Processor score/0.5 filter / no NMS / no threshold\nfull-image logits interpolate -> sigmoid -> exact coarse grid',
    '#dbeafe', 6.4)
box(0.25, 4.75, 3.7, 1.55,
    'Source owner map (GPU0 low-util)\nowner(x)=argmax_j score_j*p_j(x)\nwinner-take-all; continuous score, no threshold\nsave owner int16 + best_weight float32\nper unique source frame (63; cache key RGB hash)',
    '#dcfce7', 6.5)
box(0.25, 2.95, 3.7, 1.55,
    'Source layout cards (CPU)\nfor each owner cell: weighted 3D centroid,\nweight=mass, principal extents (from DA3 depth)\ntop-K fixed budget (K=16,32; no threshold)\ncontrol: source geometry-only k-means cards',
    '#fef3c7', 6.3)

box(4.35, 6.55, 3.7, 1.45,
    'TARGET (inference, colorless)\npoint cloud (N,3) geometry only\nno RGB, no semantics, no target SAM3/ID\nfixed seed subsample budget 3000 points',
    '#e0e7ff', 6.5)
box(4.35, 4.75, 3.7, 1.55,
    'Target geometric proto-cards (NO semantics)\nA) fixed-K k-means clusters (K=16,32,64; seed0)\n   center/weight/extents\nB) density-voxel occupancy peaks (res=16, top=32)\nC) seed1 stability control for kmeans32\nNO object identity claim; just occupancy grouping',
    '#fef3c7', 6.3)

box(8.55, 5.55, 4.0, 1.75,
    'Unlabeled layout audit (offline only)\nsymmetric nearest-centroid distance between\nT_s2t(source card centers) and target card centers\nnormalized by target cloud bbox diagonal\nNO semantic correspondence / NO oracle upper bound\n(centroid layout only; extent descriptors recorded)',
    '#f5d0fe', 6.4)
box(8.55, 3.55, 4.0, 1.7,
    'Offline checks on fixed 72 pairs\n1) GT pose distance vs near/far perturbation controls\n   (near +/-3deg,0.05m; far +/-15deg,0.25m)\n2) frozen 14-slot bank diagnostic ranking by -layout_d\n   selected RR/RRE/RTE/bad, AUC, repairs/regressions\n3) seed stability K=32; card/owner counts; failures',
    '#d1fae5', 6.3)
box(12.9, 4.9, 3.55, 2.4,
    'Decision from M0 (exploratory, pre-registered for M1)\nWhich construction yields stable observation signal?\n- source SAM3 top-K cards vs source geometry control\n- target kmeans vs voxel vs seed stability\n- does GT layout distance beat controls?\n- does layout ranking recover correct bank candidates?\nIf no signal: return to architecture design, do NOT\nwrite scoring formulas/weights; if signal: propose\nminimal C/D/E modules + equal-budget M1 controls.\nDefault StructBank-MEV frozen; no thresholds/GT in cards.',
    '#fee2e2', 6.2)

box(0.25, 0.75, 16.2, 1.45,
    'Repro: experiments/freereg_objlayout/{source_owner_cards.py, objlayout_probe.py, test_objlayout_units.py}; outputs output/freereg_objlayout/{source_owner/, m0_layout_audit.json/.log};\n'
    'fixed pairs output/freereg_instancefield/pilot_pairs.json (72 = 7S dev56 + SN 16 distinct scenes);\n'
    'timing separately records owner load/source cards/target cards/eval; source owner extraction and CPU audit timings disclosed separately (not end-to-end FPS).',
    '#f1f5f9', 6.7)

arr(2.1, 6.55, 2.1, 6.30, 'DA3 + raw masks')
arr(2.1, 4.75, 2.1, 4.50, 'owner + depth')
arr(6.2, 6.55, 6.2, 6.30, 'point cloud')
arr(6.2, 4.75, 8.0, 5.9, 'target cards')
arr(3.95, 3.75, 8.55, 6.0, 'source cards')
arr(6.2, 6.55, 8.55, 6.5, 'target cards')
arr(10.5, 5.55, 10.5, 5.25, 'layout d')
arr(12.55, 4.4, 12.9, 5.2, 'signal?')
arr(9.5, 3.55, 4.0, 2.4, 'runtime stats')
arr(14.6, 4.9, 14.6, 4.5, 'choose construction')

plt.tight_layout()
plt.savefig('idea-stage/figures/objlayout_m0_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/objlayout_m0_flow.png')
