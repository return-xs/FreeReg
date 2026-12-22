import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(16, 9.5))
ax.set_xlim(0, 16); ax.set_ylim(0, 9.5); ax.axis('off')
def box(x, y, w, h, t, fc, fs=7.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05',
                                fc=fc, ec='#333', lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2, l=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=1.5, color='#222'))
    if l:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, l, fontsize=6.8, color='#222',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.9))
ax.text(0.2, 9.18, 'StructBank-MEV-MR follow-up: geometry-weight x2 attribution control + ScanNet full 551 evaluation',
        fontsize=11.5, weight='bold')
ax.text(0.2, 8.86, 'Training-free; no GT in selection; no threshold classification; default config frozen. Both input branches enter formula/argmax independently; all GT-only work is after the evidence barrier.',
        fontsize=7.3, color='#333')

# Input branches (independent)
box(0.2, 6.35, 3.45, 2.2,
    'Input branch A: 7Scenes reusable GT-free evidence\n'
    'output/freereg_d1d/multirep_evidence_7s.json\n'
    'stored channels: D5, raw/fill FixedSourceView\n'
    'components, rot, nn; candidate IDs / pose hashes;\n'
    'candidate-set indices; prior 6 formulas x 3 sets\n'
    'reuse boundary: source SHA256 + provenance recorded\n'
    'NO rescoring; NO GT read', '#dbeafe', 7.0)
box(0.2, 1.25, 3.45, 4.75,
    'Input branch B: ScanNet full 551 (new GT-free Phase 1)\n'
    'whitelisted inference manifest (no GT pose fields)\n'
    'frozen proposals:\n'
    '  anchor TF_GLOBAL_CONF_ADAP_V2.json records\n'
    '  D4 tf_candidates_scannet551.json rows\n'
    '  SP raw/filled/point structural_full_scannet551\n'
    '    rep_{dense_grid_raw,dense_grid_filled,point2500_raw}\n'
    'proposal sanitized to identity + T only\n'
    '(strip RR/RRE/time); worker sees only\n'
    'image/cloud/target_cloud/intrinsics/scene\n'
    'K parsed from intrinsics (3x3 finite, positive f)\n'
    'da3 depth, target_cloud, structural caches exist\n'
    'GT poses/metrics/annotations never loaded', '#e0e7ff', 6.9)

# Branch-local processing
box(4.05, 6.35, 3.35, 2.2,
    'Refresh path A (7S only, CPU)\n'
    'validate 2629 pairs via whitelist + proposal IDs/order\n'
    '+ three set indices; recompute set-local\n'
    'population zscore (ddof=0) from stored\n'
    'channels for all 7 pre-registered formulas;\n'
    'assert prior 6 formulas x 3 sets unchanged;\n'
    'argmax candidate T (ties: candidate order)', '#dcfce7', 7.0)
box(4.05, 1.25, 3.35, 4.75,
    'Phase 1 path B (ScanNet, 24 CPU workers)\n'
    'per pair, GT-free:\n'
    '1) FixedSourceView(dense_source_grid x\n'
    '   raw_target_field, filled_target_field)\n'
    '2) D5 point_cache_2500 + filled target\n'
    '3) D1-A rotation kernel; nn_abs (seed 0)\n'
    '4) build candidate sets:\n'
    '   current_bank14\n'
    '   bank_b14_rr4 (anchor + interleaved 4 streams)\n'
    '   pool_unique (numeric dedup, first retained)\n'
    '5) set-local population zscore (ddof=0)\n'
    '   + 7 pre-registered formulas + argmax\n'
    '   (no training / threshold / refinement / GT)\n'
    'raw/fill bank replay assertions <=1e-9', '#dcfce7', 7.0)

# Barrier
box(7.75, 4.15, 2.35, 2.35,
    'PHASE-1 BARRIER\n'
    'save ALL evidence\n'
    '(selections + scores)\n'
    'to JSON with\n'
    'allow_nan=False\n'
    'BEFORE loading any\n'
    'GT metrics or\n'
    'archived comparisons', '#fde68a', 7.2)

# Phase 2
box(10.55, 4.15, 5.25, 2.35,
    'Phase 2 offline evaluator (GT-only, after barrier)\n'
    'load allrep_candidate_metrics_{7s,scannet}.json\n'
    '+ archived default / DA3 / raw references with\n'
    '  fixed source, branch, SHA256 and full precision\n'
    'strict join (pair_id, stream, rank, pose_hash);\n'
    'column lengths == n_pool_raw; duplicate_of membership\n'
    'channel / T / selected metric / default summary parity <=1e-9\n'
    'AGENTS v2: scene-macro RR, RRE/RTE mean+median,\n'
    'bad_rate (invalid retained in denominator), bad_total, valid;\n'
    'IR/FMR = null (pose-only N/A); coverage; paired identity', '#fce7f3', 6.85)

# Outputs
box(10.55, 0.95, 5.25, 2.85,
    'Results / reporting\n'
    '7Scenes four-cell attribution (geom weight 6 vs 12; raw vs split):\n'
    '  M_raw5 / M_dual_avg / M_raw5_geomx2 / M_dual;\n'
    '  primary pool_unique: M_dual vs M_raw5_geomx2 with paired\n'
    '  repair/regression exact macro-diff; report all 7x3;\n'
    '  no "significance"/"gain mainly from x2" overclaim\n'
    'ScanNet full 551: main object pool_unique x M_dual;\n'
    '  report ALL 7 formulas x 3 sets and exact deltas to\n'
    '  default / DA3 / raw; per-scene, coverage, paired;\n'
    '  auxiliary comparisons only; no ScanNet tuning\n'
    'outputs: summary_7s_control.json, summary_scannet.json,\n'
    'evidence JSON, logs; no default config change', '#fee2e2', 6.9)

# Footer
box(0.2, 0.15, 15.6, 0.55,
    'Constraints: training-free; no GT in selection; no hard-threshold classification; no sample deletion; no dataset-specific parameter tuning; exploratory/transfer diagnostic, not independent blind confirmation; end-to-end FPS not measured this round.',
    '#f8fafc', 7.2)

# Real data-flow arrows
arr(3.65, 7.45, 4.05, 7.45, '')
arr(3.65, 3.62, 4.05, 3.62, '')
arr(7.40, 7.20, 7.75, 6.15, '')
arr(7.40, 3.80, 7.75, 4.55, '')
arr(10.10, 5.32, 10.55, 5.32, 'saved evidence only')
arr(13.17, 4.15, 13.17, 3.80, 'audited metrics')
plt.tight_layout()
plt.savefig('idea-stage/figures/multirep_control_scannet_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/multirep_control_scannet_flow.png')
