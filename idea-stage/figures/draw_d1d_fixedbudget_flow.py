import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(15, 8.2))
ax.set_xlim(-0.1, 15); ax.set_ylim(0, 8.2); ax.axis('off')


def box(x, y, w, h, t, fc, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05',
                                fc=fc, ec='#333', lw=1.15))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)


def arr(x1, y1, x2, y2, l=None, rad=0.0):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=1.35, color='#222',
                                connectionstyle=f'arc3,rad={rad}'))
    if l:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, l, fontsize=6.6, color='#333',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.14', fc='white', ec='none', alpha=.85))

ax.text(0.15, 7.95,
        'D1-D fixed-budget multi-channel proposal fusion + continuous multi-evidence verification (7Scenes test 2629; GT only offline eval)',
        fontsize=10.6, weight='bold')

# Column 1: inference-visible inputs
box(0.25, 5.55, 3.35, 1.85,
    'Inference-visible inputs (no GT)\nsource DA3 depth Ds + target cloud Q + K\nH x W camera grid\nstructural caches: src + tgt_conf_adap_v2\n(DA3 + cloud only; GT poses/depth never read)',
    '#dbeafe', 7.3)

# Column 2: frozen proposal streams
box(0.25, 3.25, 3.35, 1.75,
    'Frozen proposal channels (GT-free)\nanchor T0 = TF-Global V2 default top1\nD4 rank0..12 (TF-Global structural candidates)\nSP rank0..12 (dense_grid+raw; >=10, 7S underfill)\nall 23-26 proposals counted as search budget',
    '#e0e7ff', 7.1)

# D1-D fixed budget fusion
box(0.25, 0.85, 3.35, 1.75,
    'D1-D fixed-budget bank fusion (selector independent)\nstream = D4_0, SP_0, D4_1, SP_1, ...\nanchor kept first; exact numeric duplicate (atol 1e-9) skipped\nretain first 13 unique proposals -> bank <= 14\n7S all 14 poses: 2626 pairs 7 D4+6 SP; 1 pair 6 D4+7 SP;\n2 pairs 8 D4+5 SP (duplicate-induced backfill)\nunretained proposals still counted in cost',
    '#fef3c7', 6.9)

# Column 3: channel extraction on retained bank (all 27 channel values can be sliced for ablations)
box(4.25, 4.95, 4.25, 2.45,
    'Continuous evidence channels (per candidate T; no thresholds)\nE_D5: frozen D5 (point_cache_2500 + filled_target_field)\nE_normal_dot / E_edge_cd: FixedSourceViewObjective\n   (dense_source_grid + raw_target_field components)\nE_rot: multi-scale normal kernel kappas {5,10,25,50}\nE_nn_abs: 400-pt nearest-neighbor normal alignment\nall caches/representations GT-free; nonfinite -> pair failure',
    '#dcfce7', 7.0)

box(4.25, 2.35, 4.25, 1.85,
    'Per-bank normalization + frozen score\nz_c = population zscore over retained bank \n  (ddof=0; std <= 1e-12 -> zeros)\nS_d1d = 3*z_D5 + 4*z_normal_dot + 2*z_edge_cd\n        + 2*z_rot + 1*z_nn_abs\nargmax S_d1d; tie = candidate order (anchor first)\nselected ORIGINAL T returned unchanged; no refinement',
    '#fde68a', 7.1)

# Column 4: outputs + attribution
box(9.25, 5.05, 5.45, 2.35,
    'D1-D main output (new_multiev)\nbank = d1d_bank_14 (anchor + interleaved D4/SP)\nselector = d1d_multiev (five continuous channels)\nno training, no GT in selection, no threshold gate, no pose edit\n-> unified AGENTS v2 offline eval fixed denominator 2629\n   RR >= raw .397845; RRE/RTE/bad_rate/bad_total non-degraded',
    '#fce7f3', 7.5)

box(9.25, 2.25, 5.45, 2.35,
    'Frozen 2x2 attribution (same features, same pair set)\nold_bank_14 x D5 (old_d5) | old_bank_14 x d1d_multiev (old_multiev)\nnew_bank_14 x D5 (new_d5) | new_bank_14 x d1d_multiev (new_multiev)\n+ D1-A intermediate: old_d1a / new_d1a\noffline proposal coverage: oracle RR=1, RRE<5, RTE<0.1, both\nseparate proposal gain vs selector gain; duplicates/budget audited',
    '#e2e8f0', 7.0)

box(0.25, 0.12, 14.45, 0.52,
    'Formal acceptance: fixed manifest 2629; baseline protocol check; historical D5 27-bank parity; bank membership; valid-pose protection;'
    ' selection timing disclosed as selection-only (not end-to-end FPS); exploration bias disclosed (frozen constants re-run).',
    '#f8fafc', 7.3)

# Edges
arr(1.92, 5.55, 1.92, 5.00, 'Ds,Q,K,caches')
arr(1.92, 3.25, 1.92, 2.60, 'anchor + D4/SP provenance')
arr(3.60, 1.72, 4.25, 4.95, 'retained T (<=14)', rad=-0.18)
ax.plot([3.60, 4.25], [5.0, 5.0], color='#222', lw=1.2)
arr(3.60, 4.95, 4.25, 5.0)
arr(6.38, 4.95, 6.38, 4.20, '5 channels')
arr(6.38, 2.35, 6.38, 1.80, 'score + argmax')
arr(8.50, 3.25, 9.25, 5.65, 'main result', rad=-0.12)
arr(8.50, 2.55, 9.25, 3.15, 'same channels sliced old/new banks', rad=-0.1)

plt.tight_layout()
plt.savefig('idea-stage/figures/d1d_fixedbudget_multievidence_flow.png', dpi=180,
            bbox_inches='tight')
print('saved idea-stage/figures/d1d_fixedbudget_multievidence_flow.png')
