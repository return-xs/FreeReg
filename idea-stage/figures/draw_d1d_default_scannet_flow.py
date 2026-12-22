import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(15, 8.0))
ax.set_xlim(-0.1, 15); ax.set_ylim(0, 8.0); ax.axis('off')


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

ax.text(0.15, 7.78,
        'D1-D default configuration (frozen v2): 7Scenes full 2629 + ScanNet full 551; GT only offline evaluation',
        fontsize=10.5, weight='bold')

box(0.25, 5.45, 3.25, 1.95,
    'Inference-visible inputs (no GT)\nsource DA3 depth Ds + target cloud Q + K\nH x W camera grid\nstructural caches: src + tgt_conf_adap_v2\n(7Scenes 2629 pairs; ScanNet 551 pairs)\nsame config file config/d1d_default.yaml',
    '#dbeafe', 7.1)
box(0.25, 3.15, 3.25, 1.85,
    'Frozen proposal channels (GT-free)\nanchor T0 = TF-Global V2 default top1\nD4 rank0..12 (TF-Global candidates)\nSP rank0..12 (dense_grid+raw; min 10)\nall generated proposals counted as budget',
    '#e0e7ff', 7.1)
box(0.25, 0.82, 3.25, 1.82,
    'D1-D fixed-budget bank fusion (selector independent)\nstream = D4_0, SP_0, D4_1, SP_1, ...\nanchor kept; numeric duplicate (rtol=0, atol1e-9) skipped\nretain first 13 unique proposals -> bank <= 14\n(7S: 2626 pairs 7 D4+6 SP; 1 pair 6+7; 2 pairs 8+5)\nunderfill legal; unretained still counted in cost',
    '#fef3c7', 6.9)

box(4.1, 4.85, 4.15, 2.55,
    'Continuous evidence channels (per candidate T; no thresholds)\nE_D5: frozen D5 (point_cache_2500 + filled_target_field)\nE_normal_dot / E_edge_cd: FixedSourceViewObjective\n   (dense_source_grid + raw_target_field)\nE_rot: multi-scale normal kernel kappas {5,10,25,50}\nE_nn_abs: 400-pt seed0 nearest-neighbor normal alignment\nGT-free; nonfinite/cache/SE3 failure -> explicit pair failure',
    '#dcfce7', 7.0)
box(4.1, 2.15, 4.15, 2.05,
    'Per-bank zscore + frozen v2 score\nz_c = population zscore over retained bank (ddof=0)\nS = 3*z_D5 + 4*z_normal_dot + 2*z_edge_cd\n    + 2*z_rot + 1*z_nn_abs\nargmax S; tie = candidate order (anchor first)\noutput selected ORIGINAL T_s2t unchanged; no refinement',
    '#fde68a', 7.1)

box(9.0, 5.0, 5.65, 2.4,
    'Default method outputs (input to comparison table)\n7Scenes full 2629: full_eval_d1d_7s.json (archived, unchanged)\nScanNet full 551: full_eval_d1d_scannet.json\n  wrapper registers approved scanNet hashes, calls frozen evaluator\nunified AGENTS v2: IR/FMR N/A (pose-only); RR, RRE, RTE,\nbad_pose_rate/bad_total; FPS selection-only with explicit workload/conditions',
    '#fce7f3', 7.3)
box(9.0, 2.2, 5.65, 2.45,
    'Comparison table vs baselines (both datasets)\nFreeReg raw: compare JSON summary.raw\nFreeReg DA3: compare JSON summary.da3_prune\nTF-Global V2 baseline + D1-A reference (context)\nD1-D default = new_bank_14 x d1d_multiev\nsame manifest/denominator/evaluator; no tuning on ScanNet;\nreport any ScanNet check failures honestly; no hidden pair removal',
    '#e2e8f0', 7.1)
box(0.25, 0.12, 14.4, 0.5,
    'Constraints: training-free; no GT/threshold classification in selection; no RoMa/FreeReg branch; output original T; 7S evaluator file untouched;'
    ' baseline protocol / historical parity / reference recompute / common-valid checks retained.',
    '#f8fafc', 7.3)

arr(1.87, 5.45, 1.87, 5.00, 'Ds,Q,K,caches')
arr(1.87, 3.15, 1.87, 2.64, 'anchor + D4/SP')
arr(3.50, 1.75, 4.10, 5.0, 'retained T (<=14)', rad=-0.18)
ax.plot([3.50, 4.10], [5.0, 5.0], color='#222', lw=1.2)
arr(3.50, 4.90, 4.10, 5.0)
arr(6.18, 4.85, 6.18, 4.20, '5 channels')
arr(6.18, 2.15, 6.18, 1.75, 'score + argmax')
arr(8.25, 3.1, 9.0, 5.7, '7S + ScanNet outputs', rad=-0.1)
arr(8.25, 2.5, 9.0, 3.2, 'same frozen config; compare', rad=-0.1)

plt.tight_layout()
plt.savefig('idea-stage/figures/d1d_default_scannet_flow.png', dpi=180,
            bbox_inches='tight')
print('saved idea-stage/figures/d1d_default_scannet_flow.png')
