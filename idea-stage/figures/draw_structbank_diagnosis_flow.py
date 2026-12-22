import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(14.5, 7.6))
ax.set_xlim(-0.1, 14.5); ax.set_ylim(0, 7.6); ax.axis('off')

def box(x, y, w, h, t, fc, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05',
                                fc=fc, ec='#333', lw=1.1))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)

def arr(x1, y1, x2, y2, l=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=1.3, color='#222'))
    if l:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, l, fontsize=6.5, color='#333',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.14', fc='white', ec='none', alpha=.85))

ax.text(0.15, 7.35,
        'StructBank-MEV offline bottleneck diagnosis: proposal coverage vs verification/selection vs evidence channel / error axis',
        fontsize=10.5, weight='bold')

box(0.25, 5.3, 3.2, 1.75,
    'Frozen formal outputs (both datasets)\nfull_eval_d1d_7s.json (2629)\nfull_eval_d1d_scannet.json (551)\nper-pair selection: 27 channels_all,\nbank_pool_indices, selected T, branches,\nproposal_coverage old/new oracle',
    '#dbeafe', 7.2)
box(0.25, 3.15, 3.2, 1.75,
    'Frozen proposal files + manifests (GT offline)\ncandidate poses anchor + D4 + SP\ncandidate-level RR/RRE/RTE via\n_cand_metrics for ScanNet\n7S from d1d_features_27bank_7s.json',
    '#e0e7ff', 7.1)
box(0.25, 0.95, 3.2, 1.75,
    'Reference baselines (offline)\ncompare JSON summary/pairs:\nFreeReg raw and FreeReg DA3 (da3_prune)\nTF-Global V2 / D1-A archived\n(no inference/tuning in diagnosis)',
    '#e2e8f0', 7.2)

box(4.05, 5.35, 4.3, 1.7,
    'Decomposition A: disjoint failure partitions\nS selected success; B retained-bank RR1\nU full-pool RR1; S/B/U cross-tab + counts\noracle new/old/all27, selected, DA3, raw\nselection_gap = oracle_new - selected\n(all oracle gaps are attribution upper bounds)',
    '#dcfce7', 7.1)
box(4.05, 3.35, 4.3, 1.7,
    'Decomposition B: outcomes, DA3, error axis\nselection miss; retention miss; generation\ncoverage; outside-bank split by full pool\nDA3 deficit conditional identity\nRRE>=5 / RTE>=0.1 buckets (descriptive)\nRMSE^2 = rot + trans + cross; scene-macro',
    '#fef3c7', 7.0)
box(4.05, 1.35, 4.3, 1.7,
    'Decomposition C: evidence channels\nsingle-channel / LOO / uniform / combined\npaired LOO repair vs regression counts\nAUC(RR1), Spearman(-RRE,-RTE) pooled+macro\nshared-witness weighted contribution\n(weights * (Z_witness - Z_selected))',
    '#fde68a', 7.0)

box(9.0, 5.2, 5.35, 1.85,
    'Exploratory diagnostic mapping (not preregistered)\npartition: selection vs retention vs generation\nDA3 deficit conditional decomposition\nchannel: single/LOO + witness contributions\naxis: descriptive buckets + RMSE^2 terms\nfinal priority ordering written post-result',
    '#fce7f3', 7.1)
box(9.0, 2.9, 5.35, 1.95,
    'Output: diagnosis artifact\noutput/freereg_swapview/\n  structbank_bottleneck_diagnosis_20261220.json\n+ IDEA-stage results doc (post-result)\nidentify architecture part to study next\n(verification head; independent proposal\ngeneration) -- no method/config change',
    '#f1f5f9', 7.2)
box(9.0, 1.0, 5.35, 1.5,
    'Cost diagnostic (secondary)\nformal timing: full-pool mean vs retained\nreplay mean; channel split\nfixedfield build / rot / D5 / NN share\nnon-end-to-end FPS caveat retained',
    '#dcfce7', 7.1)

arr(1.85, 5.3, 1.85, 5.0, 'GT-free selection')
arr(1.85, 3.15, 1.85, 2.75, 'GT only offline')
arr(3.45, 5.4, 4.05, 5.9)
arr(3.45, 4.2, 4.05, 4.3)
arr(3.45, 4.0, 4.05, 2.2, 'reference RR')
arr(6.2, 5.35, 6.2, 5.1, 'selection gap')
arr(6.2, 3.35, 6.2, 3.1, 'outcomes')
arr(8.35, 4.9, 9.0, 6.0, 'partition')
arr(8.35, 2.5, 9.0, 3.7, 'channels/axis')
arr(11.65, 5.2, 11.65, 4.9, 'decide')

plt.tight_layout()
plt.savefig('idea-stage/figures/structbank_diagnosis_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/structbank_diagnosis_flow.png')
