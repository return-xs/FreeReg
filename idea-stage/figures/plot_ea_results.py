"""Plot E-A v3: four cells with same-pass visibility and paired R replay."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PAIRS = (5, 6, 0)
CELLS = (('render_gt', 'render, GT R', '#93c5fd'),
         ('render_est', 'render, est. R', '#2563eb'),
         ('da3_gt', 'DA3, GT R', '#fca5a5'),
         ('da3_est', 'DA3, est. R', '#dc2626'))

data = {pi: json.load(open(f'experiments/freereg_sparse_match/ea_v3_pair{pi}.json'))
        for pi in PAIRS}

fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.6))

ax = axs[0]
x = np.arange(len(PAIRS)); w = 0.2
for j, (key, lab, col) in enumerate(CELLS):
    v = [data[p]['cells'][key]['centre_err_norm'] for p in PAIRS]
    ax.bar(x + (j - 1.5) * w, v, w, color=col, label=lab)
    for i, val in enumerate(v):
        ax.text(i + (j - 1.5) * w, val * 1.12, f'{val:.3f}', ha='center', fontsize=6.5)
ax.set_yscale('log'); ax.set_ylim(1e-3, 2)
ax.set_xticks(x)
ax.set_xticklabels([f'p{p}\nR_est {data[p]["Rest_rre"]:.1f}°' for p in PAIRS])
ax.set_ylabel('camera-centre error (m, log)')
ax.set_title('same pixels, same association, locked intercept')
ax.axhline(0.1, color='#64748b', ls='--', lw=1)
ax.text(2.42, 0.107, '0.1 m', fontsize=7)
ax.legend(fontsize=7, ncol=2, loc='lower left')

ax = axs[1]
eff = ('depth_at_gt', 'depth_at_est', 'R_on_render', 'R_on_da3', 'interaction')
cols = ('#fca5a5', '#dc2626', '#93c5fd', '#7c3aed', '#0f766e')
lab = ('depth @GT R', 'depth @R_est', 'R on render', 'R on DA3', 'interaction')
w = 0.16
for j, (k, c, lb) in enumerate(zip(eff, cols, lab)):
    v = [data[p]['effects'][k]['norm'] for p in PAIRS]
    ax.bar(x + (j - 2) * w, v, w, color=c, label=lb)
    for i, val in enumerate(v):
        ax.text(i + (j - 2) * w, val + 0.008, f'{val:.2f}', ha='center', fontsize=6.0)
ax.set_xticks(x); ax.set_xticklabels([f'p{p}' for p in PAIRS])
ax.set_ylabel('effect on centre error (m)')
ax.set_title('paired effects (vectors differenced, not errors added)')
ax.legend(fontsize=7, ncol=2)

plt.tight_layout()
plt.savefig('idea-stage/figures/ea_results_20261210.png', dpi=200,
            bbox_inches='tight', facecolor='white')
print('saved')
