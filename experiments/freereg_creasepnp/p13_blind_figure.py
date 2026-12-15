"""Plot P13 blind results: arm success counts and D-vs-B paired transitions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
S = json.load(open(ROOT / 'output/freereg_creasepnp/p13_blind_summary.json'))
summ = S['summary']
arms = ['A', 'B', 'C', 'D', 'E', 'D_local']
labels = ['A', 'B', 'C', 'D', 'E', 'D-local']

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
succ = [summ[a]['succ'] for a in arms]
mean_rre = [summ[a]['mean_rre'] for a in arms]
colors = ['#888888', '#4c78a8', '#f58518', '#e45756', '#72b7b2', '#54a24b']
b = ax[0].bar(labels, succ, color=colors)
ax[0].bar_label(b, fontsize=9)
ax[0].set_ylim(0, 22)
ax[0].set_ylabel('successful pairs (RRE<5°, RTE<0.20 m)')
ax[0].set_title('P13 blind, 22 held-out ScanNet pairs')

for i, a in enumerate(arms):
    ax[1].bar(i - 0.2, mean_rre[i], width=0.4, color=colors[i])
    ax[1].bar(i + 0.2, summ[a]['mean_rte'], width=0.4, color=colors[i], alpha=0.45)
ax[1].set_xticks(range(len(arms)))
ax[1].set_xticklabels(labels)
ax[1].set_ylabel('mean RRE (solid, deg) / mean RTE (faded, m)')
ax[1].set_title('mean error of the frozen selection')
plt.tight_layout()
plt.savefig(ROOT / 'output/freereg_creasepnp/edgeviz/p13_blind.png',
            bbox_inches='tight', dpi=140)
print('saved p13_blind.png')
