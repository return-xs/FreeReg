import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(15.5, 8.2))
ax.set_xlim(0, 15.5); ax.set_ylim(0, 8.2); ax.axis('off')
def box(x, y, w, h, txt, fc, fs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='#333', lw=1.1))
    ax.text(x + w/2, y + h/2, txt, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.3, color='#333'))

ax.add_patch(Rectangle((0.1, 5.0), 15.3, 3.0, fill=False, ec='#555', ls='--', lw=1.2))
ax.text(0.25, 7.85, 'A. FROZEN dev56 CANDIDATE POOL (no new proposal; TF-Global coarse stage = RRE-only; no translation refinement)', fontsize=10, weight='bold')
box(0.3, 6.35, 3.4, 1.15, 'dev56 fixed manifest\n56 pairs = 7 scenes x 8\nfixed denominator; no drop', '#f1f5f9', 8.0)
box(4.0, 6.35, 5.4, 1.15, 'Frozen plus pool = D4 (13) + Structural v2 (13)\n26 candidates per pair; input assertions:\nunique IDs / 13 slots / valid index / group / src_rank / t in [-2,2]^3', '#e0e7ff', 7.8)
box(9.7, 6.35, 5.4, 1.15, 'Offline diagnostic headroom (GT RRE offline only):\npool oracle min RRE<5: 51/56, mean min 3.24 deg;\nplus_f1 selects RRE<5 only 29/56; 22/27 high-RRE pairs have pool RRE<5 candidate', '#fef3c7', 7.6)
arr(3.7, 6.92, 4.0, 6.92); arr(9.4, 6.92, 9.7, 6.92)
box(0.3, 5.25, 14.8, 0.85, 'Frozen structural fields: build_fixed_source_data -> X_s,N_s,E_s; X_t,N_t,w_t. Fixed h=.10m, sigma=.8 vox, zero-pad>=3sigma, lag box [-2,2]^3, normal_w=2; uniform normal samples 200/side seed0 kappa=10. No GT in selection.', '#f8fafc', 8.0)

ax.add_patch(Rectangle((0.1, 2.4), 15.3, 2.4, fill=False, ec='#222', lw=1.5))
ax.text(0.25, 4.55, 'B. TWO PRE-REGISTERED ROTATION-ONLY SELECTORS (continuous, no training / no GT / no threshold)', fontsize=10, weight='bold')
box(0.3, 3.2, 4.4, 1.15, 'rot_nn_normal (pure rotation, soft NN)\nK_ij = exp(kappa((R n_s,i . n_t,j)^2 - 1))\nS_nn(R)=0.5*(mean_i max_j K_ij + mean_j max_i K_ij)\nselect top-1 candidate by S_nn(R)', '#dcfce7', 7.7)
box(5.0, 3.2, 4.7, 1.15, 'rot_corr_max (pure rotation, best translation)\nC_R(t)=corr(rho_s,rho_t)+2 sum_k corr(rho_s n_s,k,rho_t n_t,k)\nS_corr(R)=max_{t in [-2,2]^3} C_R(t)\nreuse correlation_peaks(..., n_peaks=1) top-1 candidate', '#dbeafe', 7.5)
box(10.0, 3.2, 5.1, 1.15, 'Frozen baselines & references\nplus_d5 / plus_f1 reconstructed from eval JSON\nprevious plus:rot_edge_normal / d4:rot_dist_J\ncompared only, no retuning', '#f1f5f9', 7.7)
arr(4.7, 3.78, 5.0, 3.78); arr(9.7, 3.78, 10.0, 3.78)

ax.add_patch(Rectangle((0.1, 0.15), 15.3, 2.05, fill=False, ec='#555', ls='--', lw=1.2))
ax.text(0.25, 1.9, 'C. OFFLINE EVALUATION — RRE-FIRST ONLY (GT only in offline eval_ours_pair; paired p exploratory unadjusted)', fontsize=10, weight='bold')
box(0.3, 0.6, 4.9, 1.05, 'Primary metrics: scene-macro RRE<5 rate, RRE<10 rate,\ncontinuous RRE mean & median (valid poses only; fixed 56\ndenominator for hit rates); RTE/RR/bad reported secondary', '#fff7ed', 7.6)
box(5.5, 0.6, 4.9, 1.05, 'High-RRE target: fixed plus_f1 RRE>=5 set (27 pairs);\ncount rescues to RRE<5 / <10; overall RRE<5 macro\nincrease; paired W/L vs plus_d5/plus_f1', '#fff7ed', 7.6)
box(10.7, 0.6, 4.4, 1.05, 'Coarse success criteria: RRE<5 > both baselines;\nRRE<10 >= both; RRE mean & median no worse;\n>half of 27 high-RRE pairs rescued to RRE<5\nNo fine translation step in this experiment', '#fff7ed', 7.4)
plt.tight_layout(); plt.savefig('idea-stage/figures/rre_selection_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/rre_selection_flow.png')
