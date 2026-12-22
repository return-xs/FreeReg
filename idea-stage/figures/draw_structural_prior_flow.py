import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(15.5, 9.4))
ax.set_xlim(0, 15.5); ax.set_ylim(0, 9.4); ax.axis('off')
def box(x, y, w, h, txt, fc, fs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='#333', lw=1.1))
    ax.text(x + w/2, y + h/2, txt, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.3, color='#333'))

# A inputs
ax.add_patch(Rectangle((0.1, 6.5), 15.3, 2.7, fill=False, ec='#555', ls='--', lw=1.2))
ax.text(0.25, 8.9, 'A. INPUT STRUCTURAL FIELDS (same fixed fields & corrected proxy; no training / no GT in proposal)', fontsize=10, weight='bold')
box(0.3, 7.5, 3.3, 1.05, 'Source DA3 depth D_s + K_s\nnative D1-D3 fixed fields\nX_s, N_s, w_s (no fill)', '#dbeafe')
box(0.3, 6.65, 3.3, 0.75, 'Target cloud Q raw z-buffer\nD1-D3 -> X_t=Q[pid_t], N_t, w_t\noriginal target IDs kept', '#dbeafe')
box(4.0, 7.2, 3.7, 1.35, 'SOFT NORMAL DISTRIBUTION PRIOR\nuniform normal samples (200/side, seed 0; p=None)\nSO(3) gradient ascent on\nJ(R)=Σ exp(κ((R n_s·n_t)^2−1)), κ=10\n64 fixed uniform starts x ≤60 it\n→ retain all 64 rotations (no cutoff)', '#dcfce7', 7.5)
box(8.1, 7.2, 3.4, 1.35, 'TRANSLATION PRIOR (per rotation R)\nrotate X_s,N_s -> Y=R X_s\n3D splat h=0.10m, σ=0.8 vox, zero-pad≥3σ\nnormal-conditioned FFT cross-corr:\nρ_s*ρ_t + 2Σ ρ_s,k*ρ_t,k; lags t∈[-2,2]³\nsoft-diversity top-8 (σ_d=0.10m; no hard NMS)', '#fef3c7', 7.5)
box(11.9, 7.2, 3.25, 1.35, 'INITIAL HYPOTHESES\n64 rotations x 8 peaks\n= 512 poses (R,t) in [-2,2]³\nD4/D5-independent\nno threshold classification\nprovenance: rot seed / peak', '#e0e7ff', 7.6)
arr(3.6, 8.0, 4.0, 8.0); arr(3.6, 7.0, 4.0, 7.3); arr(7.7, 7.85, 8.1, 7.85); arr(11.5, 7.85, 11.9, 7.85)

# B proxy refine
ax.add_patch(Rectangle((0.1, 3.0), 15.3, 3.3, fill=False, ec='#222', lw=1.5))
ax.text(0.25, 6.1, 'B. CORRECTED FIXED SOURCE-VIEW PROXY + CONTINUOUS REFINE + FIXED-QUOTA CANDIDATE POOL', fontsize=10, weight='bold')
box(0.3, 4.55, 3.1, 1.2, 'Proxy score all 512 poses\nFixedSourceViewObjective full\n(edge centered Dice + masked\nrelative-depth Pearson + directed\nnormal mean dot; per-channel support;\nfront/facing; NO data threshold)', '#f3e8ff', 7.4)
box(3.75, 4.55, 2.6, 1.2, 'Select refine starts\nproxy top-16 ∪ corr top-8\ncanonical pose key unique (≤24)\n(quaternion+translation @1e-12)', '#ffe4e6', 7.7)
box(6.7, 4.25, 3.0, 1.5, 'Fixed pattern search schedule\nrot steps [.15,.075,.0375,\n .01875,.009] rad\nm steps [.20,.10,.05,.025,.0125]\n≤2 moves/level; t clipped [-2,2]³\nrecord every evaluated pose', '#fde68a', 7.5)
box(10.0, 4.55, 2.3, 1.2, 'Pool = 13 slots fixed quotas\n5 refined → 4 init proxy → 4 init corr\nscan full ranking until 5/4/4 unique added\ncanonical-pose dedup; record actual counts\n(no per-dataset tuning)', '#e0e7ff', 7.5)
box(12.65, 4.55, 2.55, 1.2, 'Downstream frozen selection\nD5 top1 / fixed-ref F1 / source / fixed\n(GT only offline eval; split tries)\npool_has_RR1 = diagnostic only\nunique attribution struct vs D4', '#f1f5f9', 7.3)
box(0.3, 3.2, 9.4, 0.85, 'Budget bookkeeping: 64 normal-prior starts (≤200×200 pairs) + 64 four-channel FFT correlations (4 fftconvolve each) + 512 initial proxy scores + ≤24 refinements (≤121 evals each); record stage wall + actual proxy eval + trajectory count==n_eval. '
    'No GT reads in proposal/selection.', '#f8fafc', 7.6)
arr(3.4, 5.15, 3.75, 5.15); arr(6.35, 5.15, 6.7, 5.0); arr(9.7, 5.0, 10.0, 5.15); arr(12.3, 5.15, 12.65, 5.15)

# C eval controls
ax.add_patch(Rectangle((0.1, 0.15), 15.3, 2.65, fill=False, ec='#555', ls='--', lw=1.2))
ax.text(0.25, 2.55, 'C. SANITY → FIXED DEV56 EVALUATION + CONTROLS / ABLATIONS (pre-registered, no per-pair GT tuning)', fontsize=10, weight='bold')
box(0.3, 1.4, 3.4, 0.95, 'named6 sanity (correctness only)\nstructural-only / D4+structural\nD5 / fixed-ref F1 / pool hit\nsame frozen code; then dev56', '#f1f5f9', 7.5)
box(3.95, 1.4, 3.55, 0.95, 'Fixed dev56 comparison\nD4 orig (13) / D4 blocks merged (26)\nStructural (13) / D4+Structural (26)\nsame selector, paired W/L, macro RR,\nbad, RRE/RTE, unique poses', '#f1f5f9', 7.5)
box(7.75, 1.4, 3.7, 0.95, 'dev56 fixed-slot recorded-cost controls/ablations\nD4 block2 (13) vs Structural (13) (not cost-matched)\nno-rotation-opt / no-trans-prior / no-refine\nweight_perm permutation intervention\nrecord wall + proxy evals + pool RR1', '#f1f5f9', 7.4)
box(11.7, 1.4, 3.4, 0.95, 'Audit / attribution\nsave init 512 + provenance + refine traj\nschema & count assertions; struct-only vs\ncombined selected struct/D4 separated\nproxy≠D3(render(TQ)), camera P0 open', '#f1f5f9', 7.4)
ax.text(7.75, 0.68, 'Research motivation: reduce the uninformative 6D blind search using input soft-normal modes + multiple translation peaks, keep multiple hypotheses, then refine only with the corrected continuous fixed-view proxy.', ha='center', fontsize=8.2, color='#333')
plt.tight_layout(); plt.savefig('idea-stage/figures/structural_prior_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/structural_prior_flow.png')
