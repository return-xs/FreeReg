import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

fig, ax = plt.subplots(figsize=(17.0, 9.2))
ax.set_xlim(0, 17.0); ax.set_ylim(0, 9.8); ax.axis('off')

def box(x, y, w, h, t, fc, fs=6.7, ec='#333'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec=ec, lw=1.1))
    ax.text(x+w/2, y+h/2, t, ha='center', va='center', fontsize=fs)

def arr(x1, y1, x2, y2, l=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=1.4, color='#222'))
    if l:
        ax.text((x1+x2)/2, (y1+y2)/2, l, fontsize=6.2, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.12', fc='white', ec='none', alpha=.9))

ax.text(0.25, 9.32, 'MVF-D4D5: Multi-View Structural Field + Unified D4 candidate bank + Four-family D5 selector',
        fontsize=11.8, weight='bold')
ax.text(0.25, 8.92, 'Training-free / GT-free inference / no threshold classification / no dataset branch / extra views allowed; clean five-step D1-D5 pipeline',
        fontsize=7.7, color='#333')

box(0.25, 5.15, 2.9, 2.95,
    'INPUT (one pair)\nsource DA3 depth Ds\n+ target cloud Q\n+ K, H, W\ninference manifest\nGT NEVER read',
    '#dbeafe', 7.0)

box(3.45, 4.95, 3.35, 3.35,
    '1. MULTI-VIEW STRUCTURAL FIELD Φ\nV= {S_dense, S_cache} x {T_obs, T_fill}\nSource D1-D3:\n S_dense = dense source grid\n S_cache = 2500-pt structural cache\nTarget D1-D3:\n T_obs = z-buffer visible field (no fill)\n T_fill = density-completed 2500-pt field\nOne shared D1-D3 core; views are roles, not extra branches',
    '#dcfce7', 6.3)

# D4 block
ax.add_patch(Rectangle((7.15, 3.50), 5.45, 4.80, fill=False, ls='--', lw=1.45, ec='#1d4ed8'))
ax.text(7.27, 7.98, '2-4. UNIFIED D4 CANDIDATE BANK  C(D4)', fontsize=8.4, weight='bold', color='#1d4ed8')
box(7.32, 6.20, 5.1, 1.50,
    '4a. Canonical continuous initial solution + D4 search\n  anchor path (cached float32) + D4 continuous path (float64)\n  solve_continuous on (S_cache, T_fill), stage2_top=4\n  anchor is a separate initial-solution path; NOT claimed\n  to be the top1 of the same D4 cache',
    '#e0e7ff', 6.35)
box(7.32, 4.55, 5.1, 1.45,
    '4b. Structural-prior multi-view proposals\n  one SP proposer over declared views:\n  (S_dense,T_obs) + (S_dense,T_fill) + (S_cache,T_obs)\n  fixed quotas, no thresholds; each view is just Φ metadata',
    '#ede9fe', 6.35)
box(7.32, 3.65, 5.1, 0.75,
    '4c. Deterministic merge: canonical -> prior views; numeric dedup\n  (rtol=0, atol=1e-9 first occurrence) -> C(D4) ~53 candidates',
    '#dbeafe', 6.35)

# D5 block right
ax.add_patch(Rectangle((12.95, 3.50), 3.75, 4.80, fill=False, ls='--', lw=1.45, ec='#b45309'))
ax.text(13.07, 7.98, '5. D5: ONE FINAL SCORE', fontsize=8.4, weight='bold', color='#b45309')
box(13.08, 6.35, 3.48, 1.28,
    'Four evidence families (pool z_C, ddof=0)\nE_D5: canonical composite likelihood\nE_geo: dual-target geometric consistency\nE_rot: multi-scale normal rotation kernel\nE_nn: local nearest-neighbor normal alignment',
    '#fef3c7', 6.1)
box(13.08, 4.78, 3.48, 1.42,
    'D5_MVF(T) = 3 z(E_D5)\n  + 4 G(T) + 2 z(E_rot) + 1 z(E_nn)\nG = 2*zbar_ND + zbar_EC\nzbar = 0.5*(z_obs + z_fill) AFTER per-channel z; no re-z\n= old 7-channel score (max diff ~1e-14)\n4 semantic families; 7 underlying standardized stats',
    '#fde68a', 5.85)
box(13.08, 3.65, 3.48, 0.85,
    'argmax first -> original selected T_i2c unchanged\nno post-selection refinement',
    '#fee2e2', 6.4)

box(0.25, 0.55, 6.55, 2.45,
    'D4 view/evidence role table (clean separation)\n'
    '• D4 continuous search uses canonical (S_cache,T_fill)\n'
    '• D4 prior proposals use three declared view combos of Φ\n'
    '• D5 E_D5 uses canonical (S_cache,T_fill)\n'
    '• D5 E_geo uses S_dense with T_obs and T_fill (dual-target average)\n'
    '• D5 E_rot / E_nn use S_cache and T_fill normals/local points\n'
    'Anchor is a separate canonical continuous initial-solution path, unified\nonly at candidate-bank contract; D4 search algorithm unchanged; no per-source voting.',
    '#f1f5f9', 6.35)

box(7.15, 0.55, 5.45, 2.45,
    'WHAT CHANGED vs messy 7-channel M_dual\n'
    '• Candidate set is exposed as one D4 bank C(D4), not five separately exposed streams.\n'
    '• Raw/fill normal_dot and edge_cd collapse into one dual-target geometric family G(T) (2:1 internal ratio).\n'
    '• D5 has only four named families and one final argmax.\n'
    '• All views belong to one multi-view structural field Φ with declared D4/D5 roles.\n'
    '• Exact numerical equivalence preserved: verified on 2629+551 pairs.',
    '#ecfeff', 6.25)

box(12.95, 0.55, 3.75, 2.45,
    'CONTRACT / EVALUATION\n'
    'GT-free candidate/evidence selection;\nexact equivalence check D5_MVF vs old M_dual\n(0 mismatch required on all 2629+551);\nGT-only independent AGENTS v2 evaluator;\nfixed denominator 2629/551;\nRR targets: 7S>=.5424, SN>=.7324;\nRRE/RTE mean/median, bad, valid nonworse;\nno training / no threshold / no dataset branch.',
    '#f0fdf4', 6.15)

arr(3.15, 6.6, 3.45, 6.6, 'Ds,Q,K')
arr(6.80, 6.75, 7.15, 7.2, 'Φ views')
arr(9.87, 6.20, 9.87, 6.0, 'canonical -> C')
arr(9.87, 4.55, 9.87, 4.4, 'prior -> C')
arr(12.47, 4.05, 13.08, 7.0, 'C(D4) all candidates')
arr(14.82, 6.35, 14.82, 6.20, 'z-score/scores')
arr(14.82, 4.78, 14.82, 4.50, 'D5_MVF')
arr(14.82, 3.65, 14.82, 3.35, 'selected T')
# note arrow down to output not drawn box; add small OUTPUT label
ax.text(14.82, 2.95, 'OUTPUT: one T_i2c -> offline GT evaluator', ha='center', fontsize=6.6, weight='bold', color='#7f1d1d')

plt.tight_layout()
out = 'idea-stage/figures/mvf_d4d5_flow.png'
plt.savefig(out, dpi=180, bbox_inches='tight')
print('saved', out)
