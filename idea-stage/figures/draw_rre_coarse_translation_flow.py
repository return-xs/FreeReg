import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(15.5, 8.8))
ax.set_xlim(0, 15.5); ax.set_ylim(0, 8.8); ax.axis('off')
def box(x, y, w, h, txt, fc, fs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='#333', lw=1.1))
    ax.text(x + w/2, y + h/2, txt, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.3, color='#333'))

ax.add_patch(Rectangle((0.1, 5.5), 15.3, 3.2, fill=False, ec='#555', ls='--', lw=1.2))
ax.text(0.25, 8.45, 'A. FROZEN CANDIDATE POOLS (no new proposal search; training-free / no GT in selection)', fontsize=10, weight='bold')
box(0.3, 6.95, 3.1, 1.2, 'dev56 fixed manifest\n56 pairs = 7 scenes x 8\nsame fixed denominator\nno pair dropped', '#f1f5f9', 8.0)
box(3.7, 6.95, 3.6, 1.2, 'D4 orig 13 slots\nstyle=T_s2t frozen JSON\nbaseline D5 / fixed-ref F1', '#e0e7ff', 7.8)
box(7.6, 6.95, 3.6, 1.2, 'Structural-prior v2 13 slots\nfrozen candidate JSON\ninit/refine/provenance', '#dcfce7', 7.8)
box(11.5, 6.95, 3.6, 1.2, 'Combined pool plus 26 slots\nD4 + Structural\nall candidates rescored', '#fef3c7', 7.8)
arr(3.4, 7.55, 3.7, 7.55); arr(7.3, 7.55, 7.6, 7.55); arr(11.2, 7.55, 11.5, 7.55)
box(0.3, 5.75, 14.8, 0.85, 'Fixed objective: build_fixed_source_data -> FixedSourceViewObjective components (edge_term + depth_term + normal_term); rotation-only J(R)=sum exp(kappa((R n_s . n_t)^2-1)), 200/side uniform seed0, kappa=10.  No GT pose/depth tokens read by selector/refiner.', '#f8fafc', 8.0)

ax.add_patch(Rectangle((0.1, 2.6), 15.3, 2.7, fill=False, ec='#222', lw=1.5))
ax.text(0.25, 5.1, 'B. RRE-FIRST COARSE SELECTOR (continuous scores only; no threshold classification) + TRANSLATION-ONLY FINE REFINE', fontsize=10, weight='bold')
box(0.3, 3.45, 3.2, 1.45, 'Pre-registered coarse selectors (continuous, no GT)\nrot_normal_term = max normal_term (proxy; t-dependent)\nrot_edge_normal = max edge+normal (proxy; t-dependent)\nrot_dist_J = max J(R) (pure rotation-only)\npaired vs same-pool D5 / fixed-ref F1 + plus', '#f3e8ff', 7.6)
box(3.9, 3.45, 3.2, 1.45, 'Coarse output = top-1 pose per pair\nprimary: RRE<5 / RRE<10 macro rate,\ncontinuous RRE mean & median\nRTE/RR/bad separate; fixed 56 denominator\ncontinuous errors on valid poses only', '#fde68a', 7.5)
box(7.5, 3.45, 3.2, 1.45, 'Fine stage: translation-only pattern\nrotation fixed; t steps\n[0.10, 0.05, 0.025, 0.0125] m\n<=2 moves/level; clip [-2,2]^3\nfixed-field proxy full; <=49 eval upper bound', '#dbeafe', 7.5)
box(11.1, 3.45, 4.0, 1.45, 'Fine evaluation (GT offline only)\nRR wins/losses vs coarse; RRE unchanged\nlow-RRE subsets (RRE<5; RRE<5&RR0):\nconversions + paired RTE/RMSE + failures\nfine vs plus baseline fine; no tuning', '#f1f5f9', 7.5)
arr(3.5, 4.15, 3.9, 4.15); arr(7.1, 4.15, 7.5, 4.15); arr(10.7, 4.15, 11.1, 4.15)

ax.add_patch(Rectangle((0.1, 0.2), 15.3, 2.1, fill=False, ec='#555', ls='--', lw=1.2))
ax.text(0.25, 1.95, 'C. OFFLINE v2 EVALUATION + DIAGNOSTICS (GT never in proposal / selection / refinement)', fontsize=10, weight='bold')
box(0.3, 0.65, 4.9, 1.05, 'Metrics per pair: RRE/RTE/RMSE/RR/bad_pose via eval_ours_pair;\nscene-macro RRE<5 / RRE<10 rate, mean/median RRE, RTE, RR;\nRR and bad not complementary; paired W/L; p exploratory unadjusted', '#fff7ed', 7.6)
box(5.5, 0.65, 4.9, 1.05, 'Coarse success requires: RRE<5 rate > same-pool F1 & D5;\nRRE<10 rate >= both; RRE mean AND median no worse than both;\nfull architecture also needs low-RRE subset conversions + full-56 RR/bad', '#fff7ed', 7.6)
box(10.7, 0.65, 4.4, 1.05, 'Honest limits: camera chain P0 open;\nproxy != D3(render(TQ)); no e2e FPS;\nfrozen data only, no confirm/test tuning', '#fff7ed', 7.6)
ax.text(7.75, 0.30, 'Research motivation: TF-Global is coarse stage: get rotation/structure aligned (low RRE), let fine pose optimization absorb translation bias; test both selector and translation-only refinement under fixed budget.', ha='center', fontsize=8.2, color='#333')
plt.tight_layout(); plt.savefig('idea-stage/figures/rre_coarse_translation_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/rre_coarse_translation_flow.png')
