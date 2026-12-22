import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(16.5, 9.4))
ax.set_xlim(0, 16.5); ax.set_ylim(0, 9.4); ax.axis('off')

def box(x, y, w, h, t, fc, fs=7.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06', fc=fc, ec='#333', lw=1.2))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs)

def arr(x1, y1, x2, y2, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.35, color='#222'))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2, label, fontsize=6.3, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.14', fc='white', ec='none', alpha=.9))

ax.text(0.2, 8.95, 'Instance Field Pilot 1 (protocol PICF-P1-20261220): Directed Occlusion Ownership Field vs colorless target geometry',
        fontsize=10.6, weight='bold')
ax.text(0.2, 8.62, 'training-free (frozen SAM3/DA3 inference only); no GT/labels in scoring; no threshold classification; frozen default StructBank-MEV unchanged; GT only offline evaluator/controls',
        fontsize=7.2)

box(0.25, 6.85, 3.55, 1.55,
    'Source inputs (inference)\nRGB + DA3 predicted depth; fixed K\nlocal frozen SAM3 -> raw model.forward_grounding\nall raw queries (no processor score/mask filter)\nM_s = max_j score_j * p_j\n(Gx_s,Gy_s) = same max-|grad| query score_j*grad p_j',
    '#dbeafe', 6.8)
box(0.25, 4.8, 3.55, 1.65,
    'Source instance field (signed)\nB_s = sqrt(Gx_s^2+Gy_s^2)\nn_s = unit(Gx_s,Gy_s) (same query)\nM_s soft objectness/membership\nDA3 depth D_s for side depth contrast\nzero grad/contrast -> zero evidence',
    '#dcfce7', 6.8)
box(0.25, 2.65, 3.55, 1.7,
    'Target input (inference)\ncolorless cloud / depth; fixed K\nraw z-buffer D_t, visible support\nno RGB, no semantic label,\nno target instance identity; no target SAM3\ngeometry only',
    '#e0e7ff', 6.8)

box(4.35, 6.85, 4.1, 1.55,
    'Candidate pose T: source -> target (s2t)\nFrozen 14-slot bank reconstructed from\nanchor + D4 + SP frozen files (no default change)\nGT metrics computed only offline using\nT_gt_c2i = inv(T_gt_s2t) (review fix)',
    '#fef3c7', 6.8)
box(4.35, 4.65, 4.1, 1.85,
    'Directed occlusion ownership (primary)\nrender full target cloud in SOURCE view under\nT_c2i = inv(T_s2t); sample sides ±2px along n_s\nsource side diff ds = log D_s(+) - log D_s(-)\ntarget side diff dt = log D_t_ts(+) - log D_t_ts(-)\nE_occ_dir = fixed-source-denom weighted agreement\nsupport rho_occ reported; no renormalization bias',
    '#fce7f3', 6.7)
box(4.35, 2.65, 4.1, 1.72,
    'Controls (same support/sampling unless intent)\nundirected |ds| vs |dt|; single-side sign flip ds vs -dt\ndirection-randomized n; spatial-shift mask field\nDA3-only directed geometric field (no SAM3)\ncross: mask normal+DA3 weights; DA3 normal+mask weights\nsurface + one-sided free_safe channels; supports reported',
    '#fde68a', 6.6)

box(8.85, 6.75, 3.55, 1.65,
    'Offline GT-only observability\n7S dev56 (56) + SN fixed16 distinct scenes (RULE PICF-P1)\nGT pose vs near controls (±3°,±0.05m) and far (±15°,±0.25m)\nshuffled/spatial controls; synthetic unit tests (pose dir,\nzero evidence, direction/sign/free cases)\noptional offline GT-depth intervention (no scoring use)',
    '#e2e8f0', 6.6)
box(8.85, 4.55, 3.55, 1.85,
    'Frozen-bank evaluation (per dataset separately)\n14 candidate T per pair; T_gt_c2i metrics offline\nwithin-pair AUC per scene (NA disclosed) + top1 RR\nselected RR/RRE/RTE/bad_pose scene-macro\npaired repairs/regressions vs combined + scene bootstrap CI\noffline residual controlling existing combined+5 channels+supports\nprimary fixed channel inst_occ_dir; one fixed fusion diag',
    '#d1fae5', 6.45)
box(8.85, 2.65, 3.55, 1.55,
    'Texture/protocol premise diagnostic\nfull 7S 2629 / SN 551 RGB gradient/entropy\nscene-internal associations + overlap partial correlation\nSAM3 raw query count proxy (NOT instance count)\nall fixed denominators; no outcome-selected samples',
    '#f1f5f9', 6.7)

box(12.9, 5.0, 3.3, 2.25,
    'Decision (research criteria; not method gate)\ncontinue only if:\ndirected > undirected/signflip/shuffled/DA3-only\n& real instance evidence survives controls and\nadds conditional info over existing structure;\nelse record mechanism NO-GO / insufficient evidence\n(no cherry-pick; no default change)',
    '#f1f5f9', 6.8)
box(12.9, 2.65, 3.3, 1.85,
    'Downstream (NOT run/changed by pilot)\nA) verification/selection: add E_inst channel\n(fixed weight, later full protocol)\nB) proposal: object layout composite potential\n(14-slot budget; equal search/time controls)\nall frozen defaults untouched',
    '#ede9fe', 6.8)
box(0.25, 0.55, 16.0, 1.3,
    'Repro/provenance: experiments/freereg_instancefield/{prepare_pilot_pairs,sam3_instance_field,instance_field_probe,texture_premise_diag,test_instance_field_units}.py; outputs output/freereg_instancefield/;\n'
    'raw SAM3 forward_grounding (model.eval + inference_mode; logits interpolated then sigmoid); no NMS/top-k/area thresholds; query permutation & duplicate tests; timing logs cold/warm/field/build/candidate/control separate; non-end-to-end FPS disclosed.',
    '#fee2e2', 6.8)

arr(2.0, 6.85, 2.0, 6.47, 'raw SAM3')
arr(2.7, 6.85, 2.7, 6.47, 'DA3 depth')
arr(2.0, 4.8, 2.0, 4.37, 'target geom')
arr(3.8, 5.6, 4.35, 5.0, 'source field')
arr(3.8, 3.5, 4.35, 4.8, 'target cloud')
arr(6.4, 6.85, 6.4, 6.52, 'T bank')
arr(8.45, 5.55, 8.85, 5.6, 'scores')
arr(8.45, 3.5, 8.85, 3.45, 'metrics')
arr(2.0, 2.65, 2.0, 2.45)
arr(5.5, 2.65, 2.0, 2.35)
arr(12.4, 6.3, 12.9, 6.4, 'if continue')
arr(12.4, 3.5, 12.9, 3.5, 'decide')

plt.tight_layout()
plt.savefig('idea-stage/figures/instance_field_pilot_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/instance_field_pilot_flow.png')
