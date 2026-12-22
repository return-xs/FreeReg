import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(16.5, 9.2))
ax.set_xlim(0, 16.5); ax.set_ylim(0, 9.2); ax.axis('off')

def box(x, y, w, h, t, fc, fs=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06', fc=fc, ec='#333', lw=1.2))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs)

def arr(x1, y1, x2, y2, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.35, color='#222'))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2, label, fontsize=6.1, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.14', fc='white', ec='none', alpha=.9))

ax.text(0.2, 8.95, 'Instance-Area-Balanced Evidence Field (IABEF) — revised direction 2026-12-21 (proposed; not yet run)',
        fontsize=10.3, weight='bold')
ax.text(0.2, 8.62, 'Training-free; frozen SAM3/DA3 inference only; no GT/labels in scoring; no hard-threshold classification; default StructBank-MEV unchanged; GT only offline evaluator/controls',
        fontsize=7.0)

box(0.25, 6.75, 3.55, 1.55,
    'Source image (inference)\nRGB + DA3 predicted depth + fixed K\nfrozen SAM3 raw forward_grounding\n20 fixed indoor prompts × 200 raw queries\nno Sam3Processor score/0.5 filter; no NMS\nraw logits interpolate -> sigmoid; no threshold',
    '#dbeafe', 6.6)
box(0.25, 4.55, 3.55, 1.85,
    'Source instance field: area-balanced weights\nper query k: soft mask m_k(x), score c_k\nA_k=sum_x m_k(x) (fixed source area)\nr_k(x)=c_k*m_k(x)/(A_k+eps)\nb(x)=max_k r_k(x) (duplicate query idempotent)\nnormalize + fixed 0.5*uniform floor -> w_inst(x)',
    '#dcfce7', 6.5)
box(0.25, 2.45, 3.55, 1.75,
    'Source structural field (existing, frozen)\nDA3 depth/normals on same coarse grid\nN_s_unit(x), vc_s/den_n(x)\nw_s(x) source structural support/weight\nNO new geometry operator; no target labels',
    '#e0e7ff', 6.7)

box(4.35, 6.75, 4.1, 1.55,
    'Frozen candidate bank (14 slots / pair)\nreconstructed from anchor + D4 + SP files\ncandidate T_s2t; no default change\nGT only offline for metrics/controls,\nNEVER in weights or scoring',
    '#fef3c7', 6.7)
box(4.35, 4.45, 4.1, 1.95,
    'Existing normal_dot (reuse exact samples/kernel)\nTarget structural points t project with\nT_c2i=inv(T_s2t) to source coarse pixel x_t\nsample source normal -> dot_t\nexisting weight w_t=w_eff_norm(t)*den_n(x_t)\nnormal_dot=sum w_t dot_t / sum w_t',
    '#fce7f3', 6.5)
box(4.35, 2.45, 4.1, 1.7,
    'Target input (inference)\ncolorless point cloud (N,3) + structural\nnormals/edge weights; geometry only\nno target RGB, no target SAM3,\nno target instance identity/labels',
    '#e0e7ff', 6.7)

box(8.95, 6.75, 3.45, 1.55,
    'New core: area-balanced source weights\nB = frozen masked-bilinear operator; M=vn_s\nq_t=w_eff_norm(t); dot_t unchanged (original ns)\nw_t_new = q_t * B[M * w_inst](x_t)\nnormal_dot_area = sum w_new dot / sum w_new\nw_inst=1 must equal frozen normal_dot (+selection)',
    '#fde68a', 6.1)
box(8.95, 4.45, 3.45, 1.95,
    'Pre-registered primary evaluation\nreplace only normal_dot in frozen weighted combo\n(d5=3, normal_dot=4, edge_cd=2, rot=2, nn=1; same z)\nselected RR is primary; single-channel kept; scene-macro\nRRE/RTE/bad_pose on all pose-valid; AUC NA disclosed;\nGO if both datasets beat all controls with 95% CI lower>0;\nwide CI = INCONCLUSIVE; pre-register GO/INCONCLUSIVE/KILL',
    '#fbcfe8', 6.0)
box(8.95, 2.45, 3.45, 1.7,
    'Mandatory matched controls / lock\nFIRST: no-area objectness max c_k m_k vs uniform;\nw=1 exact baseline; fixed-source-denom control; spatial\nshift/permuted masks; matched geometric pseudo-regions;\npure-weight only sensitivity; query dup/perm, mask\nscale/shift/nest, empty/delete stress (same rule; no guarantee)',
    '#fde68a', 5.9)

box(12.85, 6.55, 3.35, 1.85,
    'Frozen-bank pilot (72 pairs)\n7S dev56 + ScanNet fixed16 (RULE PICF-P1)\nscene-macro RR/RRE/RTE/bad_pose; within-pair AUC\n(NA disclosed); paired bootstrap CI; top1 RR;\noffline conditional residual vs existing combined\n+ 5 channels/supports; GT only offline',
    '#d1fae5', 6.3)
box(12.85, 4.25, 3.35, 1.95,
    'Pre-registered kill criteria\nno consistent gain over uniform / no-area /\nspatial-shift / matched-region controls;\ngain only via support/denominator/one dataset;\nRRE/RTE/bad worse; duplicate prompt unstable;\nrequires tuning -> NO-GO, stop honestly',
    '#fee2e2', 6.3)
box(12.85, 2.45, 3.35, 1.55,
    'If pass (only then)\npre-register full 7S 2629 / SN 551 check +\nfixed fusion channel; default stays frozen\nuntil complete acceptance; no per-dataset\ntuning of weight/mix/prompts',
    '#ede9fe', 6.3)
box(0.25, 0.55, 15.95, 1.35,
    'Planned code location (not implemented yet): experiments/freereg_instancefield/ (SAM3 raw area-balanced weight cache + IABEF probe); outputs under output/freereg_instancefield/ (workspace disk);\n'
    'timing disclosure: SAM3 load/infer, weight-field build, target projection/evidence, controls separately; not claimed end-to-end FPS; frozen default config/d1d_default.yaml and selector/evaluator unchanged.',
    '#f1f5f9', 6.7)

arr(2.0, 6.75, 2.0, 6.42, 'raw masks')
arr(2.0, 4.55, 2.0, 4.22, 'weight field')
arr(3.8, 5.45, 4.35, 5.45, 'source normals')
arr(3.8, 3.3, 4.35, 3.25, 'target geom')
arr(6.4, 6.75, 6.4, 6.42, 'T bank')
arr(6.4, 4.45, 6.4, 4.22, 'project t -> x_t')
arr(8.45, 5.3, 8.95, 5.3, 'dot_t + w_t')
arr(8.45, 3.3, 8.95, 3.3, 'geometry')
arr(3.8, 3.3, 3.8, 4.55, 'same grid')
arr(3.8, 4.55, 8.95, 7.3, 'w_inst(x)')
arr(12.4, 7.5, 12.85, 7.5, 'scores')
arr(12.4, 5.4, 12.85, 5.3, 'controls')
arr(14.5, 6.55, 14.5, 6.2, 'decide')
arr(14.5, 4.25, 14.5, 4.0, 'if pass')

plt.tight_layout()
plt.savefig('idea-stage/figures/instance_measure_field_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/instance_measure_field_flow.png')
