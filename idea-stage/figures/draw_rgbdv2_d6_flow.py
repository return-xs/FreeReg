import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(16.5, 9.6))
ax.set_xlim(0, 16.5); ax.set_ylim(0, 9.6); ax.axis('off')
def box(x,y,w,h,t,fc,fs=6.7):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=fc,ec='#333',lw=1.15))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,l=None):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.35,color='#222'))
    if l: ax.text((x1+x2)/2,(y1+y2)/2,l,fontsize=6.1,ha='center',va='center',bbox=dict(boxstyle='round,pad=.12',fc='white',ec='none',alpha=.9))
ax.text(0.2,9.3,'RGBDScenesV2 R1: D6 Source-View Visibility-Consistent Structural Likelihood (H-NAT1)',fontsize=11.5,weight='bold')
ax.text(0.2,8.98,'Training-free; no GT/sensor depth; same frozen 231 pairs; same frozen B14 bank; no pool expansion; no zscore weights; contribution = depth-normal joint validation in existing source-view framework',fontsize=6.9,color='#333')
# Col1 inputs/caches
box(0.2,5.0,3.3,3.65,'INPUTS / FROZEN CACHES (GT-free)\nRGBD-v2 test 231 curated pairs\n82 unique source images + clouds\nsource DA3 depth Ds (DA3METRIC-LARGE)\ntarget cloud Q + camera K\nstructural_cache/src (frozen)\nfill/raw target fields via build_\nrepresentation_inputs (frozen builders)\nNo GT pose/sensor depth in Phase-1','#dbeafe',6.6)
box(0.2,0.75,3.3,3.85,'FROZEN PROPOSALS (R0)\nanchor: TF-Global V2 (float32,\n seeds=(0,1), stage2_top=4)\nD4: float64, seeds=(0,1), stage2_top=4,\n n_cand_top=20; SP_raw: dense_grid+raw\n(rotation_opt, translation_prior=corr,\n proxy=representation, rng=independent)\n-> frozen B14 bank:\nanchor + <=13 interleaved D4/SP_raw\nunique slots (underfill, anchor-first tie)\nSAME bank as R0 default; no new pool','#e0e7ff',6.6)
# Col2 D6 objective
box(3.85,4.95,4.1,3.7,'D6 SOURCE-VIEW OBJECTIVE (per candidate T_i2c; no thresholds)\nT_c2i=inv(T): filled target points X_t,N_t,w_t -> source\ncamera: z=third comp; front=.5*(1+tanh(z/.05)); facing; zsafe\nproject to source coarse grid (stride 4); sample source Dc_s,N_s\n support vc_s via masked bilinear normalization; s_i=den_d\n  Kz=exp(-.5*((z-d_s)/.15)^2) (D5 prior constant)\n  occ=exp(-.5*(max(z-d_s,0)/.40)^2): asymmetric downweight\n   of match contribution behind predicted source surface\n  ang=.2+.8*max(Nts_unit.ns_unit,0)^2\n  S_vis=sum(w_eff*s*occ*Kz*ang)/max(sum max(w_t,0),eps)\nS_edge: splat w_eff (no extra w_t) -> blur B vs blurred E_s;\n ce=<A0,B0>/sqrt((||A0||^2+eps)(||B0||^2+eps));\n S_edge=rho_e*max(ce,0) (zero support/constant edge -> 0)\nD6 = 0.5*(S_vis + S_edge) pre-registered equal weight;\nargmax over B14 (anchor-first tie; all-zero ties -> anchor)','#fef3c7',6.0)
box(3.85,2.15,4.1,2.65,'ABLATIONS (same frozen B14 bank)\nD6_primary filled; D6_raw (raw branch replace)\nD6_no_occ: occ=1; D6_no_normal: ang=1 (facing kept)\nD6_no_depth: Kz=occ=1 (tests absolute depth term)\nD6_point_only: S_vis; D6_edge_only: S_edge\nD6_fsv_full_fill_control: frozen FixedSourceViewObjective\n full score on same filled field/B14\nControls: R0 default full precision 0.6512031509949333,\n anchor, D5-only; existing fill_normal_dot ref\nNo tuning/GT/threshold; 231 fixed denominator','#fef3c7',6.1)
box(3.85,0.75,4.1,1.25,'PHASE-1 OUTPUT (saved before GT)\nper-pair B14 rebuild, D6 scores, argmax/ties,\nposes+pose hashes, constant version;\nbinding: manifest/proposal/DA3/base/target inputs\nGT never read in selection','#e0e7ff',6.0)
# Col3 GT barrier + Phase2
ax.add_patch(Rectangle((8.15,0.55),3.55,8.05,fill=False,ls='--',lw=1.4,ec='#990000'))
ax.text(8.22,8.72,'GT boundary: offline Phase-2 ONLY',fontsize=7.7,color='#990000',weight='bold')
box(8.35,4.45,3.15,4.05,'PHASE-2 EVALUATOR (GT only)\nrun eval_d6_rgbdv2.py after selection saved\nload GT manifest only after binding checks;\nverify target inputs SHA vs frozen selection\nAGENTS v2 fixed 231 denominator:\n RR=1 iff target cloud RMSE<0.1m\n RRE/RTE all pose-valid pairs; bad rules\n scene-macro means/medians; pose-only IR/FMR=N/A\npaired vs R0 default: repairs/regressions\nper-scene; oracle unchanged reference','#fce7f3',6.4)
box(8.35,0.8,3.15,3.45,'FAILURE / MECHANISM ANALYSIS\n(oracle/frozen R0 diag reused)\nD6 primary vs default changes\ncompare ablations to primary\nselection_gap/retention/generation\nunchanged reference; no GT feedback\ninto D6 formula or bank','#fce7f3',6.4)
# Col4 outputs
box(12.0,4.6,4.3,3.9,'OUTPUTS / DECISION\nR1 primary on 231: RR/RRE/RTE/bad/valid,\nper-scene, paired repairs/regressions vs\nR0 default (RR 0.6512031509949333)\nAblations table; mechanism evidence\nCost: D6 selection wall/jobs/FPS\n(given D6 runtime on same frozen caches)\nIf RR <= default or no_depth ablation equals primary:\nhonest no-gain / unsupported; no tuning\nNo default config change','#fee2e2',6.6)
box(12.0,0.8,4.3,3.6,'PROVENANCE / DISCLOSURE\nnew code experiments/freereg_d6 (+pipeline/)\nR0 proposals/caches reused via binding;\nR1 selection saved before GT; exploratory\nbecause R0 GT diagnosis chose direction;\n7S/SN backtest is not blind confirmation\nR1 does not modify R0 frozen artifacts\nor config/d1d_default.yaml','#f1f5f9',6.6)
# arrows
arr(3.5,6.8,3.85,6.9,'fields/bank')
arr(3.5,2.7,3.85,5.5,'B14 candidates')
arr(5.9,5.25,5.9,5.0,'D6 scores')
arr(5.9,2.4,5.9,2.2,'choice')
arr(7.95,1.5,8.35,5.5,'frozen selection')
arr(7.95,3.6,8.35,3.0,'components')
arr(11.5,6.4,12.0,6.4,'metrics')
arr(11.5,2.6,12.0,2.6,'report')
plt.tight_layout(); plt.savefig('idea-stage/figures/rgbdv2_d6_flow.png',dpi=180,bbox_inches='tight')
print('saved idea-stage/figures/rgbdv2_d6_flow.png')
