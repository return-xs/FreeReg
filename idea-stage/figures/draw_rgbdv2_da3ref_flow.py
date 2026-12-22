import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

fig, ax = plt.subplots(figsize=(17.2, 9.8))
ax.set_xlim(0, 17.2); ax.set_ylim(0, 9.8); ax.axis('off')
def box(x,y,w,h,t,fc,fs=6.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=fc,ec='#333',lw=1.15))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,l=None):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.35,color='#222'))
    if l: ax.text((x1+x2)/2,(y1+y2)/2,l,fontsize=6.2,ha='center',va='center',bbox=dict(boxstyle='round,pad=.12',fc='white',ec='none',alpha=.9))
ax.text(0.2,9.48,'RGBDScenesV2 test FreeReg DA3+prune B reference (AGENTS v2, fixed 231 pairs): GT-free feature/match/prune -> GT-only eval',fontsize=11.2,weight='bold')
ax.text(0.2,9.08,'Training-free; no GT/sensor depth/overlap in Phase-1; no dataset-specific tuning of weights/thresholds; fixed 231 denominator; unified protocol; default unchanged',fontsize=7.4,color='#333')
# Inputs
box(0.2,4.8,3.3,3.8,'INPUTS (inference only)\nRGBD-v2 test curated matchable 231\n497 -> 468 curated -> 231 ov>=0.5\n82 unique RGB / 82 unique clouds\nscenes 11/12/13/14 = 20/41/73/97\nRGB 640x480 + per-scene K (540.021232)\ntarget cloud Q; inference whitelist manifest\nNO GT pose / sensor depth in Phase-1','#dbeafe',6.7)
box(0.2,0.75,3.3,3.6,'FROZEN GT-FREE SOURCE DEPTH\nDA3METRIC-LARGE source depth Ds\n(run_rgbdv2_da3.py; verified snapshot,\nweights/config SHA, 82 jobs, RGB/K/out SHA)\nDs in source camera frame, metres\nraw focal-on-grid / 300, resized 640x480\nverified meta (model weights/config, 82 jobs)\nfrozen R0 reference; timing cited not zero','#dcfce7',6.5)
# Phase 1
box(3.85,5.55,4.3,3.05,'PHASE 1a: FREEZE TARGET RENDER + FEATURES\nz-buffer radius2 + nearest fill from Q,K\n-> target_depth/ (480x640 npy/png + input SHA)\ncompare all 82 NPY/PNG exactly to R0 cache\nControlNet RGB diffusion + depth diffusion\nFCGF on source DA3 depth & target render\nsave_layers union [0,2,4,6] (single forward;\nmodel outputs all layers; matching uses exact\nofficial layer lists) ; seed/prompt/step as 7S\nNO GT read; NO feature selection by metrics','#e0e7ff',6.5)
box(3.85,2.55,4.3,2.75,'PHASE 1b: ORIGINAL FREEREG MATCHING\npipeline_match RGB=[rgb_df,rgb_gf],\nDPT=[dpt_df,dpt_gf], se3, weight=[1,1]\nper-pair PCA + fused mutual NN\nVariant A: official [2,4,6] layers (7S/3DMatch)\nVariant B: official [0,4,6] layers (ScanNet/KITTI)\nprune_edges tau=0.3 grid=9 min_edges=6 seed=2929\nexact FreeReg DA3+prune B; both full reported\nPCA key includes variant + config SHA; kept=N×2 idx','#e0e7ff',6.4)
box(3.85,0.75,4.3,1.55,'PHASE 1 SAVE (GT-free)\npps + kept indices per pair; prune stats;\nfull 231 complete flag; input/config hashes;\nno GT / no selection / no pair deletion','#e0e7ff',6.5)
# Barrier
ax.add_patch(Rectangle((8.55,0.55),3.55,8.15,fill=False,ls='--',lw=1.4,ec='#990000'))
ax.text(8.62,8.78,'GT boundary: offline Phase-2 ONLY',fontsize=7.8,color='#990000',weight='bold')
box(8.75,4.55,3.15,4.05,'PHASE 2a: EVALUATOR (GT read only here)\nload GT manifest after Phase-1 frozen\ncheck inference SHA / 231 IDs / input hashes\nfor each of two variants:\n kept -> image pixels uv + target 3D xyz\n PnP-RANSAC: solvePnPRansac P3P\n  iters=50000, reproj=8.0\n RR: RMSE(T_gt vs T_est) on target cloud <0.1m\n IR .05m / FMR .1 / depth<=6m\n RRE/RTE all pose-valid; bad_pose rules\nscene-macro (4 scenes) + per-scene; fixed 231','#fce7f3',6.4)
box(8.75,0.75,3.15,3.55,'PHASE 2b: REPORT + SCREEN\nreference: da3_prune_l246,\nda3_prune_l046 (both official, no picking)\ndeltas / paired vs R0 default\ncross-dataset screen table (read archived\nexisting RF/SN/RGBD methods; no new inference):\nRR > both DA3 refs AND RRE/RTE/bad/valid\nnonworse vs frozen default on all 3 datasets?\nif no method passes -> design a general architecture\n(nothing selected/tuned by this baseline)','#fce7f3',6.4)
# Outputs
box(12.55,4.7,4.4,3.9,'OUTPUTS / COMPLIANCE\nPhase-1: feature dicts, matches kept JSON,\nprune stats, render provenance, per-stage timing\nreport cached vs first-build amortized FPS\n(GT eval timed separately; dual-variant not 1-method FPS)\nPhase-2: output/freereg_rgbdv2_da3ref/\n  rgbdv2_da3ref_eval.json\nreport: idea-stage/RGBDV2_DA3REF_RESULTS_20261222.md\ncode: experiments/freereg_rgbdv2_da3ref/\n  + copied pipeline/ + configs/ + unit tests\nall under cwd; no /tmp; GPU per nvidia-smi before start\nno training; no default edit; no GT in Phase-1','#fee2e2',6.5)
box(12.55,0.75,4.4,3.6,'DESIGN / VALIDATION CONTRACT\npre-register both official layer variants,\nreport both; no cherry-picking / no dataset tuning\nfeature input provenance: inference manifest,\nDA3 meta+weights SHA, target cloud+K hash,\nrendered target depth hash, config hash\nmeaningful smoke: 2 pairs feature+match end-to-end\nfull: 82 source/82 target, 231 pairs, complete flag\nfail fast on malformed/missing; no pair deletion\nresearch motivation: D6 is RGBD-v2-specific;\nneed one architecture simultaneously RR>DA3\nand other metrics non-degraded on 7S/SN/RGBDv2','#f1f5f9',6.4)
# arrows
arr(1.85,4.8,1.85,4.4,'Ds (frozen)')
arr(3.5,6.6,3.85,6.9,'Q,K'); arr(3.5,5.9,3.85,5.9,'RGB'); arr(3.5,4.2,3.85,5.9,'Ds'); arr(3.5,3.0,3.85,3.3,'Ds+render')
arr(5.999,5.55,5.999,5.3,'features')
arr(5.999,2.55,5.999,2.3,'kept matches')
arr(8.15,3.8,8.75,6.2,'saved Phase-1 (GT-free)')
arr(8.15,1.5,8.75,1.8,'provenance')
arr(11.9,6.2,12.55,6.6,'reference metrics')
arr(11.9,1.8,12.55,1.8,'screen/report')
plt.tight_layout(); plt.savefig('idea-stage/figures/rgbdv2_da3ref_flow.png',dpi=180,bbox_inches='tight')
print('saved idea-stage/figures/rgbdv2_da3ref_flow.png')
