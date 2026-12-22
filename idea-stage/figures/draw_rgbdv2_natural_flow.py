import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(16.5, 9.6))
ax.set_xlim(0, 16.5); ax.set_ylim(0, 9.6); ax.axis('off')
def box(x,y,w,h,t,fc,fs=6.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=fc,ec='#333',lw=1.15))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,l=None):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.35,color='#222'))
    if l: ax.text((x1+x2)/2,(y1+y2)/2,l,fontsize=6.2,ha='center',va='center',bbox=dict(boxstyle='round,pad=.12',fc='white',ec='none',alpha=.9))
ax.text(0.2,9.3,'RGBDScenesV2 test 231 curated pairs (overlap>=0.5): frozen baseline R0 + natural RR evidence R1',fontsize=11.5,weight='bold')
ax.text(0.2,8.98,'Training-free; no GT/annotation/sensor depth in inference or selection; fixed 231 denominator; unified AGENTS v2 evaluator; no dataset tuning / no default change',fontsize=7.2,color='#333')
# Column 1: inputs + frozen fields
box(0.2,4.7,3.35,3.9,'INPUTS (inference-visible only)\nRGBD-v2 test curated matchable\n497 raw -> 468 curated -> 242 ov>=0.5\n-> 231 (11 excluded by curated rules)\nscenes 11/12/13/14 = 20/41/73/97\n82 unique source images, 82 clouds\nsource RGB + per-scene K; target cloud Q\nNO GT poses / sensor depth in inference','#dbeafe',6.7)
box(0.2,0.8,3.35,3.6,'FROZEN STRUCTURAL CACHES (GT-free)\n1) DA3METRIC-LARGE (RGB+K, raw*f/300)\n   -> 82 source depths Ds\n2) Ds -> structural_cache/src\n   build_structural_cloud(stride4,\n   maxpts2500, seed1)\n3) Q -> z-buffer render + fill -> target_depth\n   Q+render -> tgt_conf_adap_v2\n   build_rendered_target_field(conf3.5,\n   conf_floor0.5, stride4, maxpts2500, seed1)\n4) raw/filled target fields on the fly\n   via build_representation_inputs','#dcfce7',6.7)
# Column 2: proposals + inference-side scoring (R0 selector, R1 natural scoring)
box(3.85,5.55,3.35,3.05,'FROZEN PROPOSALS (R0, separate contracts)\nTF-Global V2 anchor:\n  npz raw dtype; solve_continuous(\n  seeds=(0,1), stage2_top=4) -> anchor JSON\nD4: npz float64; solve_continuous(\n  seeds=(0,1), stage2_top=4,\n  n_cand_top=20) -> candidates JSON\nSP 3 reps: dense_grid+raw /\n dense_grid+filled / point2500+raw\n proxy=representation, rng=independent,\n rotation_opt, translation_prior=corr','#e0e7ff',6.6)
box(3.85,2.65,3.35,2.65,'R0 GT-FREE SELECTION (saved first)\nFrozen bank B14: anchor + <=13\ninterleaved D4/SP slots (underfill,\nanchor-first tie; not always 14 distinct)\nDefault M_raw5: 5 channels zscore\n D5(3), raw.nd(4), raw.edge(2), rot(2), nn(1)\nD5-only same B14: S_sel+0.05*S_search\n(recomputed common D5, not SP proxy)\npool_unique / RR bank diagnostics\nSELECTIONS SAVED BEFORE GT LOAD','#e0e7ff',6.6)
box(3.85,0.8,3.35,1.6,'R1 NATURAL SCORING (inference side)\nH-NAT1 source-view render/visibility\nH-NAT2 mutual-support/coverage D5\nH-NAT3 joint edge-normal likelihood\nfrozen after R0 diagnosis; no GT in score','#fef3c7',6.5)
# Column 3: GT barrier + offline evaluator ONLY
ax.add_patch(Rectangle((7.55,0.55),3.55,8.15,fill=False,ls='--',lw=1.4,ec='#990000'))
ax.text(7.62,8.78,'GT boundary: offline Phase-2 ONLY',fontsize=7.8,color='#990000',weight='bold')
box(7.75,4.6,3.15,4.0,'OFFLINE PHASE-2 EVALUATOR\n(read GT only after selections frozen)\nmanifest 231 fixed denominator\nAGENTS v2:\n RR=1 iff RMSE on target cloud <0.1m\n RRE=angle(T_est,T_gt); RTE=||dt||\n bad: RRE>=5deg / RTE>=0.1m / invalid\n invalid: RR=0, bad=true, valid=false,\n RRE/RTE=null (pair stays in denominator)\n scene-macro RR/RRE/RTE; bad rate/total\n pose-only IR/FMR = null (N/A)\n paired repairs/regressions vs default\n oracle coverage; per-scene breakdown','#fce7f3',6.6)
box(7.75,0.8,3.15,3.55,'GT-ONLY DIAGNOSIS\nFailure attribution:\n generation gap: full raw pool no correct\n retention gap: raw/unique pool has correct\n   but frozen B14 bank has none\n selection gap: B14 has correct but\n   selector picked wrong candidate\nChannel ranking correlation (offline only)\nPer-source D4/SP attribution\nNo diagnosis output enters inference\nor selector decisions (read-only report)','#fce7f3',6.6)
# Column 4: outputs / provenance
box(11.45,4.8,4.75,3.8,'OUTPUTS / DECISIONS\nR0 RGBD-v2 tables: identity / anchor /\nD5-only / default StructBank-MEV /\nmulti-rep diagnostics + oracle coverage\nR1 candidate on same 231: RR/RRE/RTE/\nbad/valid, per-scene, paired repairs/regressions,\nmechanism ablation (old vs new vs remove added\ntearm), train-free cost/FPS disambiguation:\nselector-only | cache-amortized | end-to-end\nno dataset-specific tuning; no default edit','#fee2e2',6.7)
box(11.45,0.8,4.75,3.75,'PROVENANCE / HONESTY CONTRACT\nscripts in experiments/freereg_rgbdv2 (+pipeline/)\nartifacts: manifests/rgbdv2_*;\noutput/freereg_coarsepose/rgbdv2/;\noutput/freereg_rgbdv2/\nseparate anchor/D4 contracts documented;\nhistorical archive drift disclosed;\ncomplete=True only for full 231 pair set;\nR1 marked exploratory after R0 GT-informed\nchoice; 7S/SN backtests not blind confirmation;\nunified AGENTS v2 evaluator; GT never in inference','#f1f5f9',6.7)
# Audit / flow arrows (all columns left-to-right; barrier crosses only saved selections)
arr(1.875,4.7,1.875,4.4,'RGB+K'); arr(1.875,4.4,1.875,4.4)
arr(3.55,6.4,3.85,6.9,'Ds, Q caches'); arr(3.55,6.9,3.55,6.9)
arr(3.55,2.6,3.85,6.3,'structural caches')
arr(5.525,5.55,5.525,5.3,'candidate Ts')
arr(5.525,2.65,5.525,2.4,'candidate bank / scores')
arr(3.55,1.6,3.85,1.6,'R1 mechanisms')
arr(7.2,3.9,7.75,5.4,'saved selections')
arr(7.2,1.6,7.75,1.8,'frozen scores')
arr(7.2,3.3,7.75,1.8,'diagnostic map') if False else None
arr(10.9,6.6,11.45,6.6,'metrics')
arr(10.9,2.6,11.45,2.6,'report')
plt.tight_layout(); plt.savefig('idea-stage/figures/rgbdv2_natural_flow.png',dpi=180,bbox_inches='tight')
print('saved idea-stage/figures/rgbdv2_natural_flow.png')
