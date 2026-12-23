import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(18.0, 10.6))
ax.set_xlim(0,18.0); ax.set_ylim(0,10.6); ax.axis('off')
def box(x,y,w,h,t,fc,fs=6.1):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06',fc=fc,ec='#333',lw=1.1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,l=None):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.4,color='#222'))
    if l:
        ax.text((x1+x2)/2,(y1+y2)/2,l,fontsize=5.7,ha='center',va='center',
                bbox=dict(boxstyle='round,pad=.12',fc='white',ec='none',alpha=.92))
ax.text(0.2,10.28,'E2E-DensePool-Mdual: end-to-end single-pose inference (no Phase-1/Phase-2 architecture split)',fontsize=10.6,weight='bold')
ax.text(0.2,9.93,'One inference worker: pair input -> candidates -> dedup -> 7 continuous evidence channels -> M_dual -> ONE original pose T_i2c.',fontsize=6.7,color='#333')
ax.text(0.2,9.68,'Separate offline evaluator consumes ONLY the pose file + GT. Frozen D1-D3 structural feature caches are preprocessing (TF-Global v2 contract), not proposal/evidence/selection caches.',fontsize=6.5,color='#333')
# architecture boundary
ax.add_patch(Rectangle((0.15,0.55),12.1,8.75,fill=False,lw=1.8,ec='#1d4ed8'))
ax.text(0.3,8.97,'ARCHITECTURE BOUNDARY (inference-only; GT never read)',fontsize=8.0,color='#1d4ed8',weight='bold')
# top row
box(0.35,5.15,2.35,3.35,'INPUT PAIR\ninference manifest schema:\n7S 5 fields; SN 6; RGBD 7\n(+source_rgb); row ->\npair_id, scene, Ds (DA3\ndepth), target Q, K\n(7S fixed K7; SN/RGBD\nloadtxt intrinsics), H,W=Ds.shape\n+ frozen D1-D3 structural\nfeature caches (src,\ntgt_conf_adap_v2)','#dbeafe',5.75)
box(2.95,5.15,4.15,3.35,'A) CANDIDATE GENERATION (in worker)\nanchor: solve_continuous(float32 cache,\n seeds=(0,1), stage2_top=4) -> top1\nD4: solve_continuous(float64 cache,\n seeds=(0,1), stage2_top=4, n_cand_top=20)\n -> (score,T) candidates in rank order\nSP_raw: build_representation_inputs(\n dense_source_grid, raw_target_field)\n + propose_structural_prior(...).candidates\nSP_filled: same target=filled_target_field\n(only original candidates; no refined appends;\n no sp_point; all 4 streams must exist nonempty)','#e0e7ff',5.35)
box(7.35,5.15,4.65,3.35,'B) POOL VALIDATION + NUMERIC DEDUP\nstream order: anchor -> d4 -> sp_raw -> sp_filled\nvalidate every T: finite rigid valid SE(3)\nkeep first occurrence if np.allclose(\n  rtol=0.0, atol=1e-9); duplicates dropped\ncandidate_id = pair|source|r<rank>\nunique pool Ts_unique (anchor index 0)\nhistorical observed sizes 7S 35-40,\nSN 37-40, RGBD 37-39 (not rejection threshold)\nempty/invalid/missing stream -> pair fail','#dcfce7',5.45)
# bottom row (right to left): channels <- pool; Mdual <- channels; output <- Mdual
box(7.35,0.85,4.65,3.6,'C) 7 CONTINUOUS EVIDENCE CHANNELS (same worker, Ts_unique)\nD5 = s_sel + 0.05*s_search; search (350,w_exp1,w_floor.3)\n selection (400,2.0,0.0); sg .15 st .40; seed 2\nraw.normal_dot/edge_cd = obj_raw.score_components\n (dense_source_grid x raw_target_field)\nfill.normal_dot/edge_cd = obj_fill.score_components\n (dense_source_grid x filled_target_field)\nrot = D1-A kappa (5,10,25,50), 300x300 normals,\n seed 0 signed-sum weights, multi-scale average\nnn = nn_abs: 400x400 seed 0; target 400-pt tree;\n sum(ws * abs(dot)) for transformed source samples\nall channels finite, length=|Ts_unique|','#fef3c7',5.25)
box(2.95,0.85,4.15,3.6,'D) M_DUAL SELECT -> SINGLE POSE\nper-channel population zscore on Ts_unique:\n mu=mean, sd=std(ddof=0); sd<=1e-12 -> zeros\nS = 3 z(D5) + 4 z(raw.normal_dot)\n + 4 z(fill.normal_dot) + 2 z(raw.edge_cd)\n + 2 z(fill.edge_cd) + 2 z(rot) + 1 z(nn)\nargmax first (anchor-first tie)\noutput ORIGINAL T_i2c unchanged (no post-select refine)\nselected id/source/rank/score + pool counts\nstatus ok/error/explicit fail; no silent fallback','#ede9fe',5.35)
box(0.35,0.85,2.35,3.6,'POSE OUTPUT (architecture result)\noutput/freereg_\ndensepool_e2e/\n  pair_results/{ds}/<id>.json\n  {7s,sn,rgbdv2}_poses.json\none T_i2c per pair (success row)\nmeta complete=true iff all pairs ok,\nsubset=false, n_errors=0, n_missing=0\nfailed row: T=null,status=error,\nerror_stage/error; input/code/\nconfig fingerprint for resume\nNO GT fields written','#fee2e2',5.55)
arr(2.7,6.82,2.95,6.82,'input')
arr(7.1,6.82,7.35,6.82,'T candidates')
arr(9.675,5.15,9.675,4.45,'Ts_unique')
arr(7.35,2.65,7.1,2.65,'7 channels')
arr(2.95,2.65,2.7,2.65,'selected pose')
# evaluator outside
ax.add_patch(Rectangle((12.75,0.55),5.05,8.75,fill=False,ls='--',lw=1.5,ec='#990000'))
ax.text(12.9,8.97,'SEPARATE OFFLINE EVALUATION (not architecture)',fontsize=7.8,color='#990000',weight='bold')
box(12.95,5.15,4.6,3.35,'E) evaluator eval_e2e.py\nreads ONLY {ds}_poses.json (complete=true) + GT\nverify pair IDs/count/order; T finite SE(3)\nT_gt = inv(source_pose) @ target_pose\neval_ours_pair(T_i2c, T_gt, target_cloud):\n T_est=inv(T_i2c); RMSE cloud <0.1m -> RR=1\n RRE/RTE all pose-valid; bad_pose flag;\nfixed denominator; pose-only IR/FMR=N/A\nper-scene mean/median -> equal-weight macro','#fce7f3',5.45)
box(12.95,0.85,4.6,3.6,'F) REPORT + STRICT GATE\nfrozen default pair poses (bound IDs/manifests) ->\n same evaluator; default reproduction <=1e-6\npaired repairs/regressions; identity\n Delta_RR = mean_scene((rep-s-reg-s)/N_s)\nDA3 refs: 7S .516594, SN .621788,\n RGBD both l246 .626161 & l046 .633046\nnonworse default: RRE/RTE mean+median,\n bad rate/total, valid; required defined;\n no zero-valid scene; complete=true\noutput: {7s,sn,rgbdv2}_eval.json +\ncross_dataset_summary.json (recomputed checks)','#fee2e2',5.35)
arr(15.25,5.15,15.25,4.45,'metrics')
# route pose output -> evaluator via bottom corridor below architecture/evaluator boxes
ax.plot([1.525,1.525],[0.85,0.38],color='#222',lw=1.4)
ax.plot([1.525,15.25],[0.38,0.38],color='#222',lw=1.4)
ax.annotate('',xy=(15.25,0.85),xytext=(15.25,0.38),arrowprops=dict(arrowstyle='->',lw=1.4,color='#222'))
ax.text(8.3,0.30,'pose file only (evaluation consumes T_i2c; no GT returns to inference)',fontsize=5.8,ha='center',va='top',bbox=dict(boxstyle='round,pad=.12',fc='white',ec='none',alpha=.95))
# footer
ax.text(0.35,0.10,'No training; no threshold-based classification/deletion; same weights/rules for all datasets (only input schema/K path adapter); default config unchanged; exploratory post-hoc (not blind confirmation).',fontsize=6.3,color='#333')
plt.tight_layout(); plt.savefig('idea-stage/figures/densepool_e2e_flow.png',dpi=180,bbox_inches='tight')
print('saved idea-stage/figures/densepool_e2e_flow.png')
