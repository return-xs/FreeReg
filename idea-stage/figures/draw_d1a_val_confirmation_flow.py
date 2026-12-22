import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(14, 7.4)); ax.set_xlim(-0.1, 14); ax.set_ylim(0, 7.4); ax.axis('off')
def box(x,y,w,h,t,fc,fs=7.9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=fc,ec='#333',lw=1.1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,l=None):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.35,color='#222'))
    if l:
        ax.text((x1+x2)/2,(y1+y2)/2,l,fontsize=6.8,color='#444',ha='center',va='center',
                bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.85))
ax.text(0.15,7.15,'D1-A independent confirmation on 7Scenes val 322 pairs (disjoint from rule-search/test splits; GT only offline eval)',fontsize=10.8,weight='bold')
box(0.25,5.25,3.85,1.35,'Val inputs (322 pairs, 7 scenes; zero overlap w/ test)\nsource DA3 244 .npy (tfopt_dev)\ntarget cloud 246 .npy; K=585 / 480x640','#dbeafe',7.5)
box(0.25,3.05,3.85,1.45,'GT-free canonical caches (independent base)\nsrc: build_structural_cloud(seed1,stride4)\ntgt: build_rendered_target_field(conf_ratio3.5,floor.5)\nP exact; archive-vs-builder wP delta disclosed\n490 file sha256 locked in cache_manifest','#dcfce7',7.0)
box(4.55,5.25,4.15,1.35,'Frozen TF-Global V2 anchor\nreads src+tgt caches; solve_continuous(seeds=(0,1),stage2_top=4)\ntarget_dir=tgt_conf_adap_v2; original anchor T; no GT','#e0e7ff',7.4)
box(4.55,3.05,4.15,1.45,'Frozen SP proposals\nreads source DA3 + target cloud directly\nrun_structural_prior.run_one\nrep dense_source_grid+raw_target_field\nproxy=representation, rng=independent','#fef3c7',7.2)
box(9.05,3.95,4.75,2.25,'Frozen D1-A selector (unchanged)\nbank = anchor + SP slots\nD5 channel reads src+tgt caches (P,NP,wP)\nrotation channel reads same caches normals\nkappas {5,10,25,50}; z_D5 + 0.1*z_rot\nargmax original T; no GT/training/threshold/refit','#fde68a',7.2)
box(9.05,1.80,4.75,1.55,'Output selected original T\nONLY ONE formal val evaluation\nno parameter change after seeing val','#f1f5f9',7.8)
box(0.25,0.28,13.55,1.08,'Offline isolated AGENTS v2 on fixed 322 denominator: vs T0 requires RR>=T0, RRE mean & median STRICTLY improved (<T0), RTE mean/median<=T0, valid nonreduced;\nvs new TF-Global V2 anchor requires RR/RRE mean+median/RTE mean+median non-degradation + valid protection; baseline protocol 322/322 checked;\nif pass: single predeclared val confirmation (only 7Scenes val; 7S/SN full remain exploratory); if fail: report no independent confirmation','#f8fafc',7.4)
# true edges
arr(2.15,5.25,2.15,4.50,'inputs -> caches')
arr(4.10,5.55,4.55,4.20,'DA3+cloud -> SP')
arr(4.10,3.95,4.55,5.45,'src+tgt caches -> anchor')
arr(8.70,5.85,9.05,5.65,'anchor T')
arr(8.70,3.75,9.05,4.45,'SP candidates')
# caches -> selector routed outside boxes along top/left
ax.plot([0.25,0.02,0.02,11.0,11.0], [3.85,3.85,6.75,6.75,6.20], color='#222', lw=1.35)
arr(11.0,6.35,11.0,6.20,'caches -> D5 + rotation normals')
arr(11.4,3.95,11.4,3.35)
arr(11.4,1.80,11.4,1.36)
plt.tight_layout(); plt.savefig('idea-stage/figures/d1a_val_confirmation_flow.png',dpi=180,bbox_inches='tight'); print('saved')
