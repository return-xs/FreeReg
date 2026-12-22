import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(14, 8.2)); ax.set_xlim(0, 14); ax.set_ylim(0, 8.2); ax.axis('off')
def box(x,y,w,h,t,fc,fs=8.2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=fc,ec='#333',lw=1.1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,label=None,lx=None,ly=None):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.4,color='#222'))
    if label:
        ax.text(lx if lx is not None else (x1+x2)/2, ly if ly is not None else (y1+y2)/2,
                label, fontsize=7.2, color='#444', ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
ax.text(0.25,7.95,'D1-A Rotation-Evidence Selector: frozen bank, no GT/training/threshold, original pose output',fontsize=11,weight='bold')
box(0.3,5.75,3.9,1.55,'Frozen input bank (Anchor-D5 dense_grid+raw)\nanchor T_A (frozen TF-Global V2 default top1, not GT)\n+ SP 13 slots (legal underfill, max 14)\nall valid SE(3), original T_s2t','#dbeafe',7.8)
box(0.3,3.25,3.9,1.65,'Source/target D1-D3 structural caches\nsource structural_cache/src: P,NP,wP\ntarget tgt_conf_adap_v2: P,NP,wP\n2 caches declared by D5; normals unitized','#dcfce7',7.8)
box(4.75,5.95,4.15,1.35,'Frozen D5 scoring channel\nfor every candidate T_i from bank:\nobj_sel(400,2,0)+0.05*obj_search(350,1,.3)\nS_D5(T_i); no GT','#e0e7ff',7.6)
box(4.75,3.65,4.15,1.65,'Rotation evidence channel (translation-free)\nsingle RNG(seed0): 300 source then 300 target normals\nweights wP normalized by signed sum (signed allowed)\nU=R_i n_s; dot=U.n_t; sign-invariant\nE_rot=mean_{k=5,10,25,50} sum w_s w_t exp(-k(1-dot^2))','#fef3c7',7.2)
box(9.5,4.55,4.2,1.95,'Frozen combination & selection\nz_D5=(D5-mean)/std; z_rot=(E_rot-mean)/std\n(std<=1e-12 -> 0 numeric guard)\nS_i = z_D5 + 0.1 * z_rot  (lambda=0.1 frozen)\nargmax_i S_i; tie order anchor first','#fde68a',7.7)
box(9.5,2.25,4.2,1.55,'Selected candidate\noutput ORIGINAL T_i unchanged\n(no refit / no new pose / no hard filter)\nrecord scores, z-values, role/index\nselection-only; no GT read','#f1f5f9',7.7)
box(0.3,0.45,13.4,1.35,'Offline isolated evaluation only: unified AGENTS v2 full 7S(2629)/SN(551), fixed manifest denominator; compare vs T0 Anchor-D5 and TF-Global V2 baseline;\nacceptance ΔRR>=0, ΔRRE_mean/median<0, ΔRTE_mean/median<=0 on both datasets; report RRE<5/<10, bad, per-scene risk, common-valid sensitivity, timing\n(not end-to-end FPS; dev56 is subset of full 7S, not independent confirmation; full 7S/SN were used in exploratory rule choice -> independent val split check required)','#f8fafc',7.8)
# dependency edges
arr(4.2,6.75,4.75,6.65,'bank T_i')
arr(4.2,4.55,4.75,6.25,'D5 caches')
arr(2.6,5.75,5.6,5.30,'candidate R_i')
arr(4.2,4.15,4.75,4.30,'normals+wP')
arr(8.9,6.62,9.5,6.12,'S_D5')
arr(8.9,4.45,9.5,4.95,'E_rot')
arr(11.6,4.55,11.6,3.80)
arr(11.6,2.25,11.6,1.80)
plt.tight_layout(); plt.savefig('idea-stage/figures/d1a_rotation_flow.png',dpi=180,bbox_inches='tight'); print('saved')
