import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(14,8)); ax.set_xlim(0,14); ax.set_ylim(0,8); ax.axis('off')
def box(x,y,w,h,t,fc='#e8f1fb',ec='#2b5d8a',fs=7.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.3))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,lw=1.2,color='#333'))
ax.text(7,7.65,'TF_MIX: frozen-template bidirectional mixture D4/D5 (screening + SE(3) backtracking)',ha='center',fontsize=11.5,fontweight='bold')
box(0.15,5.4,2.5,1.4,'Frozen inputs\nsource P,NP,wP,trP\ntarget Q,NQ,wQ,trQ\n(TGT_CONF_ADAP_V2)',fc='#e8f7e8',ec='#2e7d32')
box(3.0,5.4,2.9,1.4,'Stage 1: keep existing robust DE\nmulti-start proposals (unchanged)\n+ raw / refined / identity candidates\nsame budget as baseline',fc='#dbeafe',ec='#1e40af')
box(6.25,5.4,3.0,1.4,'Stage 1 candidates scored by\nfixed-template bidirectional mixture\nfixed query/template points; widths\nfrom local residual/spacing/resolution',fc='#dbeafe',ec='#1e40af')
box(9.6,5.4,2.3,1.4,'Allocate Stage-2 slots\nby mixture score\ntop stage2_top',fc='#fff7d6',ec='#a16207')
box(3.0,3.05,2.9,1.55,'Stage 2: SE(3) backtracking\nreplace translation DE:\nUmeyama one-step proposal + line search\nstrict mixture score increase only;\ntie keeps original pose',fc='#fff7d6',ec='#a16207')
box(6.4,3.05,3.0,1.55,'Frozen Gaussian mixture\ndensity g_d: target/source template\nmass m_j∝1+w_j; anisotropic\nsigma_n/sigma_t fixed pre-search;\nbackground u_d over fixed domain',fc='#e8f1fb',ec='#2b5d8a')
box(9.85,3.05,2.05,1.55,'D5 final decision\nsingle normalized bidirectional\nmixture score over all raw,\nrefined, identity, backtracked\n-> rigid T source->target',fc='#fde8e8',ec='#9b1c1c')
box(0.15,1.15,4.25,1.35,'Sanity / protocol\nfreeze TGT_CONF_ADAP_V2 + scalar immediate\nno GT in solver / no thresholds / no training\nsanity one pair before subset',fc='#ecfccb',ec='#4d7c0f')
box(4.85,1.15,4.2,1.35,'Validation order\n1) fixed candidate pool old vs mix scoring\n2) end-to-end baseline / only-accept / mix\n3) 7Scenes SUBSET140 + ScanNet93 then full',fc='#f3e4ff',ec='#6d28d9')
box(9.5,1.15,2.4,1.35,'Outputs\nJSON records + v2 eval\nRR/RRE/RTE/bad_pose\nold-new pairwise gains',fc='#f3f4f6',ec='#374151')
arr(2.65,6.1,3.0,6.1); arr(5.9,6.1,6.25,6.1); arr(9.25,6.1,9.6,6.1)
arr(7.75,5.4,4.45,4.6); arr(4.45,3.05,6.4,3.4); arr(9.4,3.8,9.85,3.8)
plt.tight_layout(); out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/tf_mix_flow.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
