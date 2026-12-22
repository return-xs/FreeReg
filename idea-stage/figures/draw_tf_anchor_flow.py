import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(15,8.5)); ax.set_xlim(0,15); ax.set_ylim(0,8.5); ax.axis('off')
def box(x,y,w,h,t,fc='#e8f1fb',ec='#2b5d8a',fs=7.4):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.3))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,lw=1.2,color='#333'))
ax.text(7.5,8.15,'TF_ANCHOR: direction-balanced structural kernel + local anchor relation consistency (D4/D5)',ha='center',fontsize=11.5,fontweight='bold')
box(0.15,6.1,2.5,1.35,'Frozen inputs\nsource P,NP,wP,trP\ntarget Q,NQ,wQ,trQ\n(TGT_CONF_ADAP_V2)',fc='#e8f7e8',ec='#2e7d32')
box(3.1,6.1,3.0,1.35,'Stage1: old robust DE proposals\nraw + old refined + identity\n(same seeds/iter/budget as base)',fc='#dbeafe',ec='#1e40af')
box(6.55,6.1,3.0,1.35,'Channel 1: direction-balanced kernel\nold sharp anisotropic kernel +\nIDW query normal direction weights\n1/d_i, d_i=1/3+tr(B_i M_X)\ncontinuous orientation al^2',fc='#dbeafe',ec='#1e40af')
box(10.0,6.1,4.8,1.35,'Channel 2: anchor relation consistency\nfixed kNN local descriptors (normalized\nneighbor distance + relative normal angle)\ncontinuous anchor specificity w*mean(1-|n.nk|)\nmatched source-target relation similarity',fc='#ede9fe',ec='#5b21b6',fs=7.0)
box(3.1,4.0,3.0,1.4,'Frozen score per candidate\nS = (1-w)*S_kernel + w*S_anchor\n(default w=0.5 equal; tested w=0.1)\ndual directions equally averaged\nno GT / no threshold / no training',fc='#fff7d6',ec='#a16207')
box(6.55,4.0,3.0,1.4,'Stage2: SE3 Umeyama backtracking\none-step proposal; chord alpha 1,.5,.25\nstrict score increase only; tie keep\nraw/refined/identity retained',fc='#fff7d6',ec='#a16207')
box(10.0,4.0,4.8,1.4,'D5 selection\nsingle normalized continuous score over all\nraw/refined/identity + backtracked candidates\n-> rigid T source->target\n(no log-mixture / no composite 0.05)',fc='#fde8e8',ec='#9b1c1c')
box(3.1,1.7,3.0,1.45,'Ablations / diagnostics\nfixed complete candidate pool rescoring\nold composite / old sharp / robust /\ndir-balanced kernel / anchor variants\npairwise RMSE ordering + top-1 metrics',fc='#ecfccb',ec='#4d7c0f')
box(6.55,1.7,3.0,1.45,'Validation sets\n7Scenes SUBSET140 + ScanNet93 screen\n7Scenes test2629 + ScanNet551 full v2\nGT offline eval only: RR/RRE/RTE/bad_pose\nno RGBDv2/TUM/12Scenes tests now',fc='#f3e4ff',ec='#6d28d9')
box(10.0,1.7,4.8,1.45,'Evaluation protocol\neval_agreement_v2: T_gt=inv(image_pose)@cloud_pose\nRR RMSE<0.1m; RRE/RTE all pose-valid; macro\nper scene; IR/FMR=N/A (pose-only)',fc='#f3f4f6',ec='#374151')
arr(2.65,6.75,3.1,6.75)
arr(4.6,6.1,4.6,5.4); arr(7.5,6.1,4.6,5.4); arr(8.05,6.1,8.05,5.4)
arr(4.6,4.0,3.1,3.2); arr(8.05,4.0,10.0,4.7)
arr(12.4,4.0,10.0,2.6); arr(4.6,1.7,6.55,2.2)
plt.tight_layout(); out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/tf_anchor_flow.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
