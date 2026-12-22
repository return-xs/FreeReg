import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(15,8.5)); ax.set_xlim(0,15); ax.set_ylim(0,8.5); ax.axis('off')
def box(x,y,w,h,t,fc='#e8f1fb',ec='#2b5d8a',fs=7.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.3))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,c='#333'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,lw=1.2,color=c))
ax.text(7.5,8.15,'Target structural field redesign: cross-dataset (7Scenes + ScanNet) validation flow',ha='center',fontsize=12,fontweight='bold')
box(0.15,6.1,2.5,1.35,'TARGET POINT CLOUD\nnative 3D points\nfinite & z>0 only\n(no raster required)',fc='#f3e8ff',ec='#6d28d9')
box(0.15,3.95,2.5,1.35,'SOURCE IMAGE SIDE\nRGB + DA3 depth\nD1-D3\nP,NP,wP unchanged',fc='#e8f7e8',ec='#2e7d32')
box(3.1,6.1,3.1,1.35,'Option R: render depth\nz-buffer splat + fill\nD1 local + D2 BIC planes +\nD3 tie-aware edge field',fc='#dbeafe',ec='#1e40af')
box(3.1,4.15,3.1,1.45,'Option C: direct cloud multi-scale\nkNN PCA normals at k in\n{20,50,100,200} or fused\ntie-aware rank*amp features\n-> Q,NQ,wQ',fc='#dbeafe',ec='#1e40af')
box(3.1,2.2,3.1,1.35,'Option F: continuous feature design\nresid sqrt(l0), thickness,\nnormal diff, logz spread;\nplanarity-weighted normal\nfusion / robust local plane',fc='#dbeafe',ec='#1e40af')
box(6.7,5.4,2.8,1.5,'D4 search (fixed default)\nStage1 scalar immediate DE\nSO3 x R3 robust objective\n+ weighted ICP proposal',fc='#fff7d6',ec='#a16207')
box(6.7,3.35,2.8,1.5,'D4 Stage2 / D5\nsharp translation DE\nall raw/refined/identity +\nstage2 candidates composite\nargmax -> rigid T',fc='#fff7d6',ec='#a16207')
box(10.1,5.2,4.6,1.7,'Evaluation (training-free, no GT in solver)\n7Scenes SUBSET140 + ScanNet 31-pair isolation\n+ full ScanNet 551 when candidate passes\n(pairwise loss/gain, macro RR/RRE/RTE, bad_pose,\nlatency; same cache & protocol)',fc='#fde8e8',ec='#9b1c1c',fs=7.4)
box(10.1,2.7,4.6,1.8,'Acceptance / stop rule\ncandidate must not degrade either dataset:\n- no 7Scenes-only win\n- compare RR, RRE, RTE, bad_pose vs RENDER\n- report pairwise lost/gained on both\n- Codex review before adoption',fc='#ecfccb',ec='#4d7c0f',fs=7.4)
arr(2.65,6.8,3.1,6.8); arr(2.65,4.6,3.1,4.8); arr(2.65,6.2,3.1,4.9)
arr(4.65,6.1,6.7,6.2); arr(4.65,4.15,6.7,5.9)
arr(6.7,3.35,10.1,5.6)
arr(8.1,3.35,10.1,4.5)
plt.tight_layout()
out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/target_struct_v2_flow.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
