import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(16,9)); ax.set_xlim(0,16); ax.set_ylim(0,9); ax.axis('off')
def box(x,y,w,h,t,fc='#e8f1fb',ec='#2b5d8a',fs=7.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.3))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,c='#333'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,lw=1.2,color=c))
ax.text(8,8.55,'MP-RoMa-Pose: Association-Distribution-Preserving Cross-Modal I2P (training-free, no thresholds)',ha='center',fontsize=11.5,fontweight='bold')
ax.text(8,8.15,'Research hypothesis: multi-modal RoMa association is compressed to main-peak+4 neighbors too early; defer correspondence decision to a joint SE(3) likelihood on the full native distribution',ha='center',fontsize=7.5,color='#333')
box(0.2,5.7,3.1,1.55,'Source RGB image\n(+ source intrinsics Ks)\nno GT / no annotation / no FreeReg branch',fc='#e8f7e8',ec='#2e7d32')
box(0.2,3.35,3.1,1.55,'Target single-frame cloud Q\n(target camera frame, Kt known)\nz-buffer render native depth\nmaintain pixel -> original 3D point index\nfixed continuous depth-conditioned image',fc='#e8f7e8',ec='#2e7d32',fs=7.0)
box(4.0,5.55,4.0,1.75,'Frozen MatchAnything-RoMa\nKeep uncompressed native gm_cls:\n64x64 target-anchor distribution per\nsource patch + continuous certainty\n(no argmax+4-neighbor compression,\nno confidence/MNN/ROI threshold)',fc='#dbeafe',ec='#1e40af',fs=7.0)
box(8.55,5.55,3.5,1.75,'Target depth-conditioned map\n& anchor lookup\n(depth render from Q under Kt;\nfixed normalization, holes explicit;\nraw query-target pixels->Q 3D indices)',fc='#dbeafe',ec='#1e40af',fs=7.0)
box(8.55,3.3,3.5,1.65,'Fixed-budget multi-peak sampling\n(not thresholding)\nweighted probability mass samples\nor top-M anchors per query;\ntarget anchor -> target 3D point Q_a',fc='#fff7d6',ec='#a16207',fs=7.0)
box(4.0,3.3,4.0,1.65,'Pose proposal bank\nP3P / weighted Kabsch on sampled\n2D-3D association peaks;\nfixed proposal budget;keep all hypotheses\n(parent candidates retained)',fc='#fff7d6',ec='#a16207',fs=7.0)
box(4.0,0.95,4.0,1.75,'Continuous distribution-to-pose solve\nEM / robust weighted PnP on full mixture\nq_ia = p_i(a) * K(pi(T Q_a)-u_i)\nno hard inlier threshold;\nrerun frozen fine refiner for each\npose-induced flow (no reuse of old residual)',fc='#ede9fe',ec='#5b21b6',fs=7.0)
box(8.55,0.95,3.5,1.75,'Output\nSE(3) T(cloud->image) single pose\n(+ continuous correspondence confidence,\npose posterior / top mode for later\nfine registration; N/A IR/FMR if pose-only)',fc='#fde8e8',ec='#9b1c1c',fs=7.0)
box(0.2,0.95,3.1,1.75,'Controls / ablations\nA main-peak cls_to_flow_refine baseline\nB mean-flow correspondence\nC full-distribution EM/SE(3) proposed\nD spatial-shuffled anchor control\n(same row probs/entropy, same budget);\nall same frontend + proposal + refine budget',fc='#f3f4f6',ec='#374151',fs=6.8)
arr(3.3,6.45,4.0,6.45)
arr(1.75,5.7,1.75,4.9)
arr(3.3,4.1,4.0,4.1)
arr(8.0,6.45,8.55,6.45)
arr(8.0,4.1,8.55,4.1)
arr(10.3,5.55,10.3,4.95)
arr(8.0,4.1,8.0,2.7)
arr(12.05,3.3,12.05,2.7)
arr(8.0,0.95,8.55,1.85)
ax.text(8,0.35,'Evaluation (offline only): AGENTS v2 protocol: T_gt=inv(image_pose)@cloud_pose; RR=RMSE<0.1m, RRE/RTE all pose-valid, bad_pose; 7Scenes2629 / ScanNet551; no tests on RGBDv2/TUM/12Scenes now',ha='center',fontsize=6.6,color='#444')
plt.tight_layout(); out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/mproma_flow.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
