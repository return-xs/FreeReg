import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(14,6.8)); ax.set_xlim(0,14); ax.set_ylim(0,6.8); ax.axis('off')
def box(x,y,w,h,txt,fc):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',fc=fc,ec='#333',lw=1.2))
 ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=8.6,wrap=True)
def arr(x1,y1,x2,y2):
 ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.4,color='#333'))
box(0.2,4.3,2.3,1.5,'Inference inputs (no GT/anno)\nsource RGB + Ks + DA3 depth\n+ target cloud + Kt','#dbeafe')
box(0.2,1.2,2.3,1.5,'No FreeReg branch/\nfeatures/cache; frozen\nMatchAnything-RoMa allowed;\ntarget render from cloud','#fef3c7')
box(3.0,4.3,3.0,1.5,'Branch A: D1-D5 structure\nsource/target structural fields\ncontinuous SE3 global solver\ncandidates + best T_A (cloud2img)','#dcfce7')
box(3.0,1.2,3.0,1.5,'Branch B: frozen RoMa\nsource RGB vs target cloud render\nraw dense main-peak warp/cert\n-> fixed-budget sample\n-> original-point-ID anchors\n-> threshold-free robust SE3 (P3P props + continuous Cauchy)\n-> T_B candidates (cloud2img)','#fee2e2')
box(6.6,2.9,2.9,1.5,'Candidate pool (fixed budget)\ncommon fixed evidence only\nno per-candidate re-normalization\nS_struct(T), S_match(T) on common\nquery/anchor set; no thresholds\nto select/posterior over T','#e0e7ff')
box(10.1,4.4,3.4,1.5,'Stage 3 (OPTIONAL / NOT implemented)\nonly if pose-consistent anchors:\nheld-out anchor split; zero-cal baseline;\ncontinuous source-depth calibration\n(log-affine + smooth field) under\nbearing/reprojection constraints\n+ small SE3 offset','#f3e8ff')
box(10.1,1.2,3.4,1.5,'Output\nselected T / candidate weights\nreport RR/RRE/RTE/bad_pose,\nIR/FMR if correspondences,\nfull end-to-end FPS breakdown','#f1f5f9')
arr(2.5,5.05,3.0,5.05); arr(2.5,1.95,3.0,1.95); arr(1.35,4.3,1.35,2.7)
arr(6.0,5.05,6.6,4.1); arr(6.0,1.95,6.6,3.3)
arr(9.5,3.65,10.1,5.1); arr(9.5,3.65,10.1,1.95)
arr(11.8,4.4,11.8,2.7)
ax.text(7.0,0.35,'Progress: P1 offline structure metrics (no strong separation); P2 diagnostic PnP baseline (thresholded, not method); P2b threshold-free dense solver pilot; P2c common-score diagnostic',ha='center',fontsize=8,color='#444')
plt.tight_layout(); plt.savefig('idea-stage/figures/dualpose_pilot_flow.png',dpi=180,bbox_inches='tight')
print('saved')
