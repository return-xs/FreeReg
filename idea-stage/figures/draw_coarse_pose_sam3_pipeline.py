import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(16,10)); ax.set_xlim(0,16); ax.set_ylim(0,10); ax.axis('off')
def box(x,y,w,h,t,fc='#e8f1fb',ec='#2b5d8a',fs=8.8,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.5))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal')
def arr(x1,y1,x2,y2,c='#333'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,lw=1.3,color=c,shrinkA=2,shrinkB=2))
ax.text(8,9.55,'Revised coarse-pose pipeline: SAM3 image side + DA3 depth; native point-cloud side (no GT / no manual annotations)',ha='center',fontsize=12.5,fontweight='bold')
# image side
box(0.2,6.9,3.0,1.5,'Image side input\nRGB 1296x968 + DA3 predicted depth\n(no dense.depth.png, no raw_recon)',fc='#e8f7e8',ec='#2e7d32',fs=8.5)
box(3.6,6.9,4.2,2.05,'GPT vision on current RGB (llm.py+openai.sh)\n-> open prompt list of key structural edges\n-> SAM3 masks + IoU/containment>0.6 dedup\nobject contour -> B candidates\nwall/floor boundary -> C candidates\napproxPolyDP major vertices -> corners J',fc='#dbeafe',ec='#1e40af',fs=8.0)
box(8.2,6.9,3.4,2.05,'Image side geometry (DA3 only)\n25px normals + depth jump + dihedral\nverify B/C/P; backproject valid DA3 depth\n3D points + tangent + side normals +\ntype + mask/region + neighborhood\ninvalid DA3 depth -> no 3D point',fc='#dbeafe',ec='#1e40af',fs=8.0)
# cloud side
box(0.2,4.3,3.0,1.5,'Point-cloud side input\nEITHER target dense depth (holes=+inf)\nOR native target cloud/sparse depth\nK_cloud; identity projection T=I (no GT)',fc='#f3e8ff',ec='#6d28d9',fs=8.5)
box(3.6,4.1,4.2,2.3,'pipeline_flow native cloud structure\npoint-normal discontinuity cldn\nPCA kNN k=14, max angle >40deg\nRANSAC planes -> 3D plane intersections\nboth-plane support + segment split\nlocal plane boundary/faces cld2\nautomatic box/rect corners (no manual ROI)',fc='#ede9fe',ec='#5b21b6',fs=8.0)
box(8.2,4.1,3.4,2.3,'Cloud side primitives\n3D edge points / line segments\n3D corners + face/plane labels\ntype B/C/P, normals, edge dirs,\nadjacent directions, support/visibility\nno annotations, no GT projection',fc='#ede9fe',ec='#5b21b6',fs=8.0)
# matching
box(11.8,4.1,4.0,4.85,'Cross-modal automatic matching (no identity labels)\n- type compatibility B/C/P\n- side-normal / dihedral / depth-jump relation\n- tangent / incident direction sets\n- corner angle, neighborhood topology\n- segment length ratio & pair distances\n- metric scale prior (~1)\n-> small high-confidence correspondence set\n(image-side points/corners <-> cloud points/lines/corners)',fc='#fff7d6',ec='#a16207',fs=8.0)
# pose solve
box(3.6,1.3,6.0,2.1,'Coarse pose solve (automatic correspondences)\nPath A: 3-point similarity/rigid RANSAC on 3D-3D\n        Umeyama(s,R,t), scale prior, triangle checks\nPath B: corner 2D-3D PnP RANSAC\n        automatic correspondences (corners auxiliary)\nNo GT pose; no oracle assignment',fc='#fde8e8',ec='#9b1c1c',fs=8.5)
box(10.0,1.3,5.8,2.1,'Geometric verification & abstain\n- reprojection / projection consistency\n- cloud structures vs SAM3 edges/corners\n- normal/direction consistency, inlier support\n- degeneracy / ambiguity check\nkeep best verified coarse pose; else abstain\nGT used only offline evaluation',fc='#fff4e0',ec='#b26a00',fs=8.3)
# arrows
arr(3.2,7.65,3.6,7.8); arr(7.8,7.8,8.2,7.9); arr(3.2,5.05,3.6,5.2)
arr(7.8,5.2,8.2,5.2)
arr(11.6,8.2,11.8,8.0); arr(11.6,5.2,11.8,5.8)
arr(13.8,4.1,11.0,3.4)
arr(9.6,2.35,10.0,2.35)
plt.tight_layout()
out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/coarse_pose_sam3_pipeline.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
