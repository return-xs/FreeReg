import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(17,10.5)); ax.set_xlim(0,17); ax.set_ylim(0,10.5); ax.axis('off')
def box(x,y,w,h,t,fc='#e8f1fb',ec='#2b5d8a',fs=8.2,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.5))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal')
def arr(x1,y1,x2,y2,c='#333'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,lw=1.3,color=c,shrinkA=2,shrinkB=2))
ax.text(8.5,10.15,'EdgePX-CoarsePose (new approved flow): GPT+SAM3 image side (DA3 only) + pipeline_flow native cloud side -> coarse pose',ha='center',fontsize=12.5,fontweight='bold')
# inputs
box(0.15,8.1,2.75,1.55,'IMAGE SIDE INPUT\nRGB 1296x968\n+ DA3 predicted depth\nNO dense depth, NO GT',fc='#e8f7e8',ec='#2e7d32',fs=8.2)
box(0.15,5.4,2.75,1.55,'CLOUD SIDE INPUT\nOption A: target dense depth\n(holes = +inf)\nOption B: raw sparse depth\nNO GT pose projection',fc='#f3e8ff',ec='#6d28d9',fs=8.2)
box(0.15,2.7,2.75,1.45,'Witness (diagnostic only)\nfrozen G0 raw_holdout +\nsource mask boundary + DA3\n(no GT; separate diagnostic)',fc='#fff4e0',ec='#b26a00',fs=7.8)
# image pipeline
box(3.3,7.95,4.3,1.75,'① GPT vision open prompt list\nllm.py + openai.sh, ask "which key\nstructural edges in this image"\nper-frame cache; not hardcoded\n(e.g. table/wall/whiteboard/chair/\ncomputer desk/monitor/floor/water bottle)',fc='#dbeafe',ec='#1e40af',fs=7.8)
box(3.3,5.95,4.3,1.75,'② SAM3 key-structure masks\nper-frame prompts -> masks\nIoU/containment >0.6 dedup, area filter\nobject contour -> B candidates\nwall/floor boundary -> C candidates\napproxPolyDP major vertices -> J',fc='#dbeafe',ec='#1e40af',fs=7.8)
box(3.3,3.95,4.3,1.75,'③ DA3 geometry validation + lifting\n25px DA3 normals + depth jump + dihedral\nassign B/C/P; strict valid DA3 depth -> 3D\ntangent / side normals / attrs\noutput source cloud (S#) + SAM3 edge mask',fc='#dbeafe',ec='#1e40af',fs=7.8)
# cloud pipeline
box(7.95,7.95,4.15,1.75,'④ Native point-cloud geometry\n25px moment normals;\ninverse-depth discontinuity (B)\nnormal discontinuity (C)\nskeleton endpoints/junctions/grid sampling\nRANSAC planes + supported 3D plane intersections\n(skeleton corners + plane line points) -> target cloud (T#)',fc='#ede9fe',ec='#5b21b6',fs=7.5)
# matching
box(7.95,5.55,4.15,2.0,'⑤ Automatic cross-modal matching\npair geometric descriptor (type/normals/tangent\n+ context) base/full KD-tree banks\nweighted votes -> 3-point similarity RANSAC\nproposal budget 12000, scale 0.82-1.18\nrefine 3D points + undirected dirs -> top 40 hypotheses',fc='#fff7d6',ec='#a16207',fs=7.8)
# validation
box(7.95,2.9,4.15,2.3,'⑥ Geometric validation (no GT)\nForward: DA3 dense sample -> target dense depth\nReverse: target dense cloud -> source DA3 depth\nEdge alignment: source cloud vs target skeleton;\ntarget cloud vs SAM3 boundaries\ncomposite score + fwd/rev/edge thresholds\nrank by score + 0.005*support; else abstain',fc='#fde8e8',ec='#9b1c1c',fs=7.7)
box(12.35,2.9,4.4,2.3,'⑦ Outputs & offline eval\naccepted coarse pose T (source->target)\ncorrespondences S#<->T# (xs,xt,pix,dirs,type)\nORS G0 diagnostic: top_gate/top_inl\nGT ONLY offline in eval_coarsepose.py\nIR/IN/FMR/IR_dir/IR_gtd/RR/RRE/RTE/FPS\nipynb pipeline_flow redraw',fc='#f3f4f6',ec='#374151',fs=7.7)
# arrows
arr(2.9,8.85,3.3,8.8, c='#2e7d32')
arr(2.9,6.2,7.95,8.25, c='#6d28d9')
arr(5.45,7.95,5.45,7.7)
arr(5.45,5.95,5.45,5.7)
arr(7.6,6.9,7.95,6.9)
arr(2.9,6.2,7.95,6.3, c='#6d28d9')
arr(10.0,7.95,10.0,7.55)
arr(10.0,5.55,10.0,5.2)
arr(12.1,4.05,12.35,4.05)
arr(2.9,3.4,7.95,3.4, c='#b26a00')
# fix duplicate weird arrows by hiding none; layout ok
plt.tight_layout()
out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/coarsepose_inference_flow.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
