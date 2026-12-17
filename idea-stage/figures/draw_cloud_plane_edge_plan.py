import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(15.5,9.2)); ax.set_xlim(0,15.5); ax.set_ylim(0,9.2); ax.axis('off')
def box(x,y,w,h,t,fc='#e8f1fb',ec='#2b5d8a',fs=8.4):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.5))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2,c='#333'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,lw=1.2,color=c,shrinkA=2,shrinkB=2))
ax.text(7.75,8.9,'Proposed cloud-side extraction: seed normal diffusion + boundary containment suppression (region tree)',ha='center',fontsize=12,fontweight='bold')
box(0.25,6.7,3.1,1.5,'Cloud input\nTarget dense depth -> 3D points\n(holes=+inf ignored)\nvoxel downsample + kNN graph\nPCA normals / planarity / valid edges',fc='#f3e8ff',ec='#6d28d9',fs=8.1)
box(3.65,6.7,3.6,1.5,'Seed selection + normal diffusion\nseed: high local planarity / support\nBFS grow until normal/discontinuity boundary\nlocal normal continuity (not single global thresh)\nmerge fragments of same physical plane',fc='#ede9fe',ec='#5b21b6',fs=7.9)
box(7.6,6.7,3.6,1.5,'Candidate region boundaries\n3D boundary points + projected polygons /\nalpha shapes; region area, scale, normal,\nplanarity, 3D support, parent-child candidates',fc='#ede9fe',ec='#5b21b6',fs=8.0)
box(11.55,6.7,3.65,1.5,'Boundary containment test (region tree)\nA inside B? (polygon + scale ratio +\n3D support/plane relation, both-side check)\ninside small boundary -> suppress/absorb\n(no nested same-level boundary)',fc='#fde8e8',ec='#9b1c1c',fs=7.9)
box(3.65,4.15,4.0,1.65,'C edges: shared boundary of retained regions\nadjacent regions dihedral>=20-30deg\neach side supports boundary / fit 3D plane\nintersection line, trim continuous support',fc='#fde8e8',ec='#9b1c1c',fs=8.1)
box(8.1,4.15,3.3,1.65,'B edges: occlusion/contour\nboth sides valid (no hole border)\nadaptive depth jump + at least one region\nsupport; outer visible region boundary',fc='#fde8e8',ec='#9b1c1c',fs=8.1)
box(11.8,4.15,3.4,1.65,'P / weak boundary\nouter region boundary adjacent to\nno-support side; validation only\n(no internal noise edges)',fc='#fff7d6',ec='#a16207',fs=8.1)
box(3.65,1.9,4.3,1.55,'Line-segment graph\nmerge collinear short segments; min length/support\nsegment endpoints + intersections + triple-plane\ncorners auxiliary; 3D line attributes/region IDs',fc='#e8f7e8',ec='#2e7d32',fs=8.0)
box(8.4,1.9,6.8,1.55,'Sampling -> matching -> validation\nedge points sampled along retained 3D line segments\nimage side unchanged: GPT+SAM3+DA3 edges/corners\n3pt similarity RANSAC; edge alignment vs retained line map;\nforward/reverse depth consistency + coverage/abstain',fc='#dbeafe',ec='#1e40af',fs=7.8)
arr(3.35,7.45,3.65,7.45); arr(7.25,7.45,7.6,7.45); arr(11.2,7.45,11.55,7.45)
arr(5.6,6.7,5.6,5.8); arr(9.75,6.7,9.75,5.8); arr(13.3,6.7,13.3,5.8)
arr(7.65,4.15,7.65,3.45); arr(9.75,4.15,9.75,3.45); arr(13.3,4.15,12.0,3.45)
arr(7.95,2.65,8.4,2.65)
plt.tight_layout()
out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/cloud_plane_edge_plan.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
