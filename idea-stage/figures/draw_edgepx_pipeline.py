import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(15,9.5)); ax.set_xlim(0,15); ax.set_ylim(0,9.5); ax.axis('off')
def box(x,y,w,h,text,fc='#e8f1fb',ec='#2b5d8a',fs=10,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.5))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',wrap=True)
def arr(x1,y1,x2,y2,color='#333'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,lw=1.3,color=color,shrinkA=2,shrinkB=2))
ax.text(7.5,9.15,'Edge-Point Cross-Modal Correspondence Frontend (EdgePX, training-free, no GT)',ha='center',fontsize=15,fontweight='bold')
# inputs
box(0.2,7.3,2.5,1.2,'Source RGB + DA3 metric depth\n+ SAM3 masks\n(SAM3 instances: object/plane)',fc='#e8f7e8',ec='#2e7d32',fs=9)
box(0.2,5.4,2.5,1.2,'Target raw sparse depth\n(raw_recon 50% only for\nproposal) + Kt',fc='#e8f7e8',ec='#2e7d32',fs=9)
box(0.2,3.3,2.5,1.4,'Independent witness\n(raw_holdout 50%, fixed target\nskeleton, source mask boundary\n3D + DA3 depth)',fc='#fff4e0',ec='#b26a00',fs=8.5)
# Source frontend
box(3.4,6.9,3.2,1.7,'Source key-structure edge sampling\n1) SAM3 mask multi-instance contours\n2) DA3 depth structural edges (plane recon)\nattrs: type B/C/P, tangent, side plane normals,\ndihedral/jump, SAM3 instance/plane, neighborhood\n(corner / endpoint / T-junction)',fc='#dbeafe',ec='#1e40af',fs=8.5,bold=False)
# Target frontend
box(3.4,4.3,3.2,1.7,'Target C/P/plane edge sampling\nraw_recon depth-plane edges\nattrs: type B/C/P, tangent, side plane\nnormals, dihedral/jump, pixel, edge id,\nneighborhood (corner/endpoint/T-junction)',fc='#dbeafe',ec='#1e40af',fs=8.5)
# pair descriptor
box(7.3,5.3,3.3,2.3,'Pairwise geometric edge-point descriptor\n(rotation/scale invariant, ordered pair p,q)\nlog dist + |u_p·e|,|u_q·e|,|u_p·u_q|\n+ side-normal terms n_p·e, n_q·e, n_p·n_q\n+ normal-tangent terms\nKD-tree over target pair-side bank;\nquery top-K for sampled source pairs',fc='#ede9fe',ec='#5b21b6',fs=8.8)
# voting
box(11.2,7.0,3.5,1.4,'Correspondence voting\nweighted votes 1/(rank+1)\nfor matched ordered edge points\n(p→a, q→b)',fc='#fde8e8',ec='#9b1c1c',fs=9)
# 3point
box(11.2,4.9,3.5,1.5,'3-point similarity RANSAC\nvote-weighted triples -> batched\nUmeyama similarity (s in [0.8,1.25])\nquick score: dist + tangent + type compat',fc='#fde8e8',ec='#9b1c1c',fs=9)
# refine
box(7.3,2.2,3.3,1.7,'Iterative correspondence refinement\n1-to-1 greedy inliers (dist<=0.15m,\nundirected tangent<=25°, type compat)\nUmeyama on points + ±tangent dirs\nkeep top hypotheses, output frozen\ncorrespondence records',fc='#ecfdf5',ec='#047857',fs=8.8)
# gate
box(11.2,2.2,3.5,1.7,'Independent acceptance gate\nfrozen P0 raw/geom/nn/rev thresholds\n+ non-degrading commit\n(accept if pass; else abstain/keep state)\ntop-gate diagnostic reported separately',fc='#fff7d6',ec='#a16207',fs=8.5)
# output
box(3.4,0.5,15-3.4-0.2,1.2,'Outputs: accepted pose / hypothesis + edge-point correspondences (xs,xt,pix_s,pix_t,tangents,types) + IR/IN/FMR/RR/RRE/RTE/FPS + ipynb pair visualization',fc='#f3f4f6',ec='#374151',fs=9,bold=True)
# arrows
arr(2.7,7.9,3.4,7.7); arr(2.7,6.0,3.4,5.5)
arr(6.6,7.5,7.3,6.9); arr(6.6,5.0,7.3,5.6)
arr(10.6,6.8,11.2,7.6); arr(12.9,7.0,12.9,6.4)
arr(10.6,5.5,11.2,5.5)
arr(12.9,4.9,12.9,3.9)
arr(10.6,5.2,10.6,3.9)
arr(10.6,3.0,11.2,3.0)
arr(2.7,4.0,11.2,2.8,color='#b26a00')
arr(7.5,2.2,7.5,1.7); arr(12.9,2.2,12.9,1.7)
plt.tight_layout()
out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/edgepx_pipeline.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
