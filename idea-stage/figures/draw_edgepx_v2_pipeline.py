import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(17,10.5)); ax.set_xlim(0,17); ax.set_ylim(0,10.5); ax.axis('off')
def box(x,y,w,h,text,fc='#e8f1fb',ec='#2b5d8a',fs=9,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.5))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal')
def arr(x1,y1,x2,y2,color='#333',ls='-'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,lw=1.3,color=color,ls=ls,shrinkA=2,shrinkB=2))
ax.text(8.5,10.15,'EdgePX v2: Dense-Depth Structural-Change Keypoints + Dual-Branch Mutual Adjustment (training-free, no GT)',ha='center',fontsize=14,fontweight='bold')
# inputs
box(0.15,8.15,2.6,1.25,'Source RGB 1296x968\n+ source SAM3 masks\n+ provided source dense depth 640x480\n(Kd grid; holes -> +inf)',fc='#e8f7e8',ec='#2e7d32',fs=8.5)
box(0.15,5.9,2.6,1.35,'Provided target dense depth 640x480\n(query/<frame>.dense.depth.png; Kd grid)\nholes -> +inf; NOT v1 raw_recon\n(dataset file is a completed dense map)',fc='#e8f7e8',ec='#2e7d32',fs=8.5)
box(0.15,3.55,2.6,1.35,'Frozen G0 acceptance gate\n(50% raw holdout, fixed target\nbase skeleton, source mask boundary\n+ DA3 depth; no GT; caveat: dense\nmap completion overlaps holdout)',fc='#fff4e0',ec='#b26a00',fs=8.2)
# dense maps
box(3.2,8.05,3.0,1.45,'Dense normal maps\nGaussian-smoothed valid dense depth\n-> moment normals (win25, sigma1.5)\n-> oriented to camera + smoothed\nused for crease/type/tangent/normals',fc='#dbeafe',ec='#1e40af',fs=8.2)
box(3.2,6.0,3.0,1.45,'Dense structure edge maps\nB: inverse-depth Canny (.05/.10)\nC: cleaned normal-crease skeleton\n(ang>=35deg, planarity/max_dz, pruning)\nno holes filled -> inf ignored',fc='#dbeafe',ec='#1e40af',fs=8.2)
# structural change sampling
box(6.7,7.55,4.1,1.95,'Structural-change keypoint sampling (NOT uniform along edges)\nSkeleton chains -> RDP corners (eps6, turn>=35deg)\n+ endpoints + junctions/T (crossing number)\n+ B/C type-change points\nSource additionally: SAM3 contour approxPolyDP (eps10)\n+ only vertices with turn>=45deg (smooth monitor lower\nedge has no midpoint samples) + dense keys, dedup 6px\nOutputs: uv, 3D x, tangent u, type B/C/P, normals, KIND',fc='#dbeafe',ec='#1e40af',fs=7.8)
box(6.7,5.1,4.1,1.95,'Target structural-change keypoints\nsame dense maps + same change rule\n(label T0..T_{n-1}; attrs type/tangent/\nside normals/dihedral/kind/edge)\nSource cloud labels S0..S_{m-1}\n(source dense depth same Kd, 640x480)\nCounts: ~147 source / ~91 target',fc='#dbeafe',ec='#1e40af',fs=8.0)
# matching
box(11.15,7.6,5.65,1.9,'Pairwise cross-modal edge-point descriptor + 3-pt similarity RANSAC\nrotation/scale-invariant ordered pair descriptor (abs normals) +\nbase (missing-normal) / full normal KD-tree banks -> weighted dedup votes\n-> batched 3-point Umeyama (s in [0.8,1.25]) + triangle shape/scale check\n-> quick-score unified proposal budget 12000 -> 1-1 refinement on true points\n+ undirected directions -> top 25 hypotheses evaluated by frozen G0 gate',fc='#ede9fe',ec='#5b21b6',fs=8.0)
# mutual branch
box(11.15,4.55,5.65,2.65,'Dual-branch mutual adjustment of key-structure sampling (rounds=2)\nGiven seed T (accepted if exists, else top_gate):\n  R->T: project source S keypoints to target dense plane;\n        snap to nearest compatible TARGET structural-event pixel\n        (endpoints/junctions/RDP corners/type changes) within 9px\n        -> new/induced target keypoints re-lifted on dense depth\n  T->R: project target T keypoints (original + induced) back to source;\n        snap to nearest compatible SOURCE structural-event pixel\n        (dense events + SAM3 contour corners) within 9px\n  keep mutual pairs (type compat, tangent residual<=30deg)\n  refit similarity (points + dirs) -> candidate T_new\n  commit only if frozen G0 gate passes and score non-degrading;\n  rejected candidate falls back to seed pose/correspondences\n  merge non-superseded initial correspondences for eval',fc='#fde8e8',ec='#9b1c1c',fs=7.6)
# gate output
box(11.15,2.05,5.65,1.85,'Frozen independent G0 acceptance gate + outputs\naccepted = best gate-passing hypothesis (including committed mutual)\nif none pass -> abstain (full-manifest denominator)\ntop_gate / top_inl diagnostics reported separately\nOutputs: pose T, correspondences with S#<->T# labels,\nS+/T+ induced structural events, mesh/dist/dir residuals,\nIR/IN/FMR/RR/RRE/RTE/FPS; ipynb shows sampled keypoints\nand image-side<->cloud-side correspondences',fc='#fff7d6',ec='#a16207',fs=7.8,bold=False)
box(3.2,2.05,7.1,1.85,'Evaluation (GT only offline in eval_edgepx.py; inference reads NO GT)\nIR = unique physical edge-point corrs GT pos err <=0.15m; IN = mean true count;\nFMR = IR>0.05; IR_dir = true & undirected tangent residual <=15deg;\nIR_gtd/IN_gtd/FMR_gtd = official gtd pixel metric 0.3m;\nRR = RRE<20deg & RTE<0.5m over full manifest; RRE/RTE conditional;\nFPS = N_pairs / sum(pair_total_time_s); identity baseline reported',fc='#f3f4f6',ec='#374151',fs=7.9)
# arrows
arr(2.75,8.9,3.2,8.8); arr(2.75,8.35,6.7,8.45); arr(2.75,6.55,3.2,6.75)
arr(6.2,8.6,6.7,8.55); arr(6.2,6.7,6.7,7.7)
arr(2.75,6.1,6.7,5.9)
arr(10.8,8.4,11.15,8.5); arr(10.8,6.0,11.15,7.8)
arr(13.9,7.6,13.9,7.2)
arr(10.8,5.6,11.15,5.8)
arr(13.9,4.55,13.9,3.9)
arr(10.3,5.4,11.15,2.95)
arr(2.75,4.2,6.7,2.95,color='#b26a00')
arr(10.3,2.6,11.15,2.6)
plt.tight_layout()
out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/edgepx_v2_pipeline.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
