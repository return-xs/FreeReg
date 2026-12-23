"""Draw KSC-TF v4 single end-to-end architecture flow."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path('/home/data/return/paper_exam/FreeReg'); OUT=ROOT/'idea-stage/figures/ksc_architecture_v4_flow.png'
def box(ax,x,y,w,h,title,lines,fc,ec):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.02',linewidth=1.4,edgecolor=ec,facecolor=fc))
    ax.text(x+w/2,y+h-0.05,title,ha='center',va='top',fontsize=10,weight='bold',color='#17375e')
    ax.text(x+w/2,y+(h-.09)/2,'\n'.join(lines),ha='center',va='center',fontsize=8.2,color='#1d1d1d',linespacing=1.25)
def arr(ax,p0,p1): ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle='-|>',mutation_scale=12,linewidth=1.4,color='#555',shrinkA=2,shrinkB=2))
fig,ax=plt.subplots(figsize=(17,9.8)); ax.set_xlim(0,1); ax.set_ylim(-.03,1); ax.axis('off')
ax.text(.5,.975,'KSC-TF v4: single end-to-end key-structure constraint field → hypothesis tree → partial-observation MAP (training-free)',ha='center',va='top',fontsize=13.7,weight='bold')
ax.text(.5,.94,'No A/B/C inference branches; strata only for offline evaluation; no GT inference, no threshold classification, no per-dataset weights',ha='center',va='top',fontsize=9.2,color='#555')
box(ax,.03,.72,.28,.18,'Inputs (no GT)',
    ['source RGB + DA3 depth, K_s','target point cloud Q, K_t','fixed raw support IDs & masses',
     'no scene/type branch; same operators all pairs','GT only offline metrics'],'#eef4ff','#315a9a')
box(ax,.36,.72,.29,.18,'Stage 1: Key-Structure Constraint Field (KSF)',
    ['both sides unified constraint tokens:','plane / line direction / true intersection / incidence / spacing / support-contact',
     'token = geometric constraint + raw pixel/point support + uncertainty + visibility',
     'no fragment centroid as object frame; no hard threshold labels',
     'spatial relations as constraints: angles, vector/distance, incidence, spacing'],'#eef8f4','#2f7a5c')
box(ax,.70,.72,.27,.18,'Stage 2: D4-KSC Constraint-Growing Hypothesis Tree',
    ['start from minimal solvers by constraint type','expand by most discriminating new constraint',
     'state = matched constraints + pose/remaining DOF + used raw IDs',
     'discrete ambiguity branches; continuous DOF wait for new constraints',
     'global fixed beam/expansions/solver budget; legal SE(3) only',
     'one tree, no multi-view/anchor/multi-stream candidate pile'],'#fff5e8','#a96b1d')
box(ax,.12,.38,.34,.24,'Stage 3: D5-KSC Unified Partial-Observation Likelihood',
    ['candidate-conditioned visibility / occlusion; independent raw support',
     'fixed original evidence mass and fixed denominator (no re-normalization)',
     'robust continuous residual/relation likelihood with physical uncertainties',
     'independent-supported occlusion/unobserved not penalized; visible observed conflict penalized',
     'same raw support not double-counted; proposal/verification ID split fixed',
     'one continuous objective for all candidates; no zscore 7-channel pile/no threshold gating'],'#f0f7ff','#315a9a')
box(ax,.55,.38,.30,.24,'Output',
    ['argmax_T D5-KSC(T) → raw T_s2t','optional one deterministic same-budget recheck inside same objective',
     'all candidates return raw pose; no post-hoc per-scene rules',
     'report RR/RRE/RTE/bad_pose + candidate/expansion/validation cost'],'#f4effb','#6a4a9a')
box(ax,.08,.10,.42,.17,'Offline evaluation strata (NOT used in inference)',
    ['A: asymmetric/partial-visible key structure (single-side incomplete/occluded)',
     'B: few common structures / target ambiguous' ,'C: high key-structure coverage but large wrong pose',
     'D: near-correct rotation, pure translation error (deferred to later refinement)',
     'GT-only diagnostic strata for reporting/ablation; never gates or switches architecture'],'#fff8ee','#9a6a2f')
box(ax,.55,.10,.37,.17,'Pre-registered controls',
    ['TF-Global/MVF baselines; ordinary geometric graph same solver',
     'ablate spatial relations / partial observation / ambiguity branches',
     'source 2D-ray vs DA3-lifted 3D constraints',
     'fixed candidate count and fixed cost reported separately; oracle recall diagnostic only'],'#edf2fb','#3b5f9a')
arr(ax,(.31,.81),(.36,.81)); arr(ax,(.65,.81),(.70,.81)); arr(ax,(.82,.72),(.55,.62)); arr(ax,(.46,.50),(.55,.50))
arr(ax,(.73,.38),(.40,.27)); arr(ax,(.28,.10),(.35,.24))
ax.text(.02,-.018,'Research motivation: low key-structure overlap / one-side incomplete visibility / target structure ambiguity cause remaining failures; human observation logic → key-structure constraints → hypothesis → recheck, all in one unified flow.',ha='left',va='bottom',fontsize=7.8,color='#333')
OUT.parent.mkdir(parents=True,exist_ok=True); fig.savefig(OUT,dpi=170,bbox_inches='tight',facecolor='white'); print('saved',OUT)
