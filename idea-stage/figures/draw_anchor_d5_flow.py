import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(15.5, 8.2)); ax.set_xlim(0, 15.5); ax.set_ylim(0, 8.2); ax.axis('off')
def box(x,y,w,h,t,fc,fs=8.2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',fc=fc,ec='#333',lw=1.1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.35,color='#222'))
ax.text(0.25,7.95,'Anchor-D5 coarse pose contract: mandatory TF-Global V2 default anchor + common D5 6DoF likelihood argmax',fontsize=10.8,weight='bold')
box(0.3,5.9,4.1,1.35,'TF-Global V2 default branch (frozen)\nD4/D5 default coarse output\nanchor pose T_anchor (not GT)\nvalid SE(3), order first / tie precedence','#dbeafe',7.7)
box(0.3,3.8,4.1,1.35,'Structural-prior proposal branch\nrepresentation dense_grid+raw (frozen)\nSP candidate slots (actual 10-13)\nNO slot-vote / NO rotation-only consensus','#dcfce7',7.5)
box(4.95,4.85,4.3,1.45,'Candidate contract bank\n{anchor} ∪ {SP candidates}\n(optional D4 ablation)\nall valid T_s2t; provenance recorded\nno threshold classification; no extra refinement','#fef3c7',7.6)
arr(4.4,6.25,4.95,5.75); arr(4.4,4.65,4.95,5.4)
box(9.75,4.85,5.45,1.45,'Common frozen TF-Global D5 composite likelihood\nsource point_cache_2500 + target filled_target_field\nobj_sel(n_eval400,w_exp2,w_floor0)\n+ 0.05 * obj_search(n_eval350,w_exp1,w_floor.3)\ndefault sg=.15, st=.40; score every candidate independently','#e0e7ff',7.4)
arr(9.25,5.6,9.75,5.6)
box(4.95,2.35,6.1,1.35,'Selection contract\nT_out = argmax_{T in bank} S_D5(T)\nties: candidate order (anchor first)\noutput selected original T (no extra refinement)\nrecord all scores/roles/index; no GT/training','#fde68a',7.6)
arr(12.45,4.85,10.8,3.7)
box(11.35,2.35,3.85,1.35,'GT-offline evaluation\nAGENTS.md unified v2\nfixed manifest denominator\nbaseline protocol compare passed\nRR/RRE/RTE not weaker than V2','#f1f5f9',7.5)
arr(11.05,3.0,11.35,3.0)
ax.add_patch(Rectangle((0.2,0.35),15.05,1.55,fill=False,ec='#333',lw=1.4))
ax.text(0.35,1.72,'Validation: dev56 exploration + full 7Scenes 2629 / ScanNet 551; primary Anchor-D5 on dense_grid+raw; ablations anchor-only (=baseline), SP-only, anchor+D4+SP',fontsize=8.8,weight='bold')
box(0.4,0.55,4.7,0.95,'QA / contract checks\nvalid T each candidate; pool underfill recorded\nno GT read in selection; baseline anchor identity','#f8fafc',7.3)
box(5.3,0.55,4.7,0.95,'Expected mechanism\nrotation-only voting ignored translation -> replaced\nby translation-sensitive D5 likelihood; default anchor\nprevents catastrophic switching','#f8fafc',7.3)
box(10.2,0.55,4.8,0.95,'Success criteria (full both datasets)\nRR >= V2; RRE mean & median <= V2;\nRTE mean <= V2; complete/0 error/protocol pass','#f8fafc',7.4)
plt.tight_layout(); plt.savefig('idea-stage/figures/anchor_d5_flow.png',dpi=180,bbox_inches='tight'); print('saved')
