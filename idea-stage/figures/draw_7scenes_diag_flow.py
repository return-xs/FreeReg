import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(12,5.2)); ax.set_xlim(0,12); ax.set_ylim(0,5.2); ax.axis('off')
def box(x,y,w,h,txt,fc):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',fc=fc,ec='#333',lw=1.2))
 ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=9.5,wrap=True)
def arrow(x1,y1,x2,y2):
 ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.4,color='#333'))
box(0.2,3.2,2.3,1.3,'Saved TF_GLOBAL v2\npredictions (2629)\n+ FreeReg raw PnP\n+ exact v2 GT eval','#dbeafe')
box(0.2,0.8,2.3,1.3,'Offline GT assets\nGT poses, source GT depth,\ncloud/target depth\n(diagnostic only)','#fef3c7')
box(3.0,3.2,2.3,1.3,'4-way quadrant\nraw only=712 / both=595\nours only=356 / neither=966','#dcfce7')
box(3.0,0.8,2.3,1.3,'Per-pair metrics\nRRE/RTE/RMSE,\nD4/D5 GT vs ours score,\nweighted overlap wfrac10','#e0e7ff')
box(5.8,3.2,2.4,1.3,'Hypothesis A: target\nstructure complete/less broken?\nTarget field stats + cloud\ndensity/support, AUC test','#fee2e2')
box(5.8,0.8,2.4,1.3,'Hypothesis B: source\nDA3 depth bias?\nDA3 vs GT scale/MAE/\nshape, AUC test','#fee2e2')
box(8.7,3.2,3.0,1.3,'Result A: weak\nAUC w_mean=.505,\nlam_top=.461, dir=.483;\n7S slightly smoother than SN','#f1f5f9')
box(8.7,0.8,3.0,1.3,'Result B: strong\nDA3 MAE AUC=.865,\nratio rawonly .939 vs both 1.001;\nGT overlap AUC=.134','#f1f5f9')
arrow(2.5,3.85,3.0,3.85); arrow(2.5,1.45,3.0,1.45); arrow(1.35,3.2,1.35,2.1)
arrow(5.3,3.85,5.8,3.85); arrow(5.3,1.45,5.8,1.45)
arrow(4.15,3.2,4.15,2.1)
arrow(8.2,3.85,8.7,3.85); arrow(8.2,1.45,8.7,1.45)
arrow(3.0,1.45,5.8,1.45); arrow(5.8,3.2,3.0,3.2)
ax.text(6,0.15,'Selected-pair visualization: source RGB + target structure projection (GT/ours/raw); 3D target-frame structure alignment; DA3 vs GT depth ratio maps',ha='center',fontsize=9,color='#555')
plt.tight_layout(); plt.savefig('idea-stage/figures/7scenes_diag_flow.png',dpi=180,bbox_inches='tight')
print('saved')
