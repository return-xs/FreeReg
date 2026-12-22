import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['DejaVu Sans']
fig,ax=plt.subplots(figsize=(14,8)); ax.set_xlim(0,14); ax.set_ylim(0,8); ax.axis('off')
def box(x,y,w,h,t,fc='#e8f1fb',ec='#2b5d8a',fs=7.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',fc=fc,ec=ec,lw=1.3))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,lw=1.2,color='#333'))
ax.text(7,7.65,'Target structural field TGT_CONF_ADAP: density/resolution-adaptive rendered field',ha='center',fontsize=12,fontweight='bold')
box(0.15,5.4,2.4,1.3,'Target point cloud\ncamera frame\nfinite & z>0 only',fc='#f3e8ff',ec='#6d28d9')
box(2.95,5.4,2.9,1.3,'Project with K/H/W\nestimate median projected\npoint spacing s_px\n(no dataset constant)',fc='#dbeafe',ec='#1e40af')
box(6.25,5.4,2.8,1.3,'Adaptive z-buffer splat\nradius = 2*min(H,W)/480\nfill holes nearest + dist_px',fc='#dbeafe',ec='#1e40af')
box(9.45,5.4,2.4,1.3,'Symmetric D1-D3\nlocal features + BIC plane\nmixture + edge field\n-> P, N, wP',fc='#dbeafe',ec='#1e40af')
box(2.95,3.25,2.9,1.35,'Continuous confidence\nconf = exp(-0.5*(dist_px /\n(conf_ratio*s_px))^2)\nconf_ratio=3.5',fc='#dbeafe',ec='#1e40af')
box(6.25,3.25,2.8,1.35,'Weight fusion\nwP <- wP*(conf_floor +\n(1-conf_floor)*conf)\nconf_floor=0.5',fc='#dbeafe',ec='#1e40af')
box(9.45,3.25,2.4,1.35,'Target field\nQ, NQ, wQ\ncontinuous, no hard\nthreshold / GT / train',fc='#f3e8ff',ec='#6d28d9')
box(0.15,1.25,4.2,1.5,'Source side unchanged\nRGB + DA3 depth -> D1-D3\n-> P, NP, wP\n(same image-grid field symmetrically)',fc='#e8f7e8',ec='#2e7d32')
box(4.85,1.25,3.9,1.5,'D4/D5 fixed default\nscalar immediate DE Stage1/2\nall raw/refined/identity candidates\ncomposite selection -> rigid T',fc='#fff7d6',ec='#a16207')
box(9.2,1.25,4.5,1.5,'Validation (GT offline only)\n7Scenes SUBSET140 + ScanNet93 screening\nfull 7Scenes/ScanNet v2 evaluation\naccept only if both datasets not degraded\n(no RGBDv2/TUM/12Scenes test now)',fc='#fde8e8',ec='#9b1c1c',fs=7.3)
arr(2.55,6.05,2.95,6.05); arr(5.85,6.05,6.25,6.05); arr(9.05,6.05,9.45,6.05)
arr(4.4,5.4,4.4,4.6); arr(5.85,3.9,6.25,3.9); arr(9.05,3.9,9.45,3.9)
arr(10.65,5.4,10.65,4.6); arr(8.0,3.25,8.0,2.75); arr(4.35,2.0,4.85,2.0)
plt.tight_layout(); out='/home/data/return/paper_exam/FreeReg/idea-stage/figures/target_conf_adaptive_flow.png'
plt.savefig(out,dpi=150,bbox_inches='tight'); print('saved',out)
