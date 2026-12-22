import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(14.5, 7.2)); ax.set_xlim(0,14.5); ax.set_ylim(0,7.2); ax.axis('off')
def box(x,y,w,h,t,fc,fs=8):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=fc,ec='#333',lw=1.1))
 ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.3,color='#333'))
ax.add_patch(Rectangle((0.1,3.6),14.3,3.4,fill=False,ec='#555',ls='--',lw=1.2))
ax.text(0.25,6.8,'A. TF-GLOBAL D3 CACHE INPUTS (shared structural representation, no GT/training)',fontsize=10,weight='bold')
box(0.3,4.9,4.0,1.3,'TF-Global source D3 cache\nstructural_cache/src/<image>.npz\nP, NP, wP, tr (<=2500 pts; seed1)\nsource DA3 depth + K585', '#dbeafe',7.8)
box(5.0,4.9,4.1,1.3,'TF-Global target D3 cache\nstructural_cache/tgt_conf_adap_v2/<cloud>.npz\nP, NP, wP, tr (filled render + conf)\n<=2500 pts; one -5.6e-7 weight clamped 0', '#dbeafe',7.6)
box(9.6,4.9,4.4,1.3,'Source dense proxy grid (required by objective)\nD1 local_features -> D2 plane_mixture -> D3 edge\nsame operators as cache; edge/max(edge_valid)\nvc mask; no extra conf weight', '#dcfce7',7.5)
box(0.3,3.8,14.0,0.8,'Structural-prior proposal consumes source/target cache P,NP,wP directly (rotation prior + FFT translation + proxy scoring); target proxy points = target D3 cache P,NP,wP. Algorithm params unchanged (64 starts/200 normals/kappa10/sigma_d.10); version structural_prior_v3_d3cache_20261219.', '#f8fafc',7.7)
ax.add_patch(Rectangle((0.1,0.2),14.3,3.2,fill=False,ec='#222',lw=1.5))
ax.text(0.25,3.15,'B. DEV56 VALIDATION (56 pairs, old raw-field v2 vs D3-cache v3; same rot_cluster10 selector)',fontsize=10,weight='bold')
box(0.3,1.7,4.4,1.2,'Validation run (fixed dev56, 0 error)\nstructural_ind56_v3_d3cache.json\nmean sec/pair 23.95 vs old 32.74 (-27%)\nn_eval mean 2585 vs 2628\nvalidate_d3cache_dev56_v1.json', '#fef3c7',7.8)
box(5.0,1.7,4.4,1.2,'Pool oracle min RRE mean 3.235 -> 3.024\nRRE<5 pool 51 -> 50 /56\nRRE<10 pool 55 -> 55 /56\n(proposal coverage comparable)', '#e0e7ff',7.8)
box(9.7,1.7,4.3,1.2,'Selector outcome (rot_cluster10)\nRRE<5 35->36 (.625->.643)\nRRE<10 54->50 (.964->.893)\nmean 4.953->10.189; median 4.373->4.493\nRR .339->.321; bad 48->48', '#fee2e2',7.5)
box(0.3,0.5,13.8,0.9,'Conclusion: D3-cache adaptation is valid and faster, but target cache filled/raster field differs from old raw target field; some pairs lose structural low-RRE candidates / change rotation clusters; frozen consensus head degrades tail (high27 mean 5.99->13.23, <10 26->22/27). Full eval NOT restarted; old full jobs stopped; interface decision pending.', '#fff7ed',7.7)
plt.tight_layout(); plt.savefig('idea-stage/figures/d3cache_input_flow.png',dpi=180,bbox_inches='tight'); print('saved')
