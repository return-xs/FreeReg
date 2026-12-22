import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig,ax=plt.subplots(figsize=(14,8.6)); ax.set_xlim(0,14); ax.set_ylim(0,8.6); ax.axis('off')
def box(x,y,w,h,txt,fc,fs=8.0):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',fc=fc,ec='#333',lw=1.1))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs)
def arr(x1,y1,x2,y2):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.3,color='#333'))
# top: native TF-Global v2
ax.add_patch(Rectangle((0.1,5.0),13.8,3.4,fill=False,ec='#555',ls='--',lw=1.2))
ax.text(0.25,8.15,'A. NATIVE TF-GLOBAL v2 (unchanged baseline; view-dependent edge mismatch)',fontsize=10,weight='bold')
box(0.3,6.7,2.5,1.1,'source RGB\n+ DA3 depth D_s (K_s)','#dbeafe')
box(0.3,5.25,2.5,1.1,'target cloud Q\nrender target depth D_t (K_t)','#dbeafe')
box(3.2,6.7,2.7,1.1,'D1-D3 native\nsource edge field E_s\n(structure cloud P,N_P,w_P)','#dcfce7')
box(3.2,5.25,2.7,1.1,'D1-D3 native\ntarget edge field E_t\n(structure cloud Q,N_Q,w_Q)','#dcfce7')
box(6.35,6.05,2.7,1.55,'Existing TF_GLOBAL x3\nD4 SE(3) DE + IRLS\n-> D5 candidate pool\n(each pair: ~20 candidates,\nbest saved; no RoMa/no training)','#e0e7ff')
box(9.55,6.05,4.1,1.55,'Baseline use:\nscore candidates by point-cloud isotropic\nD4/D5 likelihood; GT only offline eval.\nFailure mode: native structures extracted from\ndifferent camera views -> same instance edge\ndiffers; wrong poses can score higher than GT.','#f1f5f9')
arr(2.8,7.25,3.2,7.25); arr(2.8,5.8,3.2,5.8); arr(5.9,7.25,6.35,6.95); arr(5.9,5.8,6.35,6.55); arr(9.05,6.85,9.55,6.85)
# bottom: proposed swap-view compare
ax.add_patch(Rectangle((0.1,0.1),13.8,4.65,fill=False,ec='#333',lw=1.5))
ax.text(0.25,4.5,'B. PROPOSED SWAP-VIEW STRUCTURAL CONSISTENCY (diagnostic first; no GT in score; no thresholds)',fontsize=10,weight='bold')
box(0.3,3.2,2.5,1.05,'Candidate pose T\n(source->target,\nfrom D4/D5 pool)','#fde68a')
box(0.3,1.0,2.5,1.05,'Native fields\nE_s (source view)\nE_t (target view)\nprecomputed once','#dbeafe')
box(3.15,3.2,3.0,1.05,'SOURCE-VIEW SWAP\nrender Q into source cam\nwith T^-1, K_s -> depth\nD_{t->s}(T)','#fee2e2')
box(3.15,1.55,3.0,1.05,'D1-D3 on rendered depth\nE_{t->s}(T) (stride4)\nfilled holes weighted by\ncontinuous fill confidence','#fee2e2')
box(3.15,0.25,3.0,0.95,'same-view compare\ncos_tilde(E_s, E_{t->s}(T))\n+ fixed normalization','#e0e7ff')
box(6.55,3.2,3.0,1.05,'TARGET-VIEW SWAP\nrender source P into\ntarget cam with T, K_t\n-> depth D_{s->t}(T)','#fef3c7')
box(6.55,1.55,3.0,1.05,'D1-D3 on rendered depth\nE_{s->t}(T) (stride4)\nfilled holes weighted by\ncontinuous fill confidence','#fef3c7')
box(6.55,0.25,3.0,0.95,'same-view compare\ncos_tilde(E_t, E_{s->t}(T))\n+ fixed normalization','#e0e7ff')
box(9.95,2.25,3.65,2.05,'Symmetric score\nS_sym(T)=0.5[ s_source(T) + s_target(T) ]\n\nAblate ONE-WAY (s_source only / s_target only)\nvs SYMMETRIC; fixed common grid/denominator,\ncontinuous Gaussian tolerance (no hard threshold).','#f3e8ff')
box(9.95,0.65,3.65,1.25,'Use (staged; pre-registered go/no-go)\n1) score GT / ours / raw poses (diagnosis)\n2) rerank existing D4/D5 pool (no new DE)\n3) optional local refinement around top-T\nGT only offline eval; paired W/L; report bad/RRE/RTE.','#f1f5f9')
for x1,y1,x2,y2 in [(2.8,3.72,3.15,3.72),(2.8,1.52,3.15,1.8),(1.55,3.2,1.55,2.05),(3.15,3.0,3.15,2.6),(6.15,3.0,6.55,2.6),(6.55,0.9,6.55,0.72),(9.55,3.3,9.95,3.3),(9.55,0.72,9.95,0.72),(6.55,3.72,6.0,3.72)]:
    if (x1,y1,x2,y2)==(1.55,3.2,1.55,2.05):
        arr(1.55,3.2,1.55,2.05)
    elif (x1,y1,x2,y2)==(3.15,3.0,3.15,2.6):
        arr(3.15,3.2,3.15,2.6)
    elif (x1,y1,x2,y2)==(6.15,3.0,6.55,2.6):
        arr(6.0,3.2,6.55,2.6)
    elif (x1,y1,x2,y2)==(6.55,0.9,6.55,0.72):
        arr(6.55,1.55,6.55,0.72)
    elif (x1,y1,x2,y2)==(9.55,3.3,9.95,3.3):
        arr(9.15,3.72,9.95,3.3)
    elif (x1,y1,x2,y2)==(9.55,0.72,9.95,0.72):
        arr(9.55,0.72,9.95,0.72)
    elif (x1,y1,x2,y2)==(6.55,3.72,6.0,3.72):
        arr(6.55,3.72,6.0,3.72)
    elif (x1,y1,x2,y2)==(2.8,3.72,3.15,3.72):
        arr(2.8,3.72,3.15,3.72)
    elif (x1,y1,x2,y2)==(2.8,1.52,3.15,1.8):
        arr(1.4,2.05,1.4,2.05)
    else:
        arr(x1,y1,x2,y2)
ax.text(7.0,0.02,'Note: both cross-renders use the SAME candidate T (target->source T^-1; source->target T); native E_s/E_t are extracted once in their own camera views.',ha='center',fontsize=7.5,color='#444')
plt.tight_layout(); plt.savefig('idea-stage/figures/swapview_tf_flow.png',dpi=180,bbox_inches='tight')
print('saved idea-stage/figures/swapview_tf_flow.png')
