"""E19: element token = canonical frame + extent + surface profile (one object, two channels)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
INK='#1f2937'; MUT='#6b7280'; A='#0f766e'; B='#7c3aed'; C='#1d4ed8'; W='#b45309'
def box(ax,x,y,w,h,t,b,e,fc='white',fs=8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.02',lw=1.4,ec=e,fc=fc))
    ax.text(x+w/2,y+h-0.04,t,ha='center',va='top',fontsize=fs+1,color=e,fontweight='bold')
    ax.text(x+0.022,y+h-0.105,b,ha='left',va='top',fontsize=fs,color=INK,linespacing=1.5)
def arr(ax,p,q,c=MUT,rad=0):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=13,lw=1.5,color=c,connectionstyle=f'arc3,rad={rad}'))
fig,ax=plt.subplots(figsize=(15,8)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
ax.text(0.5,0.975,'E19 · one element, two orthogonal channels — used together, not compared',
        ha='center',va='top',fontsize=14,color=INK,fontweight='bold')
ax.text(0.5,0.935,'the comparison question was wrong: surface composition and contour shape are orthogonal, so a single distance only measures the population',
        ha='center',va='top',fontsize=9,color=MUT)
box(ax,0.02,0.62,0.20,0.27,'Channel A · surface','normal map (both sides)\n-> frozen ViT patch tokens\n\nencodes WHAT the surface is\n(invariant to scale)\n\nblind to: shape / extent',A)
box(ax,0.02,0.30,0.20,0.27,'Channel B · contour','edge segments -> closed loop\n-> length / orientation stats\n\nencodes HOW BIG / WHICH WAY\n(blind to surface)\n\nblind to: material / occlusion',B)
box(ax,0.26,0.46,0.24,0.43,'Element token in its CANONICAL frame','frame:  n (normal)\n        e1,e2 (in-plane axes)\n        origin = contour centroid\n\nextent:  w,h in (e1,e2)  <- channel B\n\nsurface profile:\n  token grid re-expressed in\n  (e1,e2)  <- channel A\n\n-> both channels live in the\n   SAME frame, so they can be\n   matched jointly AND partially',W)
box(ax,0.54,0.62,0.20,0.27,'Match = product, not sum','P(i~j) = P_shape * P_surface\n\na match must satisfy BOTH\n-> surface covers shape-ambiguous\n   cases (truncation, repeats)\n-> shape covers surface-ambiguous\n   cases (flat wall, no texture)',C)
box(ax,0.54,0.30,0.20,0.27,'Partial / occluded','match only the observed part:\n  visible extent in (e1,e2)\n  visible surface profile\n\nscore normalised by the\nvisible area, not the full\nelement -> occlusion does not\npunish a correct match',C)
box(ax,0.78,0.46,0.20,0.43,'Pose','matched elements ->\n  centroid (1 point per element)\n  + frame axes (n, e1, e2)\n  + contact edges\n\nUmeyama / PnP -> (s,R,t)\n\nsurface channel also gives the\nVERIFICATION: reproject the\nsurface profile, must agree',W)
arr(ax,(0.22,0.75),(0.258,0.75),A); arr(ax,(0.22,0.43),(0.258,0.50),B)
arr(ax,(0.50,0.75),(0.538,0.75),W); arr(ax,(0.50,0.50),(0.538,0.43),W)
arr(ax,(0.74,0.75),(0.778,0.72),C); arr(ax,(0.74,0.43),(0.778,0.55),C)
box(ax,0.02,0.03,0.96,0.20,'What changes vs E16-E18',
 'E16/E18 asked "which descriptor wins" -> measured the population, not the method.  Here each channel has a job: shape PROPOSES candidates, surface VERIFIES them;\n'
 'the joint score is a product of two independent likelihoods, so a wrong match must beat both at once.  Partial visibility is handled in the canonical frame, not by pooling.\n'
 'Falsifiable test: on object-level elements with controlled occlusion, a correct match must survive when EITHER channel is degraded; a single-channel score must not.',
 MUT,fc='#f9fafb',fs=7.6)
plt.tight_layout(); plt.savefig('idea-stage/figures/e19_fusion_20261211.png',dpi=155,bbox_inches='tight')
print('saved')
