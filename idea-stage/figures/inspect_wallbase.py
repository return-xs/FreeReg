import sys, numpy as np, cv2
sys.path.insert(0,'.'); sys.path.insert(0,'idea-stage/pilots')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import experiments.freereg_elemgraph.e14_nodes as N
img,cloud,K,T=N.load_pair(0)
fig,ax=plt.subplots(figsize=(12,6))
ax.imshow(img)
for y in range(0,480,40): ax.axhline(y,color='w',lw=.5,alpha=.5)
for x in range(0,640,40): ax.axvline(x,color='w',lw=.5,alpha=.5)
for y in range(0,480,40):
    ax.text(2,y,str(y),color='yellow',fontsize=7,va='bottom')
for x in range(0,640,40):
    ax.text(x,4,str(x),color='yellow',fontsize=7)
ax.set_xlim(0,420); ax.set_ylim(420,200)
plt.tight_layout(); plt.savefig('idea-stage/figures/inspect_wallbase.png',dpi=120,bbox_inches='tight')
print('saved')
