import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(14, 5))
ax.set_xlim(0, 14); ax.set_ylim(0, 5); ax.axis('off')
boxes = [
 (0.3, 2.2, 2.5, 1.4, 'Target raw sparse depth\n10.depth.png (3.7% valid)\n+ dense plane labels Lt'),
 (3.2, 2.2, 2.6, 1.4, 'Per-label 3D plane fit\non RAW points only\n(SVD + trimmed refit)'),
 (6.2, 2.2, 2.6, 1.4, 'Sparse-native depth\nz = d/(n·r) per label\nfailed/unknown -> 0'),
 (9.2, 2.2, 2.6, 1.4, 'Depth-first edge v2\nlabels + normals + roughness\nB / C / P + corners'),
 (11.9, 2.2, 1.8, 1.4, 'Compare vs\ndense-fill target\n(pair1 diagnostics)'),
]
for x,y,w,h,t in boxes:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc='#eef4ff',ec='#3b5bdb',lw=1.5))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
for x0,x1 in [(2.8,3.2),(5.8,6.2),(8.8,9.2),(11.8,11.9)]:
    ax.add_patch(FancyArrowPatch((x0,2.9),(x1,2.9),arrowstyle='->',mutation_scale=15,lw=1.5,color='#333'))
ax.text(7,4.55,'P0 sparse-target experiment: use raw point cloud as primary support; upstream dense completion is only a comparison baseline',
        ha='center',fontsize=10,weight='bold')
ax.text(7,0.7,'No GT used; training-free; plane labels come from upstream dense segmentation, plane parameters are estimated only from raw sparse points.',
        ha='center',fontsize=8.5,color='#444')
plt.tight_layout(); fig.savefig('idea-stage/figures/sparse_target_pipeline.png', dpi=150, bbox_inches='tight'); print('saved')
