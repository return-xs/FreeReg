import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
fig, ax = plt.subplots(figsize=(16, 9.5))
ax.set_xlim(0, 16); ax.set_ylim(0, 9.5); ax.axis('off')

def box(x, y, w, h, t, fc='#e8f1fb', ec='#2b5d8a', fs=7.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.08',
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)

def arr(x1, y1, x2, y2, c='#333'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=12, lw=1.2, color=c))

ax.text(8.0, 9.2,
        'TF_GLOBAL optimization: direct target-cloud structural field + hierarchical coarse-to-fine D4',
        ha='center', fontsize=12, fontweight='bold')

box(0.15, 7.4, 2.6, 1.4,
    'IMAGE SIDE\nRGB + DA3 depth Ds/Ks\nD1 local features\nD2 BIC plane mix\nD3 tie-rank edge field\n-> source points P,NP,wP',
    fc='#e8f7e8', ec='#2e7d32')
box(0.15, 5.55, 2.6, 1.4,
    'TARGET SIDE (new)\ntarget cloud native 3D\nkNN k=20 PCA normals\ncontinuous resid/thick/\nnormal-diff/logz-std\n-> Q,NQ,wQ (no raster)',
    fc='#f3e8ff', ec='#6d28d9')
box(3.15, 7.1, 3.0, 1.55,
    'Stage 1a: coarse proposal\nDE on SO(3)xR3 with\nreduced n_eval / iter / pop\nall seeds x sigmas\n(raw + coarse IRLS)',
    fc='#dbeafe', ec='#1e40af')
box(3.15, 4.95, 3.0, 1.55,
    'Stage 1b: full re-rank/refine\nscore every proposal with\nfull sel_n_eval (400)\nkeep top full_top by score\nfull IRLS refine top candidates',
    fc='#dbeafe', ec='#1e40af')
box(6.6, 6.7, 2.9, 1.55,
    'Stage 2: sharp translation\nfor top stage2_top rotations\nfull sharp objective\nDE translation search',
    fc='#fff7d6', ec='#a16207')
box(6.6, 4.55, 2.9, 1.55,
    'D5 selection\nall candidates + identity\nfull composite score\nsharp + 0.05 * robust\nargmax -> T (source->target)',
    fc='#fde8e8', ec='#9b1c1c')
box(9.95, 5.6, 2.7, 1.55,
    'Outputs / evaluation\npose T = sR x + t\n(current s=1 rigid;\noptional scale search)\nRR/RRE/RTE on manifest;\nIR/FMR = N/A (pose-only)',
    fc='#f3f4f6', ec='#374151')
box(9.95, 3.5, 2.7, 1.35,
    'Ablation codes\nCLOUD_TGT: direct cloud target\nRENDER_TGT: old raster target\nHIER_H*: coarse->fine budget\nSCALE: optional s search',
    fc='#ede9fe', ec='#5b21b6', fs=7.2)
box(0.15, 3.0, 5.0, 1.45,
    'Training-free constraint\nno GT pose / no manual ROI / no thresholds classification\ncoarse stage only changes search proposal; scoring,\nrefinement, selection remain full continuous likelihood',
    fc='#ecfccb', ec='#4d7c0f', fs=7.4)

arr(2.75, 8.1, 3.15, 8.0)
arr(2.75, 6.25, 3.15, 7.4)
arr(2.75, 6.25, 3.15, 5.6)
arr(4.65, 7.1, 4.65, 6.5)
arr(6.15, 7.2, 6.6, 7.4)
arr(6.15, 5.5, 6.6, 5.4)
arr(8.05, 6.7, 8.05, 6.1)
arr(9.5, 5.7, 9.95, 6.2)
plt.tight_layout()
out = '/home/data/return/paper_exam/FreeReg/idea-stage/figures/tfopt_cloud_hierarchical_flow.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print('saved', out)
