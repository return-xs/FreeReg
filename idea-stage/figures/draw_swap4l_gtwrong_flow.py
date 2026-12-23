"""Draw offline GT-vs-near-wrong local discrimination diagnostic flow."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'idea-stage/figures/swap4l_gtwrong_flow.png'

def box(ax, x, y, w, h, title, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                 linewidth=1.4, edgecolor=ec, facecolor=fc))
    ax.text(x+w/2, y+h-0.045, title, ha='center', va='top', fontsize=9.4,
            weight='bold', color='#17375e')
    ax.text(x+w/2, y+(h-.085)/2, '\n'.join(lines), ha='center', va='center',
            fontsize=8.0, color='#1d1d1d', linespacing=1.25)
def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=11,
                                 linewidth=1.3, color='#555', shrinkA=2, shrinkB=2))

fig, ax = plt.subplots(figsize=(16, 7.8))
ax.set_xlim(0, 1); ax.set_ylim(-.03, 1); ax.axis('off')
ax.text(.5, .97, 'SwapView-4L: offline crossswap GT-vs-near-wrong local discrimination diagnostic',
        ha='center', va='top', fontsize=14, weight='bold')
ax.text(.5, .925, 'No inference/selection use of GT; tests whether crossswap log-likelihood locally peaks at reference pose vs deterministic perturbations',
        ha='center', va='top', fontsize=9.2, color='#555')
box(ax, .03, .62, .25, .22, 'Inputs (56 dev pairs)',
    ['manifest source/target poses (offline ref)', 'source RGB + DA3 D_s, target cloud Q',
     'fixed source/target sample IDs 400/400', 'intrinsic normals/weights once',
     'no candidate pool needed'], '#eef4ff', '#315a9a')
box(ax, .33, .62, .29, .22, 'Reference vs near-wrong transforms',
    ['T_gt = inv(source_pose) @ target_pose', 'rot ±5°, ±10° about x/y/z (12)',
     'trans ±0.05, ±0.15 m along x/y/z (12)', 'same T convention s2t',
     'wrong poses never enter selection/default'], '#fff5e8', '#a96b1d')
box(ax, .67, .62, .29, .22, 'Fast crossswap-only evaluation',
    ['render T^-1 Q in source; T C_s in target', 'winner original IDs -> 0/1 visibility',
     'fixed denominator N_t N_s; log-domain kernel',
     'F0 undirected/uniform; planarity/directed optional',
     'same fast path validated vs full evaluate'], '#f4effb', '#6a4a9a')
box(ax, .10, .25, .35, .22, 'Paired local comparison per pair',
    ['logL_cross(T_gt) vs each logL_cross(T_wrong)',
     'delta = logL_gt - logL_wrong (>0 means GT preferred)',
     'W/L/T by perturbation family',
     'also: fraction of pairs GT > ALL 24 wrong poses'],
    '#eef8f4', '#2f7a5c')
box(ax, .55, .25, .35, .22, 'Diagnostic output',
    ['summary JSON + per-pair deltas/visibility',
     'local discrimination is not candidate-pool retrieval',
     'no threshold/training/GT inference',
     'interpret cautiously; no default change'], '#edf2fb', '#3b5f9a')
box(ax, .22, .02, .56, .075, 'Use in 4L decision',
    ['if crossswap fails to prefer T_gt over small perturbations, mechanism evidence weak for this implementation'],
    '#f4f4f4', '#666666')
arrow(ax, (.28, .73), (.33, .73)); arrow(ax, (.62, .73), (.67, .73))
arrow(ax, (.50, .62), (.30, .47)); arrow(ax, (.75, .62), (.72, .47))
arrow(ax, (.28, .25), (.35, .095)); arrow(ax, (.72, .25), (.62, .095))
ax.text(.02, -.015, 'Residual limitation: local-optimum diagnostic does not by itself rule out global retrieval/candidate-pool effects; compare with frozen-pool and proposed dedicated rerender/occlusion controls.',
        ha='left', va='bottom', fontsize=7.8, color='#333')
fig.savefig(OUT, dpi=170, bbox_inches='tight', facecolor='white')
print('saved', OUT)
