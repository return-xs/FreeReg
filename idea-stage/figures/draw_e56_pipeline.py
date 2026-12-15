"""Model / experiment flow diagram for E56 (multi-channel edge evidence).

Draws the data path actually executed by experiments/freereg_multiedge/:
  left  : evidence channels (image + cloud, all in the colour-image frame)
  right : independent reference from the image frame's sensor depth
  bottom: the two scoring protocols and the fusion rule under test
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, x, y, w, h, text, fc, ec='0.3', fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            weight='bold' if bold else 'normal', linespacing=1.25)


def arrow(ax, p, q, color='0.35', style='-|>', lw=1.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(15.5, 8.6))
ax.set_xlim(0, 15.5); ax.set_ylim(0, 8.6); ax.axis('off')

C_IMG = '#e8f0fb'; C_CLD = '#fdece3'; C_REF = '#e9f7ea'; C_STAT = '#f3eef9'
C_FUSE = '#fff6d6'

ax.text(0.35, 8.25, 'E56  multi-channel structural-edge evidence  (7 hard pairs, no training)',
        fontsize=12.5, weight='bold')

# ---- inputs ---------------------------------------------------------------
box(ax, 0.3, 6.9, 2.2, 0.75, 'RGB image\n640x480', C_IMG, bold=True)
box(ax, 0.3, 5.85, 2.2, 0.75, 'Point cloud\n(world frame)', C_CLD, bold=True)
box(ax, 0.3, 4.8, 2.2, 0.75, 'GT pose T\n(world -> camera)', '#eeeeee')
box(ax, 0.3, 3.35, 2.2, 0.95, 'sensor depth\nof the image frame\n(uint16 mm)', C_REF, bold=True)
ax.text(0.3, 3.05, 'evaluation only — never used by the method', fontsize=7.5,
        color='0.35', ha='left')

# ---- channels -------------------------------------------------------------
box(ax, 3.3, 7.55, 4.9, 0.5, 'image channels (per-pixel response maps)', C_IMG, fs=8.5)
img_ch = ['rgb\nintensity', 'col\nLab colour', 'd3d\nDA3 depth', 'd3n\nDA3 normal',
          'd3p\nDA3 plane']
for i, t in enumerate(img_ch):
    box(ax, 3.3 + i * 1.02, 6.55, 0.95, 0.75, t, C_IMG, fs=7.0)
box(ax, 3.3, 5.55, 4.9, 0.5, 'cloud channels (projected with a pose hypothesis)', C_CLD, fs=8.5)
cld_ch = ['cldn\ncloud normal disc.', 'cldp\ncloud plane\nintersections']
for i, t in enumerate(cld_ch):
    box(ax, 3.3 + i * 1.25, 4.6, 1.15, 0.75, t, C_CLD, fs=6.8)
box(ax, 6.15, 4.6, 2.05, 0.75, 'reference edges\nsil / crease / contact\n(plane fit + depth jump)',
    C_REF, fs=7.2)

arrow(ax, (2.5, 7.27), (3.3, 7.35))
arrow(ax, (2.5, 6.22), (3.3, 5.95))
arrow(ax, (2.5, 5.17), (3.3, 5.75))
arrow(ax, (2.5, 3.55), (6.15, 4.6), color='0.45', ls='--')
arrow(ax, (6.6, 4.6), (6.0, 4.15), color='0.45', ls='--')

# ---- per-sample locator ---------------------------------------------------
box(ax, 3.3, 3.2, 3.15, 0.95,
    'per-edge locator\nprofile along the reference normal\n±7 px, 0.25 px, sub-pixel peak',
    C_STAT, fs=7.6)
arrow(ax, (4.3, 4.6), (4.3, 4.15))
arrow(ax, (7.2, 4.6), (6.9, 4.15))
box(ax, 6.85, 3.2, 3.0, 0.95,
    'statistics\nsigned offset · ρ(a,b) · complement\nempirical false-detection budget',
    C_STAT, fs=7.6)
box(ax, 10.15, 3.2, 2.55, 0.95,
    'fusion under test\nweighted mean of channels\n(weights from other pairs)',
    C_FUSE, fs=7.6)
arrow(ax, (6.45, 3.67), (6.85, 3.67))
arrow(ax, (9.85, 3.67), (10.15, 3.67))

# ---- pixel protocol -------------------------------------------------------
box(ax, 3.3, 1.85, 5.4, 0.95,
    'pixel protocol: rank pixels by response, take exactly N\n'
    '(0.1–5 % of the image = fixed false-positive budget)\n'
    'recall = reference pixels within 2 px of a detection',
    C_STAT, fs=7.6)
arrow(ax, (4.3, 4.6), (4.3, 2.8), color='0.45')
arrow(ax, (7.2, 4.6), (7.2, 2.8), color='0.45')
box(ax, 8.95, 1.85, 3.75, 0.95,
    'budget-split union\n|top αN of A ∪ top (1−α)N of B| = N\n→ is the best α interior ?',
    C_FUSE, fs=7.6)
arrow(ax, (8.7, 2.32), (8.95, 2.32))

# ---- prediction -----------------------------------------------------------
box(ax, 0.3, 1.55, 2.65, 1.45,
    'statistical prediction\n\nRMS( (A+B)/2 ) / RMS(A)\n= sqrt((1+ρ)/2)\n\nρ=0 → −29.3 %\nρ=0.9 → −2.5 %',
    C_FUSE, fs=7.4)
arrow(ax, (2.95, 2.27), (3.3, 2.32))
arrow(ax, (5.55, 3.2), (3.0, 2.6), color='0.55', ls='--')

ax.text(0.3, 1.0,
        'Result: fusion does not raise coverage at a matched pixel budget (except silhouettes), '
        'but it does reduce localisation RMS, and the reduction\nfollows sqrt((1+ρ)/2).  '
        'Cloud-normal (cldn) is the most complementary channel to the image channels (ρ ≈ 0 or negative).',
        fontsize=8.2, color='0.25', va='bottom')

plt.savefig('idea-stage/figures/e56_pipeline.png', dpi=150, bbox_inches='tight',
            facecolor='white')
print('saved idea-stage/figures/e56_pipeline.png')
