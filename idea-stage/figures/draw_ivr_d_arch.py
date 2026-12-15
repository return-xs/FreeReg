"""Architecture diagram for IVR-D (depth-lifted token attention, training-free).

Draws the actual data flow and the three attention/gating modules so the design
is a concrete network, not a slogan.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15, 8.6))
ax.set_xlim(0, 15)
ax.set_ylim(0, 8.6)
ax.axis('off')

C_IMG = '#dbeafe'
C_CLOUD = '#fde68a'
C_ATT = '#e9d5ff'
C_GEOM = '#dcfce7'
C_GATE = '#fee2e2'


def box(x, y, w, h, text, color, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                                fc=color, ec='#334155', lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')


def arrow(x1, y1, x2, y2, text='', color='#334155', style='-|>'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, lw=1.3, color=color,
                                 shrinkA=2, shrinkB=2))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, fontsize=7.5,
                ha='center', color='#0f172a')


# ---------------- inputs
box(0.3, 6.6, 2.2, 1.1, 'RGB image $I$', C_IMG)
box(0.3, 5.0, 2.2, 1.1, 'Monocular depth $D$\n(Zoe, scale $s$ unknown)', C_IMG)
box(0.3, 2.6, 2.2, 1.1, 'Point cloud $P$\n(no colour, metric)', C_CLOUD)
box(0.3, 1.1, 2.2, 1.0, 'Gravity prior\n(largest plane normal)', C_GEOM)

# ---------------- image branch
box(3.0, 6.4, 2.6, 1.2, 'Reference selection\nSAM3 masks + edges +\nline junctions -> tokens', C_IMG)
box(3.0, 3.9, 2.6, 1.2, 'Lift tokens to 3D\n$X_I = s\\,D(u,v)K^{-1}[u,v,1]$\n(scale $s$ unknown)', C_IMG)
box(3.0, 2.5, 2.6, 0.9, 'Image token set\n$T_I=\\{(X_I,F_I,G_I,\\tau_I,n_I)\\}$', C_IMG)

# ---------------- cloud branch
box(3.0, 4.95, 2.6, 0.0 + 0.0, '', C_CLOUD)  # placeholder removed below
ax.add_patch(FancyBboxPatch((3.0, 5.0), 2.6, 1.2, boxstyle='round,pad=0.08',
                            fc=C_CLOUD, ec='#334155', lw=1.2))
ax.text(4.3, 5.6, 'Render at hypothesis $(R,t)$\ngreyscale + metric depth\n(z-buffer)', ha='center',
        va='center', fontsize=9)
box(3.0, 6.4 - 0.0, 0.0, 0.0, '', C_CLOUD)  # no-op
ax.add_patch(FancyBboxPatch((6.2, 5.0), 2.4, 1.2, boxstyle='round,pad=0.08',
                            fc=C_CLOUD, ec='#334155', lw=1.2))
ax.text(7.4, 5.6, 'Cloud token set\n$T_P=\\{(X_P,F_P,G_P,\\tau_P,n_P)\\}$', ha='center',
        va='center', fontsize=9)

# ---------------- frozen features
box(6.2, 6.6, 2.4, 1.0, 'Frozen ControlNet\n(img branch, t=150,\nlayers 2/4/6)', C_ATT)
box(6.2, 3.9, 2.4, 0.9, 'Frozen depth encoder\n(same ControlNet on $D$)', C_ATT)

# ---------------- attention modules
box(9.2, 6.3, 3.0, 1.4,
    'M1  Intra-view self-attention\n'
    '$A=\\mathrm{softmax}(F F^T/\\tau)$\n'
    '$F \\leftarrow F + AF$  (fixed, no params)', C_ATT)
box(9.2, 4.3, 3.0, 1.6,
    'M2  Depth-structure gate\n'
    '$g_{ij}=\\exp(-\\|\\sigma_I(i)-\\sigma_R(j)\\|^2/\\sigma^2)$\n'
    'local depth patch + normal\n(monocular vs rendered metric)', C_GATE)
box(9.2, 2.5, 3.0, 1.5,
    'M3  Cross-view attention\n'
    '$S_{ij}=\\langle F_i,F_j\\rangle+\\lambda\\langle G_i,G_j\\rangle$\n'
    '$+\\mu\\,\\mathbf{1}[\\tau_i=\\tau_j]-\\nu\\,\\mathbf{1}[\\|sX_i-X_j\\|>\\delta]$\n'
    '$\\alpha=\\mathrm{softmax}(S/\\tau)\\;g_{ij}$', C_ATT)

# ---------------- pose
box(12.6, 4.4, 2.1, 1.6,
    'Robust similarity\nRANSAC\n$(s,R,t)$\nUmeyama + PnP', C_GEOM)
box(12.6, 2.4, 2.1, 1.5,
    'M4  Convergence gate\ninliers / ratio /\nreprojection improves /\nsecond solution rejected', C_GATE)
box(12.6, 0.9, 2.1, 1.0, 'accept pose\nor abstain', C_GATE, bold=True)

# ---------------- arrows
arrow(2.5, 7.15, 3.0, 7.0)
arrow(2.5, 5.55, 3.0, 5.0)
arrow(2.5, 3.15, 3.0, 3.2)
arrow(2.5, 1.6, 5.6, 4.95, 'yaw grid')
arrow(5.6, 6.9, 6.2, 6.9)
arrow(5.6, 4.5, 6.2, 4.4)
arrow(7.4, 6.6, 9.2, 7.0)
arrow(8.6, 5.6, 9.2, 5.4)
arrow(10.7, 6.3, 10.7, 5.9)
arrow(10.7, 4.3, 10.7, 4.0)
arrow(12.2, 3.3, 12.6, 4.8, 'matches')
arrow(13.7, 4.4, 13.7, 3.9, 'pose')
arrow(13.7, 2.4, 13.7, 1.9)
arrow(12.6, 1.4, 5.6, 5.3, 're-render, $\\delta$ shrinks (x2)', color='#b91c1c')

ax.text(0.3, 8.2, 'IVR-D: training-free depth-lifted token attention for image-to-point-cloud registration',
        fontsize=13, fontweight='bold')
ax.text(0.3, 0.15,
        'All projections are identity / frozen; only $\\tau,\\sigma,\\lambda,\\mu,\\nu,\\delta$ are hyper-parameters. '
        'No task training, no generated RGB, no learned fusion.',
        fontsize=8.5, color='#334155')
plt.tight_layout()
plt.savefig('idea-stage/figures/ivr_d_arch_20261207.png', dpi=170,
            bbox_inches='tight')
print('saved')
