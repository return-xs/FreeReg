"""Draw the complete inference architecture of the hybrid-weight selector.

Output: idea-stage/figures/hybrid_weight_arch_20261205.png
All numbers/labels follow freereg_hybrid_weight/{hybrid.py,README.md} and the
three-expert score dump; this is documentation, not a new experiment.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'hybrid_weight_arch_20261205.png'
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'Droid Sans Fallback']
plt.rcParams['axes.unicode_minus'] = False

C_FROZEN = '#dbeafe'
C_BASE = '#fef3c7'
C_NEW = '#dcfce7'
C_EVID = '#f3e8ff'
C_OUT = '#ffedd5'
C_EDGE = '#334155'
C_MUTED = '#475569'

fig, ax = plt.subplots(figsize=(22, 13))
ax.set_xlim(0, 22)
ax.set_ylim(0, 13)
ax.axis('off')


def box(x, y, w, h, text, fc, fs=9.0, bold=False, ec='#475569', lw=1.2, ls='-', va='center'):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.10',
                       linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va=va, fontsize=fs,
            fontweight='bold' if bold else 'normal', color='#0f172a', linespacing=1.35)


def arrow(x1, y1, x2, y2, ls='-', color=C_EDGE, lw=1.3, rad=0.0, style='-|>'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=12, linewidth=lw, color=color,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}'))


def section(x, y, w, h, title, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.15',
                                linewidth=1.2, edgecolor=color, facecolor='none',
                                linestyle=(0, (6, 4))))
    ax.text(x + 0.15, y + h - 0.20, title, ha='left', va='top',
            fontsize=10.5, fontweight='bold', color=color)


# ----------------------------------------------------------------------------
# Title
# ----------------------------------------------------------------------------
ax.text(11, 12.62, '混合权重三专家选择器：完整推理架构', ha='center', va='center',
        fontsize=18, fontweight='bold', color='#0f172a')
ax.text(11, 12.26,
        '输入：源 RGB + 目标点云；DA3 / SD / ControlNet / FCGF / RoMa / EfficientLoFTR 全部冻结；本模块只对候选位姿重新排序',
        ha='center', va='center', fontsize=10.5, color=C_MUTED)

section(0.20, 5.35, 21.60, 6.55, 'A. 冻结特征、匹配与候选生成（没有训练，也没有新网络）', '#1d4ed8')
section(0.20, 0.95, 21.60, 4.22, 'B. 混合权重选择器（本项目新增的只有这一块）', '#15803d')

# ----------------------------------------------------------------------------
# A1. source / target frozen branches
# ----------------------------------------------------------------------------
# source lane
box(0.40, 10.70, 1.50, 0.55, '源 RGB', C_FROZEN, bold=True)
box(2.10, 10.70, 1.55, 0.55, 'DA3\n米制深度 z_src', C_FROZEN)
box(3.85, 10.70, 1.95, 0.55, '源伪点云\n关键点 (u,v,XYZ)', C_FROZEN)
box(6.00, 10.70, 1.55, 0.55, 'FCGF(源深度)\nF_rgb_gf', C_FROZEN, fs=8.6)

arrow(1.90, 10.975, 2.10, 10.975)
arrow(3.65, 10.975, 3.85, 10.975)
arrow(5.80, 10.975, 6.00, 10.975)

box(2.10, 9.78, 2.05, 0.62, 'SD U-Net\nRGB 特征 层 0/4/6', C_FROZEN, fs=8.8)
box(4.35, 9.78, 1.55, 0.62, 'F_rgb_df\n(逐像素)', C_FROZEN, fs=8.8)
arrow(1.15, 10.70, 3.10, 10.40, rad=-0.15)
arrow(4.15, 10.09, 4.35, 10.09)

# target lane
box(0.40, 8.60, 1.55, 0.62, '目标点云\n(实测深度)', C_FROZEN, bold=True)
box(2.15, 8.60, 1.55, 0.62, '深度条件图\n(归一化/取反)', C_FROZEN, fs=8.6)
box(3.90, 8.60, 1.95, 0.62, 'ControlNet\n深度特征 层 0/4/6', C_FROZEN, fs=8.8)
box(6.05, 8.60, 1.50, 0.62, 'F_dpt_df\n(逐像素)', C_FROZEN, fs=8.8)
arrow(1.95, 8.91, 2.15, 8.91)
arrow(3.70, 8.91, 3.90, 8.91)
arrow(5.85, 8.91, 6.05, 8.91)

box(0.40, 7.62, 1.55, 0.58, 'FCGF(目标深度)\nF_dpt_gf', C_FROZEN, fs=8.5)
arrow(1.18, 8.60, 1.18, 8.20)

# ----------------------------------------------------------------------------
# A2. FreeReg main match + matcher bypass
# ----------------------------------------------------------------------------
box(0.40, 6.65, 7.20, 0.82,
    'FreeReg 主干匹配（冻结）\n'
    'F_rgb_df ↔ F_dpt_df，F_rgb_gf ↔ F_dpt_gf；各自逐对 PCA 128 + 0.5/0.5 拼接\n'
    '互选 NN → τ=0.3 尺度一致剪枝 → PnP/RANSAC 20→10→5',
    C_BASE, fs=8.1)
# feature bus: route all four feature blocks around the target row
ax.plot([7.75, 7.75], [10.975, 7.60], color='#64748b', lw=1.1)
for x, y in ((5.90, 10.09), (7.55, 10.975), (7.55, 8.91), (1.95, 7.91)):
    arrow(x, y, 7.75, y, color='#64748b', lw=1.0)
arrow(7.75, 7.60, 7.60, 7.60, color='#64748b', lw=1.1)
ax.text(7.83, 9.10, '特征总线', rotation=90, fontsize=7.2, color=C_MUTED,
        ha='left', va='center')

box(7.85, 7.02, 1.20, 0.55, 'fr\n候选', C_EVID, fs=8.8, bold=True)
box(7.85, 6.35, 1.20, 0.52, 'fr_tau0.2\n(同一互选边 τ=0.2)', C_EVID, fs=8.0)
arrow(7.60, 7.18, 7.85, 7.18)
arrow(7.60, 6.55, 7.85, 6.60)

# matcher bypass
box(0.40, 5.62, 2.55, 0.60, '目标深度渲染灰度\n+ 源 RGB', C_FROZEN, fs=8.4)
box(3.15, 5.62, 2.15, 0.60, '冻结 RoMa /\nEfficientLoFTR', C_FROZEN, fs=8.4)
box(5.50, 5.62, 3.05, 0.60, '2D-2D 对应 → 反投影\n加权 RANSAC/PnP', C_BASE, fs=8.4)
box(8.75, 5.62, 1.45, 0.60, 'roma / eloftr\nfuse_* 候选', C_EVID, fs=8.0)
arrow(2.95, 5.92, 3.15, 5.92)
arrow(5.30, 5.92, 5.50, 5.92)
arrow(8.55, 5.92, 8.75, 5.92)

# ----------------------------------------------------------------------------
# A3. candidate pool and per-candidate evidence
# ----------------------------------------------------------------------------
box(10.55, 8.45, 3.40, 2.75,
    '候选池（冻结，约 24 个/对）\n\n'
    'fr（τ=0.3 互选边）\n'
    'fr_tau0.2（τ=0.2）\n'
    'roma / eloftr（2D-2D 反投影）\n'
    'fuse_roma / fuse_eloftr\n'
    '（跨来源加权边）\n\n'
    '每个 arm 4 个 RANSAC 种子\n'
    '统一保存 T / arm / seed / src',
    C_EVID, fs=8.5)
arrow(9.05, 7.30, 10.55, 8.75, rad=-0.10, color='#64748b')
arrow(10.20, 5.92, 10.55, 8.20, rad=0.12, color='#64748b')

box(14.35, 8.45, 3.55, 2.75,
    '每个候选 T 的四类证据（冻结打分头）\n\n'
    '① 普通渲染 s_plain：目标点云 → 源相机 z-buffer；\n'
    '   2× 网格、4×4 块；每块 median|log(z_render/z_src)|；\n'
    '   保留最好 80% 块取均值\n'
    '② 尺度归一化渲染 s_norm：先估\n'
    '   median(z_src/z_render)，再按①打分；\n'
    '   同时得 disp / cov / tiles\n'
    '③ 稀疏内点 n_inl：统一并集边（fr+RoMa）\n'
    '   重投影误差 <5 px 的计数\n'
    '④ 跨来源支持 k（历史项）\n'
    '   2026-12-06 起不进入默认分数；\n'
    '   保留作诊断/置信头',
    C_EVID, fs=7.7)
arrow(13.95, 9.82, 14.35, 9.82)

# ----------------------------------------------------------------------------
# B. per-pair statistics and regime gate
# ----------------------------------------------------------------------------
box(0.40, 3.35, 3.55, 1.10,
    '每对统计（整对共享）\n'
    'log_depth = log(median z_src)\n'
    '取 s_norm 最小候选 i_n：\n'
    '  disp / cov / tiles / scale\n'
    '取 n_inl 最大候选 i_s：n_inl',
    C_NEW, fs=8.2)
box(4.25, 3.62, 3.15, 0.75, 'regime 门控\nlog_depth < 1.2 ?', C_NEW, fs=9.0, bold=True)
arrow(3.95, 4.10, 4.25, 4.00)

# arrows from evidence down to statistics/regime
ax.plot([16.10, 16.10, 15.55], [8.45, 4.95, 4.95], color='#64748b', lw=1.0)
ax.text(15.20, 5.05, '每候选证据\n（s_plain / s_norm / n_inl / k）', fontsize=8.2,
        color=C_MUTED, ha='left', va='center')
arrow(15.55, 4.95, 3.95, 4.10, rad=0.10, color='#64748b', lw=1.0)
arrow(15.55, 4.95, 5.60, 4.37, rad=-0.10, color='#64748b', lw=1.0)

# near branch
box(4.25, 2.35, 4.15, 0.95,
    '近景（<1.2）\n'
    'score = 0.7·rank(s_norm)\n'
    '      + 0.3·rank(s_plain)\n'
    '取最小',
    C_BASE, fs=8.8)
arrow(5.80, 3.62, 5.80, 3.30, style='-|>')

# far branch
box(8.70, 2.15, 4.35, 1.35,
    '远景（≥1.2）\n'
    'σ²_render = [disp²/tiles + (1.0·|log scale|)²]\n'
    '           × (1 + 2.0·max(0, 0.5−cov)) + 0.05\n'
    'σ²_sparse = 1/(n_inl+1) + 0.05\n'
    '无效渲染（tiles<4 或 s_norm≥10）→ σ²_render=1e6',
    C_BASE, fs=7.6)
arrow(7.40, 3.62, 8.70, 3.30, rad=0.08)

# weight estimation
box(13.30, 2.15, 3.35, 1.35,
    '逆方差权重（整对共享）\n'
    'w_n ∝ 1/σ²_render\n'
    'w_s ∝ 1/σ²_sparse\n'
    '归一化 w_n + w_s = 1\n'
    '不是逐候选调权',
    C_NEW, fs=8.2)
arrow(13.05, 2.82, 13.30, 2.82)

# score / pick
box(16.95, 2.15, 4.55, 1.35,
    'score = w_n·rank(s_norm)\n'
    '      + w_s·rank(−n_inl)\n'
    '      （默认不含跨来源支持）\n'
    '取最小；同分：n_inl 多者优先\n'
    '（候选序号更小）',
    C_NEW, fs=8.3)
arrow(16.65, 2.82, 16.95, 2.82)
ax.plot([8.40, 8.40, 16.95], [2.35, 1.98, 1.98], color='#64748b', lw=1.1)
arrow(16.95, 1.98, 16.95, 2.15, color='#64748b', lw=1.1)

# output
box(16.95, 1.05, 4.55, 0.80,
    '输出位姿 T（源 → 目标）\n'
    '保存 picks：arm / seed / 候选序号\n'
    '独立复核：IR / IN / FMR / RR / RRE / RTE',
    C_OUT, fs=8.5, bold=True)
arrow(19.22, 2.15, 19.22, 1.85)

# footer
ax.text(0.45, 0.55,
        '冻结参数：depth_threshold=1.2；近景 0.7/0.3；support_w=0（2026-12-06 起无跨来源支持）；远景 c=1.0, d=2.0, ε=0.05。'
        '选择器不读 ok 标签，也没有可学习参数。\n'
        '留档结果：开发集 OOF 4524/4974（固定 4522）；KITTI-Odometry 305/324（固定 303）；'
        '3DMatch 1023/1209；只多 2 对，默认系统仍用固定三专家规则。',
        ha='left', va='center', fontsize=8.6, color=C_MUTED, linespacing=1.5)

# legend
handles = [
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_FROZEN, edgecolor='#475569', label='冻结预训练模块'),
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_BASE, edgecolor='#475569', label='FreeReg / 固定规则'),
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_EVID, edgecolor='#475569', label='候选与证据'),
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_NEW, edgecolor='#475569', label='混合权重选择器'),
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_OUT, edgecolor='#475569', label='输出 / 复核'),
]
ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(0.995, 0.02),
          ncol=2, fontsize=8.2, frameon=False)

fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig(OUT, dpi=220, bbox_inches=None, facecolor='white')
print(OUT)
