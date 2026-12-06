"""Draw the proposed pose-consensus flow (support as calibrated confidence).

Output: idea-stage/figures/pose_consensus_adaptive_20261206.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'pose_consensus_adaptive_20261206.png'
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'Droid Sans Fallback']
plt.rcParams['axes.unicode_minus'] = False

C_FROZEN = '#dbeafe'
C_BASE = '#fef3c7'
C_NEW = '#dcfce7'
C_EVID = '#f3e8ff'
C_OUT = '#ffedd5'
C_EDGE = '#334155'

fig, ax = plt.subplots(figsize=(18, 10))
ax.set_xlim(0, 18)
ax.set_ylim(0, 10)
ax.axis('off')


def box(x, y, w, h, text, fc, fs=9.2, bold=False, ec='#475569', ls='-', lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.10',
                                linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', color='#0f172a', linespacing=1.35)


def arrow(x1, y1, x2, y2, color=C_EDGE, lw=1.4, rad=0.0, ls='-'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=13, linewidth=lw, color=color,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}'))


ax.text(9, 9.55, '跨来源支持：从固定硬计数到尺度归一化显著性置信', ha='center', va='center',
        fontsize=17, fontweight='bold')
ax.text(9, 9.15, '训练-free；只改选择器的支持项，不换特征/匹配器/候选池',
        ha='center', va='center', fontsize=10.5, color='#475569')

# candidate pool
box(0.35, 6.75, 3.0, 1.55,
    '冻结候选池\n（约 24 个/对）\n\n每个候选：\nT / arm / seed\ns_norm / s_plain / n_inl',
    C_FROZEN, fs=8.8)

# current branch
box(0.35, 4.55, 3.0, 1.45,
    '现状（A）\n\nk = 1 + 其他来源数\n条件：rot < 5°\n且 ||t_i-t_j|| < 0.10 m\nscore -= 0.02·log(1+k)',
    C_BASE, fs=8.4)
arrow(1.85, 6.75, 1.85, 6.00)

# proposed path
box(4.15, 6.95, 3.15, 1.35,
    '① 位姿距离归一化\n\nτ_t = α · s\ns = 源深度中位值 / 目标范围\nτ_r = 5° 或 FOV 角分辨率',
    C_NEW, fs=8.6)
box(8.05, 6.95, 3.15, 1.35,
    '② 来源级软支持\n\n每个来源只投一票：\nA_i = 1 + Σ_g max_j w_ij\nw_ij = exp(−d_ij²/2)',
    C_NEW, fs=8.6)
box(11.95, 6.95, 3.15, 1.35,
    '③ 显著性零分布\n\n固定位姿、置换来源标签\n或随机位姿采样\n得 p_i / NFA_i',
    C_EVID, fs=8.6)
box(11.95, 4.85, 3.15, 1.35,
    '④ 置信\n\nc_i = −log p_i\n（或 −log NFA_i）\n不是直接加进 rank',
    C_EVID, fs=8.6)
box(8.05, 4.85, 3.15, 1.35,
    '⑤ 置信头（不换 top-1）\n\n原混合分数继续排序\nc_top 低于阈值：\n标记低置信/弃配/回退',
    C_NEW, fs=8.6)
box(4.15, 4.85, 3.15, 1.35,
    '⑥ 输出\n\n原 top-1 + 置信\n低置信：弃配/回退\n不改排序结果',
    C_OUT, fs=9.0, bold=True)

arrow(3.35, 7.55, 4.15, 7.55)
arrow(7.30, 7.62, 8.05, 7.62)
arrow(11.20, 7.62, 11.95, 7.62)
arrow(13.52, 6.95, 13.52, 6.20)
arrow(11.95, 5.52, 11.20, 5.52)
arrow(8.05, 5.52, 7.30, 5.52)

# gate feedback to output
arrow(8.05, 5.20, 7.30, 5.20, color='#64748b', ls='--', lw=1.0)
ax.text(7.45, 4.95, '只加置信，不改 top-1', fontsize=7.6, color='#64748b', ha='left')

# bottom formula/context
box(0.35, 1.15, 5.45, 2.95,
    '为什么不能只改阈值\n\n'
    '• 固定 0.10 m 在 KITTI 正确候选覆盖 23.7%，\n'
    '  尺度归一化硬阈值 64.8%，软核 82.2%\n'
    '• 支持 AUC：固定 0.578/0.843/0.863\n'
    '  （KITTI/ScanNet/3DMatch），软核 0.828/0.948/0.949\n'
    '• 但 support_w 0→3，选择器成功数不变；\n'
    '  权重 10 反而掉点\n'
    '→ 支持有信息，但当前作为 0.02 的加性项用错了',
    C_BASE, fs=7.8)
box(6.15, 1.15, 5.45, 2.95,
    '显著性怎么算（无训练）\n\n'
    '• 观测支持：A_i = 1 + Σ_g max_j w_ij\n'
    '• 零分布：固定候选位姿，置换来源标签 B 次；\n'
    '  或按场景范围采样随机位姿\n'
    '• p_i = (1 + #{A_null ≥ A_i}) / (B + 1)\n'
    '• NFA_i = N_tests · p_i；NFA ≤ 1 才算显著\n'
    '• 置信 c_i 只用于门控/失败检测，不直接排序',
    C_EVID, fs=7.8)
box(11.95, 1.15, 5.7, 2.95,
    '实验臂\n\n'
    'A 现状：固定 5°/0.10m 硬计数\n'
    'B 只换尺度归一化硬阈值（同 0.02）\n'
    'C 尺度归一化软核（同 0.02）\n'
    'D 软核 + 来源置换显著性置信\n'
    'E 软核 + 解析 NFA 置信\n\n'
    '主指标：置信 AUC、风险-覆盖率、80% 覆盖率准确率；\n'
    'RR 只要求不降；辅助：ECE/校准、单对耗时',
    C_NEW, fs=7.8)

# legend
handles = [
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_FROZEN, edgecolor='#475569', label='冻结输入'),
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_BASE, edgecolor='#475569', label='现状/对照'),
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_NEW, edgecolor='#475569', label='新打分/门控'),
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_EVID, edgecolor='#475569', label='显著性/置信'),
    FancyBboxPatch((0, 0), 0.01, 0.01, facecolor=C_OUT, edgecolor='#475569', label='输出'),
]
ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.02, 0.02), ncol=5,
          fontsize=7.8, frameon=False)

fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig(OUT, dpi=220, bbox_inches=None, facecolor='white')
print(OUT)
