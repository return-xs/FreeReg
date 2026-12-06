"""画逐阶段诊断的实际流程图。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = Path(__file__).resolve().parents[2] / 'idea-stage' / 'figures' / 'loststage_diag_20261205.png'


def box(ax, x, y, w, h, text, fc='#eef3fb', ec='#3b5b8c', fs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.009,rounding_size=0.014',
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            linespacing=1.25)


def arrow(ax, p0, p1, color='#444444'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9,
                                 color=color, lw=1.0, shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(14.6, 7.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.5, 0.975, '逐阶段诊断：正确目标在池/排名/互选/剪枝的哪一步消失',
            ha='center', va='top', fontsize=13, weight='bold')
    ax.text(0.5, 0.94, '真值只用于给源点标“哪些目标算正确”，不进入匹配、互选或求解；不训练',
            ha='center', va='top', fontsize=8.4, color='#555555')

    # 输入
    box(ax, 0.02, 0.66, 0.17, 0.11, '源关键点 i\n（评测深度有效）', fc='#fdf3e7', ec='#a86b2d')
    box(ax, 0.02, 0.48, 0.17, 0.11, '目标池 j\n（原 match_mask）', fc='#eaf6ec', ec='#3d7a45')
    box(ax, 0.02, 0.30, 0.17, 0.11, '正确标签 C_i\n真值变换 + 评测深度', fc='#f4f4f4', ec='#777777')
    arrow(ax, (0.19, 0.71), (0.26, 0.72))
    arrow(ax, (0.19, 0.53), (0.26, 0.60))
    arrow(ax, (0.19, 0.35), (0.26, 0.40))

    # 臂
    box(ax, 0.26, 0.78, 0.20, 0.10, 'orig：原缓存描述子', fc='#eef3fb')
    box(ax, 0.26, 0.62, 0.20, 0.10, 'multi：三档几何描述子\nD(i,j)=min_k d(i,k,j)', fc='#fff4e0', ec='#b26b1e')
    arrow(ax, (0.36, 0.78), (0.48, 0.76))
    arrow(ax, (0.36, 0.62), (0.48, 0.64))

    # 四个阶段
    y = 0.66
    box(ax, 0.48, y + 0.12, 0.18, 0.10, '① 池\n|C_i| > 0 ?', fc='#f2eefb', ec='#6b4f9e')
    box(ax, 0.48, y, 0.18, 0.10, '② 排名\n最近正确目标的 rank', fc='#f2eefb', ec='#6b4f9e')
    box(ax, 0.48, y - 0.12, 0.18, 0.10, '③ 互选\n正向/反向都命中', fc='#f2eefb', ec='#6b4f9e')
    box(ax, 0.48, y - 0.24, 0.18, 0.10, '④ 剪枝\nτ=0.3 是否保留', fc='#f2eefb', ec='#6b4f9e')
    arrow(ax, (0.57, 0.78), (0.57, 0.76))
    arrow(ax, (0.57, 0.66), (0.57, 0.64))
    arrow(ax, (0.57, 0.54), (0.57, 0.52))
    arrow(ax, (0.57, 0.42), (0.57, 0.40))

    # 输出
    box(ax, 0.72, 0.50, 0.26, 0.20,
        '逐源点标记\n池 / rank / top1 / 互选 / 剪枝\n→ 逐对 npz', fc='#eef3fb')
    box(ax, 0.72, 0.24, 0.26, 0.18,
        '按库汇总\n各阶段保留率\n（宏平均）', fc='#f4f4f4', ec='#777777')
    arrow(ax, (0.66, 0.60), (0.72, 0.60))
    arrow(ax, (0.85, 0.50), (0.85, 0.42))

    ax.text(0.02, 0.08,
            '读法：池有正确但 top1 很低 → 瓶颈在描述子排序；top1 有但互选/剪枝掉 → 瓶颈在选择规则；\n'
            '池里没有 → 瓶颈在候选生成/目标表示。四段分开，才能决定下一步改哪一层。',
            fontsize=8.0, color='#333333', va='bottom')
    fig.savefig(OUT, dpi=180, bbox_inches='tight', facecolor='white')
    print(OUT)


if __name__ == '__main__':
    main()
