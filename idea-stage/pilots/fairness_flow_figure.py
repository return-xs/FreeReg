"""Fairness decomposition flow figure (PNG).

A: original FreeReg (Zoe, no pruning, original solver/eval)
B: DA3 + strict target + tau=0.3 pruning, original solver/eval
C: current FreeReg variant (DA3 + strict + pruning + weighted RANSAC/refine/det fix,
   benchmark evaluation, seed 0 only)
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'idea-stage/figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams['font.sans-serif'] = ['Noto Serif CJK SC', 'AR PL UMing CN']
plt.rcParams['axes.unicode_minus'] = False

COL = {'A': '#4C72B0', 'B': '#DD8452', 'C': '#55A868'}


def box(ax, x, y, w, h, text, size=9):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                       boxstyle='round,pad=0.012,rounding_size=0.015',
                       linewidth=1.2, edgecolor='#333333', facecolor='#F4F4F4')
    ax.add_patch(p)
    ax.text(x, y, text, ha='center', va='center', fontsize=size, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=12, linewidth=1.1, color='#333333'))


def main():
    fig, ax = plt.subplots(figsize=(17, 9.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    y1, y2 = 0.84, 0.60
    box(ax, 0.08, y1, 0.105, 0.085, '源 RGB')
    box(ax, 0.25, y1, 0.155, 0.085, '深度骨干\nA: ZoeDepth\nB/C: DA3 米制')
    box(ax, 0.45, y1, 0.175, 0.085, '冻结特征\nSD+ControlNet(0/4/6)\n+ FCGF')
    box(ax, 0.65, y1, 0.175, 0.085, '逐对 PCA 128\n0.5/0.5 拼接')
    box(ax, 0.65, y2, 0.175, 0.085, '互选最近邻\n2D-2D 边')
    box(ax, 0.45, y2, 0.155, 0.085, '剪枝\nA: 不剪\nB/C: τ=0.3')
    box(ax, 0.25, y2, 0.175, 0.085, '位姿求解\nA/B: 原 ransacor\nC: 加权 RANSAC\n+10→5 精修 + det 修正')
    box(ax, 0.07, y2, 0.13, 0.085, '评测\nA/B: 原 gen_eval\nC: benchmark\n固定 pair 清单')
    # target cloud branch
    box(ax, 0.45, 0.955, 0.14, 0.055, '目标点云\n(实测深度)', size=8)
    ax.annotate('', xy=(0.45, 0.885), xytext=(0.45, 0.927),
                arrowprops=dict(arrowstyle='-|>', lw=1.0, color='#777777'))

    arrow(ax, 0.135, y1, 0.172, y1)
    arrow(ax, 0.328, y1, 0.362, y1)
    arrow(ax, 0.538, y1, 0.562, y1)
    arrow(ax, 0.65, 0.797, 0.65, 0.643)
    arrow(ax, 0.562, y2, 0.528, y2)
    arrow(ax, 0.372, y2, 0.338, y2)
    arrow(ax, 0.162, y2, 0.135, y2)

    # variant cards
    cards = [
        ('A  原版 FreeReg', 'Zoe + 不剪枝 + 原求解/评测',
         'KITTI-DC: RR 71.9%, IR 0.607, RRE 4.93°, RTE 1.82 m'),
        ('B  DA3 + 剪枝 + 严格 I2P', '原求解器、原评测、无候选池',
         'KITTI: RR 315/342 = 92.1%, IR 0.793, IN 50.0, RRE 2.97°, RTE 1.43 m\n'
         'ScanNet: RR 4028/4660 = 86.4%, IR 0.856, RRE 3.80°, RTE 0.144 m'),
        ('C  当前 FreeReg 变体', 'DA3 + 剪枝 + 加权求解/精修 + benchmark 评测',
         'KITTI: RR 310/342 = 90.6%, IR 0.793, IN 50.0, RRE 2.72°, RTE 1.23 m\n'
         'ScanNet: RR 3946/4660 = 84.7%, IR 0.850, RRE 4.29°, RTE 0.156 m'),
    ]
    y = 0.40
    for name, sub, res in cards:
        key = name[0]
        ax.add_patch(FancyBboxPatch((0.035, y - 0.062), 0.93, 0.098,
                                    boxstyle='round,pad=0.01,rounding_size=0.012',
                                    linewidth=1.5, edgecolor=COL[key], facecolor='white'))
        ax.text(0.055, y + 0.018, name, fontsize=11, color=COL[key], weight='bold')
        ax.text(0.30, y + 0.018, sub, fontsize=9, color='#333333')
        ax.text(0.055, y - 0.018, res, fontsize=8.5, color='#222222', va='top', linespacing=1.25)
        y -= 0.135
    ax.text(0.035, 0.025, 'ScanNet 上 B 比 C 多 82 对，主要来自原求解器（共享 4632 对上 4027 对 3946）；'
                          '28 个无候选对 B 只成功 1 对。C 组为 4 个种子中的第 0 个，不使用候选池。',
            fontsize=8.5, color='#555555')
    fig.savefig(OUT / 'fairness_decomposition_20261203.png', dpi=200, bbox_inches='tight')
    print(OUT / 'fairness_decomposition_20261203.png')


if __name__ == '__main__':
    main()
