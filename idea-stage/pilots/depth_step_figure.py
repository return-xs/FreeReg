"""Diagnostic figure for depth-step weighting (corrected).

Left: at the ground-truth pose, the depth-dependent bias dominates the
dispersion after removing each pair's global scale (KITTI, Odometry).
Right: scene-disjoint OOF far result: fixed 0.5 vs a global constant vs three
depth-quantile bins.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'idea-stage/figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams['font.sans-serif'] = ['Noto Serif CJK SC', 'AR PL UMing CN']
plt.rcParams['axes.unicode_minus'] = False


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    x = [7.5, 15, 30, 60]
    k_bias = [0.026, 0.003, -0.085, -0.285]
    k_mad = [0.013, 0.012, 0.040, 0.095]
    o_bias = [0.042, -0.001, -0.053, -0.176]
    o_mad = [0.014, 0.013, 0.022, 0.081]
    ax.plot(x, k_bias, 'o-', color='#DD8452', lw=2, label='KITTI 中心偏差')
    ax.plot(x, k_mad, 'o--', color='#DD8452', lw=1.5, alpha=0.7, label='KITTI 离散度 MAD')
    ax.plot(x, o_bias, 's-', color='#4C72B0', lw=2, label='Odometry 中心偏差')
    ax.plot(x, o_mad, 's--', color='#4C72B0', lw=1.5, alpha=0.7, label='Odometry 离散度 MAD')
    ax.axhline(0, color='#888888', lw=0.8)
    ax.set_xlabel('渲染深度 z（米）')
    ax.set_ylabel('去全局尺度后的对数残差')
    ax.set_title('真实位姿下：远处偏差远大于离散度')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc='lower left')

    ax = axes[1]
    names = ['固定 0.5', '全局常数', '3 个深度档']
    nets = [0, 3, -9]
    colors = ['#888888', '#55A868', '#C44E52']
    bars = ax.bar(range(3), nets, color=colors, width=0.55)
    for i, (b, v) in enumerate(zip(bars, nets)):
        ax.text(i, v + (0.4 if v >= 0 else -0.9), f'{v:+d}', ha='center', fontsize=10)
    ax.axhline(0, color='#333333', lw=0.9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    ax.set_ylabel('相对固定权重的折外净成功数')
    ax.set_title('远景 694 对：按深度分档没有额外信息')
    ax.set_ylim(-11, 5)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / 'depth_step_weight_20261203.png', dpi=200, bbox_inches='tight')
    print(OUT / 'depth_step_weight_20261203.png')


if __name__ == '__main__':
    main()
