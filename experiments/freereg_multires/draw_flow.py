"""画多分辨率源侧几何描述子的实际推理流程图。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = Path(__file__).resolve().parents[2] / 'idea-stage' / 'figures' / 'multires_desc_20261205.png'


def box(ax, x, y, w, h, text, fc='#eef3fb', ec='#3b5b8c', fs=8.0, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.009,rounding_size=0.014',
                                fc=fc, ec=ec, lw=1.0, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            linespacing=1.25)


def arrow(ax, p0, p1, color='#444444'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9,
                                 color=color, lw=1.0, shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(15.2, 7.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.5, 0.98, '多分辨率源侧几何描述子：只改描述子分辨率，不改坐标/剪枝/求解器',
            ha='center', va='top', fontsize=13, weight='bold')
    ax.text(0.5, 0.945, '无训练；真值只在独立评分进程读取；源三维坐标不随 ζ 改写',
            ha='center', va='top', fontsize=8.6, color='#555555')

    # 源侧
    ax.text(0.20, 0.885, '源侧（唯一改动处）', ha='center', fontsize=9.4,
            weight='bold', color='#7a3f00')
    box(ax, 0.03, 0.72, 0.16, 0.09, '缓存 DA3 深度 z(u)', fc='#fdf3e7', ec='#a86b2d')
    box(ax, 0.03, 0.57, 0.16, 0.09, '原 proj_depth 过滤\n→ 完整源点云', fc='#fdf3e7', ec='#a86b2d')
    box(ax, 0.03, 0.40, 0.16, 0.10, '多分辨率冻结 FCGF\nv/ζ, ζ=(1.0,0.8,1.25)', fc='#fff4e0', ec='#b26b1e')
    box(ax, 0.03, 0.24, 0.16, 0.10, '回填到同一批\nrgb_kpts_uv / xyz', fc='#fff4e0', ec='#b26b1e')
    arrow(ax, (0.11, 0.72), (0.11, 0.66))
    arrow(ax, (0.11, 0.57), (0.11, 0.50))
    arrow(ax, (0.11, 0.40), (0.11, 0.34))

    # 目标侧
    ax.text(0.20, 0.205, '目标侧：完全不动', ha='center', fontsize=9.0,
            weight='bold', color='#3d7a45')
    box(ax, 0.03, 0.06, 0.16, 0.10, '目标深度 → 原过滤\n→ 原体素 FCGF → 回填', fc='#eaf6ec', ec='#3d7a45')

    # 特征
    box(ax, 0.25, 0.55, 0.18, 0.20,
        '源节点 i 的三档特征\nF(i,k) = [0.5·归一化扩散_i,\n0.5·归一化 FCGF_{i,k}]',
        fc='#eef3fb', fs=7.8)
    box(ax, 0.25, 0.14, 0.18, 0.14,
        '目标节点 j 特征\nF(j) = [0.5·扩散_j,\n0.5·FCGF_j]', fc='#eaf6ec', fs=7.8)
    arrow(ax, (0.19, 0.29), (0.25, 0.62), color='#a05a12')
    arrow(ax, (0.19, 0.11), (0.25, 0.20), color='#3d7a45')

    # 匹配
    box(ax, 0.48, 0.52, 0.20, 0.18,
        '距离表\nD(i,j)=min_k ||F(i,k)-F(j)||²\n→ 双向互选', fc='#f2eefb', ec='#6b4f9e')
    arrow(ax, (0.43, 0.65), (0.48, 0.61))
    arrow(ax, (0.43, 0.21), (0.48, 0.54))

    # 对照
    ax.text(0.72, 0.885, '对照臂（同最终求解器）', ha='center', fontsize=9.2,
            weight='bold', color='#2f4f7f')
    box(ax, 0.72, 0.72, 0.24, 0.09, 'orig：原缓存描述子 + 原匹配', fc='#eef3fb')
    box(ax, 0.72, 0.60, 0.24, 0.09, 'fix100/080/125：固定单档', fc='#eef3fb')
    box(ax, 0.72, 0.48, 0.24, 0.09, 'randres：每点随机选一档真实描述子', fc='#eef3fb')
    box(ax, 0.72, 0.36, 0.24, 0.09, 'union：各档互选后去重合并', fc='#eef3fb')
    box(ax, 0.72, 0.24, 0.24, 0.09, 'B*：开发集选出的最佳固定档位', fc='#eef3fb')

    # 求解与保存
    box(ax, 0.48, 0.24, 0.20, 0.14, '原 τ=0.3 剪枝\n原带尺度 3D-3D\n（PnP 为辅）', fc='#eef3fb')
    arrow(ax, (0.58, 0.52), (0.58, 0.38))
    box(ax, 0.48, 0.045, 0.20, 0.13, '保存各阶段边、top-1、\nk*、失败状态', fc='#f4f4f4', ec='#777777')
    arrow(ax, (0.58, 0.24), (0.58, 0.175))
    box(ax, 0.72, 0.045, 0.24, 0.13, '另起进程评分\nIR/IN/FMR/RR/RRE/RTE\n+ top-1 正确率', fc='#f4f4f4', ec='#777777')
    arrow(ax, (0.68, 0.11), (0.72, 0.11))

    ax.text(0.03, 0.015, '第一轮不做的：用 k* 改写源三维坐标、改融合权重、改剪枝/求解器、训练。',
            fontsize=7.8, color='#777777')
    fig.savefig(OUT, dpi=180, bbox_inches='tight', facecolor='white')
    print(OUT)


if __name__ == '__main__':
    main()
