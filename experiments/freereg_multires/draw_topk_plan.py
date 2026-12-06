"""画 Top-K 候选 → 可解子集 → 多假设验证的完整推理流程图（设计稿）。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = Path(__file__).resolve().parents[2] / 'idea-stage' / 'figures' / 'topk_rankrobust_20261206.png'


def box(ax, x, y, w, h, text, fc='#eef3fb', ec='#3b5b8c', fs=7.6, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.008,rounding_size=0.012',
                                fc=fc, ec=ec, lw=1.0, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            linespacing=1.2)


def arrow(ax, p0, p1, color='#444444'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=8,
                                 color=color, lw=0.9, shrinkA=1, shrinkB=1))


def main():
    fig, ax = plt.subplots(figsize=(15.6, 9.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.5, 0.985, 'Top-K 候选 → 可解子集 → 多假设验证：完整推理链（设计稿，未实现）',
            ha='center', va='top', fontsize=13, weight='bold')
    ax.text(0.5, 0.952, '无训练；冻结扩散/FCGF；真值只在评分端；预算：外层 M 个假设 + 内层采样都计入',
            ha='center', va='top', fontsize=8.4, color='#555555')

    # ---------------- 上排：两侧完整特征 ----------------
    ax.text(0.13, 0.905, '源侧', ha='center', fontsize=9.0, weight='bold', color='#a86b2d')
    box(ax, 0.02, 0.80, 0.11, 0.075, '源 RGB', fc='#fdf3e7', ec='#a86b2d')
    box(ax, 0.02, 0.69, 0.11, 0.075, '冻结扩散\n多层级特征', fc='#eef3fb')
    box(ax, 0.02, 0.56, 0.11, 0.075, 'DA3 预测深度', fc='#fdf3e7', ec='#a86b2d')
    box(ax, 0.02, 0.45, 0.11, 0.075, '源点云 →\n冻结 FCGF', fc='#eef3fb')
    arrow(ax, (0.075, 0.80), (0.075, 0.765))
    arrow(ax, (0.075, 0.56), (0.075, 0.525))

    ax.text(0.30, 0.905, '目标侧', ha='center', fontsize=9.0, weight='bold', color='#3d7a45')
    box(ax, 0.17, 0.80, 0.11, 0.075, '目标原生深度 /\n实测点云', fc='#eaf6ec', ec='#3d7a45')
    box(ax, 0.17, 0.69, 0.11, 0.075, '目标点云 →\n冻结 FCGF', fc='#eef3fb')
    arrow(ax, (0.225, 0.80), (0.225, 0.765))

    box(ax, 0.02, 0.32, 0.26, 0.075, '逐对 PCA + 0.5/0.5 各自归一化后拼接（原融合）', fc='#f4f4f4', ec='#777777')
    arrow(ax, (0.075, 0.69), (0.075, 0.395))
    arrow(ax, (0.075, 0.45), (0.075, 0.395))
    arrow(ax, (0.225, 0.69), (0.225, 0.395))

    # ---------------- 候选生成 ----------------
    box(ax, 0.32, 0.60, 0.16, 0.12,
        '候选生成（主）\n每个源点自己的 top-K\n单向并集；目标可重复\n并列/编号规则固定', fc='#fff4e0', ec='#b26b1e')
    box(ax, 0.32, 0.45, 0.16, 0.10,
        '对照：双向交集\n（源在目标 top-K 且反之）', fc='#fff4e0', ec='#b26b1e')
    arrow(ax, (0.28, 0.36), (0.32, 0.62))
    arrow(ax, (0.28, 0.36), (0.32, 0.50))

    # ---------------- 子集采样 ----------------
    box(ax, 0.52, 0.60, 0.17, 0.12,
        '子集采样 4 条边\n不同源/不同目标\n≥2 个图像网格\n名次加权 + 固定种子\n退化判据拒绝', fc='#f2eefb', ec='#6b4f9e')
    arrow(ax, (0.48, 0.66), (0.52, 0.66))
    box(ax, 0.52, 0.44, 0.17, 0.10,
        '外层 M 个假设\n（M=64 探索，确认预算后冻结）\n内层采样也计入', fc='#f2eefb', ec='#6b4f9e')
    arrow(ax, (0.605, 0.60), (0.605, 0.54))

    # ---------------- 求解 ----------------
    box(ax, 0.73, 0.60, 0.24, 0.12,
        '主求解：3D-3D Umeyama\n不估尺度；源点用原预测深度坐标\nPnP 为辅助；坐标源→目标', fc='#eef3fb')
    arrow(ax, (0.69, 0.66), (0.73, 0.66))

    # ---------------- 验证 ----------------
    box(ax, 0.73, 0.36, 0.24, 0.18,
        '验证（生成前固定空间分组，留出区域）\n① 二维重投影 5/10/20 px（留出区域）\n'
        '② 深度一致性（可见性/遮挡/分母先写定）\n③ 覆盖/分散（约束充分性，非正确性证明）\n'
        '④ 跨源支持：可选对照，去重限票', fc='#fff4e0', ec='#b26b1e')
    arrow(ax, (0.85, 0.60), (0.85, 0.54))
    box(ax, 0.73, 0.23, 0.24, 0.09,
        '负对照：35→36 错误低残差位姿\n（真值/原三维/错误 PnP 重投影 70.49/28.87/13.05 px）',
        fc='#f4f4f4', ec='#777777', fs=7.0)
    arrow(ax, (0.85, 0.36), (0.85, 0.32))

    # ---------------- 选择/精修/回退 ----------------
    box(ax, 0.52, 0.22, 0.17, 0.10,
        '预声明规则选最优\n精修后重新检查', fc='#eef3fb')
    arrow(ax, (0.73, 0.44), (0.69, 0.27))
    box(ax, 0.52, 0.08, 0.17, 0.09,
        '证据不足/冲突\n→ 原基线始终参与\n（top-1 互选 + 原 3D-3D）', fc='#f4f4f4', ec='#777777', fs=7.2)
    arrow(ax, (0.605, 0.22), (0.605, 0.17))

    # ---------------- 输出 ----------------
    box(ax, 0.73, 0.06, 0.24, 0.10,
        '位姿 T 或失败\n保存候选/假设/分数/耗时\n→ 新进程独立评分', fc='#f4f4f4', ec='#777777')
    arrow(ax, (0.69, 0.13), (0.73, 0.11))

    # ---------------- 研究问题 ----------------
    ax.text(0.02, 0.18, 'M0 前置证伪（先于实现）：\n'
            '生成：固定预算下是否存在源/目标不重复、\n'
            '      ≥2 网格、非退化的全真 4 点子集？\n'
            '选择：正确位姿生成后能否被选中？\n'
            '误接受：没有正确候选时是否仍接受？\n'
            '门槛：全真帧对 ≥30%、真阳性 ≥80%、\n'
            '      假边误接受 ≤10%。', fontsize=7.6, va='top')
    fig.savefig(OUT, dpi=180, bbox_inches='tight', facecolor='white')
    print(OUT)


if __name__ == '__main__':
    main()
