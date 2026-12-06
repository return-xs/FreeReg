"""画 Ex-Sim(3)-Reg 迁移小试的实际推理流程图（不是示意图）。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = Path(__file__).resolve().parents[2] / 'idea-stage' / 'figures' / 'exsim3_transfer_20261205.png'


def box(ax, x, y, w, h, text, fc='#eef3fb', ec='#3b5b8c', fs=7.9, lw=1.0, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.009,rounding_size=0.014',
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            linespacing=1.25)


def arrow(ax, p0, p1, color='#444444', lw=1.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(15.5, 8.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.5, 0.985, 'FreeReg：2D-3D 对应的两条路径（当前 3D-3D vs Ex-Sim(3)-Reg 迁移）',
            ha='center', va='top', fontsize=13, weight='bold')
    ax.text(0.5, 0.952, '无训练；推理只读缓存特征、源像素、DA3 抬升点与目标实测点；真值只在独立评分进程读取',
            ha='center', va='top', fontsize=8.6, color='#555555')

    # ---------------- 左：共享输入与匹配 ----------------
    ax.text(0.135, 0.905, '共享输入与冻结特征', ha='center', fontsize=9.2,
            weight='bold', color='#2f4f7f')
    box(ax, 0.03, 0.78, 0.20, 0.09, '源 RGB 640×480', fc='#fdf3e7', ec='#a86b2d')
    box(ax, 0.03, 0.66, 0.20, 0.09, 'DA3 单目深度 z(u)', fc='#fdf3e7', ec='#a86b2d')
    box(ax, 0.03, 0.52, 0.20, 0.09, '源像素 u_i 与抬升点 q_i', fc='#fdf3e7', ec='#a86b2d')
    box(ax, 0.03, 0.38, 0.20, 0.09, '目标原生深度 → 实测点 P_j', fc='#eaf6ec', ec='#3d7a45')
    box(ax, 0.29, 0.66, 0.17, 0.19,
        '冻结扩散特征\n(ControlNet/U-Net)\n+ 冻结 FCGF\n(两侧各一次)', fc='#eef3fb')
    box(ax, 0.29, 0.42, 0.17, 0.17,
        '逐对 PCA\n+ 0.5/0.5 加权拼接\n+ 双向互最近邻', fc='#eef3fb')
    box(ax, 0.29, 0.24, 0.17, 0.10, '原始互选边 (u_i, P_j, q_i)', fc='#f2eefb', ec='#6b4f9e')

    arrow(ax, (0.23, 0.82), (0.29, 0.76))
    arrow(ax, (0.23, 0.70), (0.29, 0.71))
    arrow(ax, (0.23, 0.56), (0.29, 0.56))
    arrow(ax, (0.23, 0.42), (0.29, 0.48))
    arrow(ax, (0.375, 0.66), (0.375, 0.59))
    arrow(ax, (0.375, 0.42), (0.375, 0.34))

    # ---------------- 中上：当前 FreeReg（横向三步） ----------------
    ax.text(0.70, 0.905, '当前 FreeReg（A/B 对照臂）', ha='center', fontsize=9.2,
            weight='bold', color='#2f4f7f')
    y0 = 0.70
    box(ax, 0.55, y0, 0.13, 0.11, 'τ=0.3 全局尺度\n一致性剪枝')
    box(ax, 0.715, y0, 0.13, 0.11, '原带尺度\n三维—三维 RANSAC')
    box(ax, 0.88, y0, 0.105, 0.11, '两次精修\n→ 位姿 T')
    arrow(ax, (0.46, 0.31), (0.55, y0 + 0.055))
    arrow(ax, (0.68, y0 + 0.055), (0.715, y0 + 0.055))
    arrow(ax, (0.845, y0 + 0.055), (0.88, y0 + 0.055))
    ax.text(0.55, 0.665, 'B 臂：同一批 τ=0.3 边换 20 px PnP',
            fontsize=7.4, color='#555555')

    # ---------------- 中下：Ex-Sim(3)-Reg（两行三步） ----------------
    ax.text(0.70, 0.60, 'Ex-Sim(3)-Reg 迁移（C/D/E 臂）', ha='center', fontsize=9.2,
            weight='bold', color='#7a3f00')
    row1, row2 = 0.44, 0.24
    c1, c2, c3 = 0.55, 0.715, 0.88
    box(ax, c1, row1, 0.13, 0.10, '① 距离比直方图\n→ 粗尺度 s0', fc='#fff4e0', ec='#b26b1e')
    box(ax, c2, row1, 0.13, 0.10, '② K=21 个假设\nζ_k = s0(1±15%)', fc='#fff4e0', ec='#b26b1e')
    box(ax, c3, row1, 0.105, 0.10, '③ FOG/SOG\n扩展兼容图', fc='#fff4e0', ec='#b26b1e')
    box(ax, c1, row2, 0.13, 0.10, '④ 每假设取前 50%\n→ 并集 (ζ_k q_i, P_i)', fc='#fff4e0', ec='#b26b1e')
    box(ax, c2, row2, 0.13, 0.10, '⑤ 无尺度 SE(3)\n→ 位姿', fc='#fff4e0', ec='#b26b1e')
    box(ax, c3, row2, 0.105, 0.10, '⑥ 16 px 重投影\n判内点 → PnP', fc='#fff4e0', ec='#b26b1e')
    arrow(ax, (0.46, 0.28), (0.55, row1 + 0.05), color='#a05a12')
    arrow(ax, (0.68, row1 + 0.05), (0.715, row1 + 0.05), color='#a05a12')
    arrow(ax, (0.845, row1 + 0.05), (0.88, row1 + 0.05), color='#a05a12')
    # 行间：③ → ④ 用折线（右侧下到第二行）
    ax.add_patch(FancyArrowPatch((0.9325, row1), (0.9325, row1 - 0.02),
                                 arrowstyle='-', color='#a05a12', lw=1.0))
    ax.add_patch(FancyArrowPatch((0.9325, row1 - 0.02), (0.615, row1 - 0.02),
                                 arrowstyle='-', color='#a05a12', lw=1.0))
    arrow(ax, (0.615, row1 - 0.02), (0.615, row2 + 0.10), color='#a05a12')
    arrow(ax, (0.68, row2 + 0.05), (0.715, row2 + 0.05), color='#a05a12')
    arrow(ax, (0.845, row2 + 0.05), (0.88, row2 + 0.05), color='#a05a12')
    ax.text(0.55, 0.195, 'E 臂：同流程，源深度行做固定置换',
            fontsize=7.4, color='#555555')

    # ---------------- 底部：保存与独立评分 ----------------
    box(ax, 0.44, 0.045, 0.42, 0.115,
        '保存各臂位姿与边集 → 另起进程读回\n用数据集真值与评测深度算 IR/RR/RRE/RTE\n（真值不进推理进程）',
        fc='#f4f4f4', ec='#777777', fs=8.2)
    arrow(ax, (0.755, y0), (0.66, 0.16))
    arrow(ax, (0.9325, row2), (0.86, 0.16))

    # 脚注
    ax.text(0.03, 0.115, '想法 2（本轮未跑）：\n源点云按 ζ_k 抬升 ×K → 冻结 FCGF\n→ 匹配自己选尺度',
            fontsize=7.4, color='#777777')
    ax.add_patch(FancyBboxPatch((0.025, 0.055), 0.20, 0.12,
                                boxstyle='round,pad=0.009', fc='none',
                                ec='#999999', ls='--', lw=0.9))

    fig.savefig(OUT, dpi=180, bbox_inches='tight', facecolor='white')
    print(OUT)


if __name__ == '__main__':
    main()
