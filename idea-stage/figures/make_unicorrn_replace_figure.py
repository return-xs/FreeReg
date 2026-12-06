"""Draw the actual A/B/C inference flow for the UniCorrn feature-replacement pilot.

No training panel (this pilot trains nothing). The figure is intentionally
explicit about feature dimensions, frozen boundaries, the unused coordinate
regression head, and where GT is allowed to connect.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

FIG_W, FIG_H = 18.0, 11.0
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis('off')

BLUE = '#1f4e79'; LBLUE = '#dce9f7'
ORANGE = '#b45f06'; LORANGE = '#fbe5d6'
GREEN = '#2f6b3a'; LGREEN = '#dcefdc'
GRAY = '#444444'; LGRAY = '#eeeeee'
RED = '#9c1c1c'; LRED = '#f6dcdc'
PURPLE = '#5b2c6f'; LPURPLE = '#e8daef'


def box(x, y, w, h, text, fc=LBLUE, ec=BLUE, fs=10.0, bold=False, ls='-', lw=1.4):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.12',
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            color='#111111', weight=('bold' if bold else 'normal'), zorder=3,
            linespacing=1.3)
    return (x, y, w, h)


def arrow(a, b, color=GRAY, style='-|>', lw=1.4, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13,
                                 color=color, lw=lw, ls=ls, zorder=1,
                                 connectionstyle=f'arc3,rad={rad}'))


def right(b): return (b[0] + b[2], b[1] + b[3] / 2)
def left(b): return (b[0], b[1] + b[3] / 2)
def top(b): return (b[0] + b[2] / 2, b[1] + b[3])
def bottom(b): return (b[0] + b[2] / 2, b[1])


# ---------------- title ----------------
ax.text(0.35, 10.55, 'UniCorrn 模块替换：A 原基线 / B 只替换特征生成 / C 替换后固定共享白化',
        fontsize=17, weight='bold', color='#111111')
ax.text(0.35, 10.2, '全程无训练；只加载冻结权重；真值只连评分框，不进入任何前向；'
                    '虚线框表示不执行的模块。', fontsize=10.5, color='#333333')

# ---------------- inputs ----------------
src = box(0.35, 8.85, 2.0, 0.8, '源 RGB\n(640×480 或原始尺寸)')
K = box(2.65, 8.85, 1.7, 0.8, '相机内参 K')
dpt = box(4.65, 8.85, 2.2, 0.8, '源预测深度\n(ZoeDepth / DA3)')
tgt = box(12.6, 8.85, 2.6, 0.8, '目标实测点云 xyz\n(不读目标 RGB)')
arrow(right(src), left(K)); arrow(right(K), left(dpt))

# ---------------- A column ----------------
ax.text(0.45, 8.45, 'A：本轮固定基线（FreeReg 变体单次：DA3 + 严格输入 + τ=0.3 + 加权 RANSAC + 10→5 精修 + pose_fix）',
        fontsize=11.5, weight='bold', color=BLUE)
a1 = box(0.35, 7.35, 2.2, 0.75, 'SD1.5 + ControlNet\n扩散特征（3DMatch 2/4/6；\nScanNet/KITTI 0/4/6）', fc=LGRAY, ec=GRAY)
a2 = box(2.85, 7.35, 2.0, 0.75, '逐对共享 PCA\n每层 128 维', fc=LBLUE, ec=BLUE)
a3 = box(0.35, 6.2, 2.2, 0.75, 'FCGF\n32 维几何特征', fc=LGRAY, ec=GRAY)
a4 = box(2.85, 6.2, 2.0, 0.75, 'L2 归一化\n0.5/0.5 加权拼接', fc=LBLUE, ec=BLUE)
a5 = box(0.35, 5.15, 4.5, 0.65, 'A 描述子：3×128 + 32 = 416 维\n（A+白化对照：对 416 维做同一白化）', fc=LGREEN, ec=GREEN, bold=True)
arrow(right(src), top(a1), rad=-0.1)
arrow(bottom(a1), top(a2))
arrow(right(a3), left(a4), rad=0.0)
arrow(bottom(a2), top(a5), rad=0.0)
arrow(bottom(a4), top(a5), rad=0.0)

# ---------------- B column ----------------
ax.text(6.55, 8.45, 'B：只替换特征生成（冻结 UniCorrn 原始 Stage2）',
        fontsize=11.5, weight='bold', color=ORANGE)
b1 = box(5.6, 7.35, 2.5, 0.75, 'UniCorrn 图像编码器\nViT-L 24 层 / 1024 维', fc=LORANGE, ec=ORANGE)
b2 = box(8.4, 7.35, 2.5, 0.75, 'UniCorrn 点云编码器\nPTv3 粗层 512 维', fc=LORANGE, ec=ORANGE)
b3 = box(7.0, 6.35, 3.5, 0.7, '联合特征编码 12 层 / 768 维\n两侧上采样到 512 维', fc=LORANGE, ec=ORANGE, bold=True)
b4 = box(5.6, 5.3, 2.3, 0.7, 'descriptor_2d\n512→256', fc=LORANGE, ec=ORANGE)
b5 = box(8.4, 5.3, 2.3, 0.7, 'descriptor_3d\n512→256', fc=LORANGE, ec=ORANGE)
b6 = box(5.6, 4.35, 5.1, 0.65, 'B 描述子：源 Ns×256，目标 Nt×256', fc=LGREEN, ec=GREEN, bold=True)
b7 = box(11.0, 5.3, 1.55, 0.7, '查询解码 +\n坐标回归', fc='#ffffff', ec=RED, ls='--', lw=1.4)
ax.text(11.775, 5.02, '不执行', ha='center', va='top', fontsize=8.5, color=RED)
arrow(right(src), top(b1), rad=-0.15)
arrow(right(tgt), top(b2), rad=0.15)
arrow(bottom(b1), top(b3), rad=0.0)
arrow(bottom(b2), top(b3), rad=0.0)
arrow(bottom(b3), top(b4), rad=0.0)
arrow(bottom(b3), top(b5), rad=0.0)
arrow(bottom(b4), top(b6), rad=0.0)
arrow(bottom(b5), top(b6), rad=0.0)
arrow(right(b3), left(b7), color=RED, ls='--', lw=1.2)

# ---------------- C column ----------------
ax.text(13.25, 8.45, 'C：替换后固定共享白化（无参数更新）',
        fontsize=11.5, weight='bold', color=PURPLE)
c1 = box(13.0, 7.0, 4.4, 0.9,
         '两侧先单位归一化\n图像/点云各 50% 权重 → 共享均值与协方差\n'
         '协方差 90% 当前统计 + 10% 各向同性', fc=LPURPLE, ec=PURPLE, fs=9.2)
c2 = box(13.0, 5.95, 4.4, 0.75, '两侧用同一变换 → 再单位归一化\n仍为 256 维', fc=LPURPLE, ec=PURPLE, bold=True)
arrow((12.2, 4.67), left(c1), color=PURPLE, rad=0.0)
arrow(bottom(c1), top(c2), color=PURPLE)

# ---------------- common backend ----------------
back = box(5.6, 3.0, 11.8, 0.85,
           '共同后端：双向互最近邻 → τ=0.3 尺度一致性剪枝 → 加权 RANSAC(20px,2000,seed0) → 10→5 精修 → pose_fix → 4×4 位姿',
           fc=LGRAY, ec=GRAY, bold=True, fs=10.5)
arrow(bottom(a5), left(back), rad=0.0)
arrow(bottom(b6), (8.0, 3.85), rad=0.0)
arrow(bottom(c2), (14.0, 3.85), rad=0.0)

# ---------------- scoring (GT only here) ----------------
score = box(8.2, 1.45, 5.6, 0.75,
            '独立评分进程：IR / IN / FMR / RR / RRE / RTE\n'
            'top-1 / top-16 真对应、剪枝后真边、救回/弄丢', fc=LRED, ec=RED, fs=9.5)
gt = box(14.6, 1.45, 2.8, 0.75, '数据真值位姿\n(只用于评分/抽样标签)', fc=LRED, ec=RED, fs=9.0)
arrow(bottom(back), top(score))
arrow(left(gt), right(score), color=RED, ls='--', lw=1.3)

# ---------------- notes ----------------
ax.text(0.35, 2.55,
        '冻结边界：A 的 SD1.5/ControlNet/FCGF 全部冻结；B/C 的 UniCorrn 图像/点云/联合编码/描述子头全部冻结。\n'
        '权重来源：UniCorrn/pretrained_models/UniCorrn_Large_Stage2.pth（原始 Stage2，实验前锁 SHA256）；'
        '本机 12scenes/ScanNet/Sun3D/TUM 与 model_best_* 微调权重隔离不用。\n'
        '输入尺寸：图像缩放到 384×512；点云体素 0.02 m、上限 30k 点；精度按实际运行记录。\n'
        'UniCorrn 图像编码器输入 = 源 RGB，不是预测深度；源预测深度只用于源 3D 点/求解。\n'
        '求解输入：源预测深度反投影为源 3D 点、目标深度反投影为目标米制 3D 点；描述子只决定边，'
        '剪枝/求解仍用原米制点，不把网络归一化坐标送入后端。\n'
        'C 的输入是 B 的两侧 256 维输出；A+白化是同一白化作用在 A 的 416 维上（旁路对照）。\n'
        '求解种子：A/B/C/Aw 均跑 seed 0/1/2；A 主结果 seed 0，1/2 作稳定性。\n'
        '计时边界：深度 → 预处理 → 编码 → 匹配 → 剪枝 → 求解；原版 FreeReg（ZoeDepth、无剪枝）'
        '同机同分辨率作 3× 分母。',
        fontsize=8.8, color='#222222', va='top', linespacing=1.5)

ax.text(0.35, 1.15,
        '无训练：本实验不更新任何参数、不建优化器、不产生训练权重；\n'
        '冒烟闭环：冻结加载 → 前向 → 保存权重引用/配置/预处理 → 退出进程 → 重载 → 同输入前向，比较描述子/边/位姿。',
        fontsize=8.8, color='#222222', va='top', linespacing=1.5)

out = Path(__file__).resolve().parent / 'unicorrn_replace_20261204.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print(out)
