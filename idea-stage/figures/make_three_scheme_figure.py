"""Draw the proposed inference flow for the three-scheme idea report.

Deterministic, no external data: only boxes, arrows and labels.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

FIG_W, FIG_H = 15.5, 9.6
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, 15.5)
ax.set_ylim(0, 9.6)
ax.axis('off')

BLUE = '#1f4e79'
LBLUE = '#dce9f7'
ORANGE = '#b45f06'
LORANGE = '#fbe5d6'
GREEN = '#2f6b3a'
LGREEN = '#dcefdc'
GRAY = '#444444'
LGRAY = '#eeeeee'
RED = '#9c1c1c'
LRED = '#f6dcdc'


def box(x, y, w, h, text, fc=LBLUE, ec=BLUE, fs=10.5, bold=False, ls='-', lw=1.4):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.12',
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            color='#111111', weight=('bold' if bold else 'normal'), zorder=3,
            linespacing=1.35)
    return (x, y, w, h)


def arrow(a, b, color=GRAY, style='-|>', lw=1.5, ls='-', rad=0.0):
    x1, y1 = a
    x2, y2 = b
    p = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                        color=color, lw=lw, ls=ls, zorder=1,
                        connectionstyle=f'arc3,rad={rad}')
    ax.add_patch(p)


def right(b):  # right-middle point
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def bottom(b):
    return (b[0] + b[2] / 2, b[1])


# ---------------- title ----------------
ax.text(0.35, 9.2, '提出的推理流程（待验证）：姿态验证与位姿假设补全',
        fontsize=17, weight='bold', color='#111111')
ax.text(0.35, 8.85, '冻结模型不变；M1（评分）与 M2（候选补全）均为待验证方案；M2 仅在现有候选都解释不了时触发（简化主路径）',
        fontsize=10.5, color='#333333')

# ---------------- row 1: inputs ----------------
src = box(0.35, 7.35, 1.9, 0.85, '源 RGB')
da3 = box(2.65, 7.35, 1.9, 0.85, '冻结 DA3\n单目深度', fc=LGRAY, ec=GRAY)
src_d = box(4.95, 7.35, 2.0, 0.85, '源深度 d(u)\n（米制近似）', fc=LGREEN, ec=GREEN)
arrow(right(src), left(da3))
arrow(right(da3), left(src_d))

tgt = box(9.25, 7.35, 1.9, 0.85, '目标点云\n（实测）')
fcgf = box(11.55, 7.35, 1.9, 0.85, '冻结 FCGF', fc=LGRAY, ec=GRAY)
tgt_f = box(13.85, 7.35, 1.35, 0.85, '点云特征', fc=LGREEN, ec=GREEN)
arrow(right(tgt), left(fcgf))
arrow(right(fcgf), left(tgt_f))

# ---------------- row 2: original path ----------------
sd = box(0.35, 5.85, 1.9, 0.85, '冻结 SD +\nControlNet 0/4/6', fc=LGRAY, ec=GRAY)
arrow((1.3, 7.35), (1.3, 6.7))

fuse = box(2.65, 5.85, 2.35, 0.85, '逐对 PCA 128 维\n0.5/0.5 拼接')
arrow(right(sd), (left(fuse)[0] - 0.0, left(fuse)[1]))
# from source depth into fuse? depth is used for pruning/render, not features
mutual = box(5.35, 5.85, 1.55, 0.85, '双向互选\n最近邻')
arrow(right(fuse), left(mutual))
prune = box(7.25, 5.85, 1.55, 0.85, 'τ=0.3\n尺度剪枝')
arrow(right(mutual), left(prune))
solve = box(9.15, 5.85, 1.75, 0.85, 'RANSAC / PnP\n20→10→5')
arrow(right(prune), left(solve))

# target features into fuse: route above row 2 so it does not cross M2 or RANSAC
arrow((14.5, 7.35), (14.5, 6.98), style='-', lw=1.2)
arrow((14.5, 6.98), (4.34, 6.98), style='-', lw=1.2)
arrow((4.34, 6.98), (4.34, 6.70))

# ---------------- row 3: candidates ----------------
cand = box(5.35, 4.45, 3.55, 0.8, '现有候选池：约 24 个/对\n（去重后约 9–11 个独立姿态）')
arrow(bottom(solve), top(cand))

# new branch, dashed
newbox = box(9.15, 3.75, 4.9, 2.35, '', fc=LORANGE, ec=ORANGE, ls='--', lw=1.6)
ax.text(11.6, 5.82, 'M2 候选补全（按需触发）', ha='center', va='center',
        fontsize=10.5, weight='bold', color=ORANGE)
ax.text(11.6, 5.5, '触发条件：现有最好候选的 M1 分数仍高于阈值', ha='center', va='center',
        fontsize=8.8, color='#333333')
ax.text(9.35, 5.05, '① 粗旋转网格（偏航 + ±10° 俯仰/滚转）→\n    多起点平移 → 局部精修 → 前 K 个', fontsize=8.7, va='top', color='#222222')
ax.text(9.35, 4.45, '② 几何分支 3D–3D（FCGF，仍然是对应方法）\n    + Sim(3) RANSAC', fontsize=8.7, va='top', color='#222222')
ax.text(9.35, 3.9, '③ 全局搜索（只枚举，不主张已证明的下界）', fontsize=8.7, va='top', color='#555555')

arrow((8.9, 4.85), (9.15, 4.85), color=ORANGE)

# ---------------- row 4: M1 ----------------
m1 = box(2.55, 1.55, 7.15, 1.55, '', fc=LBLUE, ec=BLUE, lw=1.8)
ax.text(6.12, 2.88, 'M1 截尾评分（plain；三态机制实验未过门槛）', ha='center', va='center',
        fontsize=12, weight='bold', color=BLUE)
ax.text(2.75, 2.5, '每像素：', fontsize=9.4, va='center', weight='bold')
ax.text(3.75, 2.5, '|e| ≤ τ  →  记 |e|', fontsize=9.2, va='center')
ax.text(3.75, 2.2, '|e| > τ  →  两侧都截断（忽略）', fontsize=9.2, va='center')
ax.text(3.75, 1.9, '尺度只在表面像素上重估；4×4 分块，至少 4 块', fontsize=9.0, va='center')
ax.text(2.75, 1.66, 'e = log( r·s / d )；r 为目标点云按候选 T 的渲染深度，d 为源单目深度',
        fontsize=8.4, va='center', color='#333333')

arrow(bottom(cand), (6.12, 3.12), color=BLUE)
arrow((11.6, 3.75), (9.55, 3.12), color=ORANGE, rad=-0.12)

# ---------------- row 5: selection ----------------
sel = box(10.25, 1.85, 2.05, 0.95, '与稀疏专家按现规则融合\n→ 选择（可选软溅射 M5）')
arrow(right(m1), left(sel), color=BLUE)
pose = box(12.75, 1.85, 1.95, 0.95, '输出位姿 T', fc=LGREEN, ec=GREEN, bold=True)
arrow(right(sel), left(pose), color=GREEN)

# ---------------- notes ----------------
ax.text(0.35, 0.95, '诊断依据：170 对“池里有正确位姿但选错”的样本上，截尾评分选对 76 对，复算的对称评分 19 对；'
                    '但 200 对“池内有正确候选”对照上，当前规则 197、截尾 193（净 −4）；100 对三臂显示三态没有增量。',
        fontsize=8.8, color='#333333')
ax.text(0.35, 0.65, '池缺失 490 对（3DMatch 143 / ScanNet 347 等）：真值入池能排第一的只有 101/142、264/319；'
                    '现有最好候选离真值中位 37–39 度。',
        fontsize=8.8, color='#333333')
ax.text(0.35, 0.35, '速度预算：M1 与现评分同量级；M2 开销和触发率都待实测，分母是原版 FreeReg 的 3 倍。',
        fontsize=8.8, color='#333333')

out = Path(__file__).with_name('three_scheme_plan_20261203.png')
fig.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
print('wrote', out)
