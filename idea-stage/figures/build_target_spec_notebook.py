"""Build + execute the target-definition figure drawn directly on pair1 RGB."""
from pathlib import Path
import nbformat as nbf

ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/key_structure_edge_target.ipynb'
nb = nbf.v4.new_notebook(); cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# 关键结构边缘目标图（直接画在 pair1 RGB 上）

目标输出不是稠密骨架/纹理边，而是覆盖在场景上的**稀疏有限结构线段 + 边交点角点**：
- 红色 **B**：遮挡/深度不连续轮廓（前景遮挡背景；平行平面也可成立）
- 蓝色 **C**：折棱/结构转折（深度连续 + 双面二面角证据）
- 黄色 **J**：有限结构边交点/真 junction（不是独立关键点或纹理角点）
- 灰色虚线 **×**：不输出（平面标签分界、纹理/光照/阴影边缘等无几何结构证据的伪边）
"""))

cells.append(nbf.v4.new_code_cell(r"""import numpy as np, matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
ROOT = '/home/data/return/paper_exam/FreeReg'
rgb = np.array(Image.open(f'{ROOT}/data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
H, W = rgb.shape[:2]

B = '#ff2d55'   # occlusion boundary
C = '#00d4ff'   # crease
J = '#ffd60a'   # key corner
X = '#9e9e9e'   # rejected

def poly(ax, pts, color, lw=3.2, ls='-', alpha=1.0, halo=True):
    pts = np.asarray(pts, float)
    if halo:
        ax.plot(pts[:, 0], pts[:, 1], color='black', lw=lw + 3.4, ls=ls,
                alpha=0.55, solid_capstyle='round', solid_joinstyle='round', zorder=5)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, ls=ls, alpha=alpha,
            solid_capstyle='round', solid_joinstyle='round', zorder=6)

fig, ax = plt.subplots(figsize=(16, 12))
ax.imshow(rgb)
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')

# ---------------- B: occlusion/silhouette boundaries (magenta) ----------------
# left whiteboard frame (right + bottom visible borders)
poly(ax, [(463, 0), (447, 390), (0, 500)], B)
# monitor outer bezel silhouette (B)
mon = [(573, 232), (756, 224), (763, 373), (578, 384), (573, 232)]
poly(ax, mon, B)
# monitor stand silhouette against wall
poly(ax, [(652, 470), (655, 540)], B, lw=2.4)
# desk top outer silhouette
desk = [(522, 452), (860, 420), (900, 470), (545, 552), (522, 452)]
poly(ax, desk, B, lw=2.8)
# chair back silhouette
chair = [(184, 602), (484, 562), (494, 655), (206, 736), (184, 602)]
poly(ax, chair, B, lw=2.8)
# chair vertical slats silhouette B
for x0, y0, x1, y1 in [(238, 615, 246, 705), (298, 607, 305, 692),
                        (362, 599, 368, 678), (426, 590, 431, 663)]:
    poly(ax, [(x0, y0), (x1, y1)], B, lw=2.0)
# table top occlusion boundary (against wall/floor right + left)
poly(ax, [(735, 575), (1296, 870)], B, lw=3.2)
poly(ax, [(0, 790), (205, 733)], B, lw=3.0)
# bottle silhouette
bottle = [(764, 800), (775, 950), (850, 950), (855, 790), (823, 742), (784, 745), (764, 800)]
poly(ax, bottle, B, lw=2.8)
# chair/desk legs or hidden silhouette omitted (too fragmented for target figure)

# ---------------- C: creases (cyan) ----------------
# wall-wall vertical corner (visible above/below monitor)
poly(ax, [(810, 0), (810, 220)], C, lw=3.0)
poly(ax, [(810, 390), (806, 560)], C, lw=2.6)
# monitor bezel inner fold / screen crease (C)
poly(ax, [(582, 240), (751, 232), (757, 365), (586, 376), (582, 240)], C, lw=2.0)
# desk plane crease / stand intersection crease
poly(ax, [(560, 505), (770, 472)], C, lw=2.4)
# table plane crease with wall/baseboard? table right edge planar fold
poly(ax, [(980, 700), (1180, 775)], C, lw=2.2)

# ---------------- rejected planar/label/texture examples (grey dashed) ----------------
# table surface texture/lighting boundary: NOT a structural edge
poly(ax, [(1010, 865), (1130, 825)], X, lw=2.2, ls=(0, (5, 4)), halo=False, alpha=0.95)
ax.text(1140, 820, '× 纹理/光照阴影：不输出', color='white', fontsize=9,
        bbox=dict(fc='black', alpha=0.55, ec='none', pad=2))

# ---------------- J: key corners = finite edge intersections ----------------
corners = [
    # monitor rectangle corners (B×B)
    (573, 232), (756, 224), (763, 373), (578, 384),
    # desk top corners (B×B / B×C)
    (522, 452), (860, 420), (900, 470), (545, 552),
    # chair silhouette corners
    (184, 602), (484, 562), (494, 655), (206, 736),
    # table boundary corners
    (735, 575),
    # bottle cap/shoulder corners
    (764, 800), (823, 742),
    # wall-wall C × desk/monitor occluder junction
    (810, 390),
]
for (x, y) in corners:
    ax.scatter([x], [y], s=95, c=J, edgecolors='black', linewidths=1.2, zorder=10)

# ---------------- legend + output contract overlay ----------------
handles = [
    Line2D([0], [0], color=B, lw=3.2, label='B 遮挡/深度不连续轮廓（前景遮挡背景）'),
    Line2D([0], [0], color=C, lw=3.2, label='C 折棱（深度连续 + 双面二面角）'),
    Line2D([0], [0], marker='o', color=J, markerfacecolor=J, markeredgecolor='black',
           markersize=9, lw=0, label='J 边-边交点/真 junction（角点）'),
    Line2D([0], [0], color=X, lw=2.2, ls=(0, (5, 4)), label='× 平面标签分界/纹理/阴影：不输出'),
]
leg = ax.legend(handles=handles, loc='upper left', fontsize=10, frameon=True,
                facecolor='black', edgecolor='white', labelcolor='white', framealpha=0.62)
leg.get_frame().set_linewidth(0.8)

contract = ('目标输出契约\n'
            '• 只输出有限 3D 结构线段 p0–p1（不是稠密 skeleton 像素）\n'
            '• C 必须有两侧二面角证据；B 必须有深度不连续/前景归属证据（平行面亦可）\n'
            '• 角点只由有限结构边相交/真 junction 产生，关联 incident edge IDs\n'
            '• 无折棱/无深度跳变的平面标签分界 P 退出结构边类型，不输出\n'
            '• 每条边带支撑/置信度/原始证据祖先；未知孔洞边界不冒充结构')
ax.text(0.012, 0.015, contract, transform=ax.transAxes, fontsize=9.2, color='white',
        va='bottom', ha='left', linespacing=1.45,
        bbox=dict(boxstyle='round,pad=0.45', fc='black', ec='white', alpha=0.62, lw=0.8))

ax.set_title('关键结构边缘提取的目标图（直接画在 pair1 RGB 上）：稀疏有限 B/C 结构边 + 交点角点 J',
             fontsize=13, weight='bold', pad=10)
plt.tight_layout()
fig.savefig(f'{ROOT}/idea-stage/figures/key_structure_edge_target.png', dpi=150, bbox_inches='tight')
fig.savefig(f'{ROOT}/idea-stage/figures/key_structure_edge_target_on_rgb.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, NB)
print('written', NB)
