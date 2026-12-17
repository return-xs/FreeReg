"""Draw actual inference flowchart for depth-plane target structural-edge extraction."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path('/home/data/return/paper_exam/FreeReg/idea-stage/figures/depth_plane_target_pipeline.png')

steps = [
    ('输入（target 侧，无 RGB）', 'raw sparse depth D_raw (H×W)\n+ depth camera intrinsics K\nvalid≈3.7% (含前景 ghost 远点)'),
    ('Step 1  近层点检测（局部深度包络）', '对每个 raw 有效点：25px 邻域深度中位数/75分位\nz < q75-0.25m 且 z < 0.8·median → near 候选\n（抑制前景表面上的 far ghost 点）'),
    ('Step 2  RANSAC 平面提取（两层）', '近层：RANSAC 拟合近处物体平面\n（木桌平面 / 椅背平面 / 左侧椅背等）\n背景层：其余 raw 点 RANSAC 拟合墙面/地面/显示器/桌面'),
    ('Step 3  平面深度重建', '各平面：光线-平面求交 z_p(u,v)=d/(n·ray)\n近层平面：inlier 空间聚类 → 凸包区域 mask\n背景层：距离变换 Voronoi 选支持最近的平面\n像素覆盖：近层区域内取最近 z（遮挡优先），否则背景层'),
    ('Step 4  标签融合与关键结构边提取', '相邻标签：法向夹角<10° 且边界深度差<6cm → 合并\n得到干净 (D_rec, L, N，平面法向)\n调用 extract_edges_v2(D_rec, K, L, N)\n→ 深度跳变 B 边 / 折痕 C 边 / 交点 J\n再以 raw 平面 inlier 记录 provenance'),
]

fig, ax = plt.subplots(figsize=(15, 10.5))
ax.set_xlim(0, 15); ax.set_ylim(-0.55, 11); ax.axis('off')
ys = [9.9, 7.75, 5.55, 3.25, 1.0]
colors = ['#e8f1fb', '#eaf6ea', '#fff5e0', '#f3eaf7', '#fdeaea']
edgec  = ['#2f6fb0', '#3b8a4a', '#c07a12', '#7a4a9c', '#b23b3b']
for i, ((title, body), y, fc, ec) in enumerate(zip(steps, ys, colors, edgec)):
    box = FancyBboxPatch((1.2, y-1.42), 12.6, 1.62, boxstyle='round,pad=0.10,rounding_size=0.18',
                         linewidth=1.5, facecolor=fc, edgecolor=ec)
    ax.add_patch(box)
    ax.text(1.55, y+0.0, title, fontsize=12.5, fontweight='bold', color=ec, va='top')
    ax.text(1.55, y-0.42, body, fontsize=9.8, color='#222', va='top', linespacing=1.35, family='Noto Sans CJK JP')
    if i < len(steps)-1:
        arr = FancyArrowPatch((7.5, y-1.48), (7.5, ys[i+1]+0.24),
                              arrowstyle='-|>', mutation_scale=18, linewidth=1.8, color='#555')
        ax.add_patch(arr)
ax.text(7.5, 10.72, 'Depth-Image-First Target Structural Edge Extraction (training-free)',
        ha='center', fontsize=15, fontweight='bold')

fig.savefig(OUT, dpi=130, bbox_inches='tight')
print('saved', OUT)
