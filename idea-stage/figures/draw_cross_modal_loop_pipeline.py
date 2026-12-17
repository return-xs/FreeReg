"""Flowchart for cross-modal bidirectional structure-edge loop v1 (pair1 conditional pose)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = Path('/home/data/return/paper_exam/FreeReg/idea-stage/figures/cross_modal_loop_pipeline.png')

fig, ax = plt.subplots(figsize=(16, 12))
ax.set_xlim(0, 16); ax.set_ylim(0, 12.4); ax.axis('off')
ax.text(8, 12.05, '双向跨模态关键结构边相互优化 v1（training-free, 条件模式 H=A臂粗位姿）',
        ha='center', fontsize=15, fontweight='bold')

def box(x, y, w, h, title, body, fc, ec):
    b = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.15',
                       facecolor=fc, edgecolor=ec, linewidth=1.5)
    ax.add_patch(b)
    ax.text(x+0.18, y+h-0.12, title, fontsize=11.5, fontweight='bold', color=ec, va='top')
    ax.text(x+0.18, y+h-0.52, body, fontsize=9.3, color='#222', va='top', linespacing=1.32)

def arrow(x1, y1, x2, y2, text=''):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=16, linewidth=1.6, color='#555'))
    if text:
        ax.text((x1+x2)/2+0.12, (y1+y2)/2, text, fontsize=8.6, color='#555')

box(0.4, 10.2, 4.7, 1.55, '输入 A：source（RGB 侧）',
    'SAM3 开放词表+GPT关键边缘词表 masks\n9.color.png; source DA3 depth D_s + K_s\n→ object masks/contours (B候选) + 语义区域',
    '#e8f1fb', '#2f6fb0')
box(5.8, 10.2, 4.4, 1.55, '输入 B：target（深度侧）',
    'raw sparse depth (3.7% valid) + K_t\n当前深度图优先平面重建 (D_rec, L)\nB/C/P 边 + J 角点 + raw provenance',
    '#eaf6ea', '#3b8a4a')
box(10.9, 10.2, 4.7, 1.55, '输入 C：粗位姿假设 H（条件模式）',
    'A 臂缓存 FreeReg 对应 → weighted RANSAC\n+ hierarchical PnP 精化；无 GT\nT: source→target; 后续替换为假设集',
    '#fff5e0', '#c07a12')

box(0.4, 7.35, 7.2, 2.25, 'Branch T→S：target 几何为主 → 帮助 source RGB 边',
    '1) target D_rec / 边 / label 投影到 source 视角 (z-buffer)\n'
    '2) source SAM3 轮廓: 沿 RGB 梯度 ±2px 亚像素定位残差 r_loc\n'
    '3) 原始 target 深度跳变/折棱在轮廓邻域双向寄存器支持验证\n'
    '4) 无 target 几何支持的 source 边降权/剔除 (如只在 source 可见物体)\n'
    '输出: verified source edges + ancestry (mask_px_ids/object prompt)',
    '#e8f1fb', '#2f6fb0')
box(8.0, 7.35, 7.6, 2.25, 'Branch R→T：verified source 先验 + target 观测 → 优化深度侧',
    '1) source masks + DA3 反投影→H→target z-buffer 语义/深度先验\n'
    '2) 深度侧：近层 raw 平面重建保留；背景采用上游 dense 平滑面\n'
    '   + 仅当 target 边界不由 source 边界支持时合并背景碎片平面\n'
    '3) 边侧：target B 边保留（观测主导）；C/P 杂线要求 source 先验带\n'
    '   或强 target raw 支撑；输出 both_supported / target_only\n'
    '4) 在最终边集上重建角点 J（引用一致）',
    '#f3eaf7', '#7a4a9c')

box(0.4, 4.15, 7.2, 2.15, '跨模态对齐/验证指标（无 GT 方法指标）',
    'source prior coverage: rendered labels/depth 覆盖率\n'
    'source→target mask precision/recall (table/chair 等)\n'
    'target edge clutter: 每类边 source-boundary distance 分布\n'
    '  before vs after 滤除的 C/P 数量、保留 B 数量\n'
    'FPS / stage times；offline GT 仅用于独立诊断 (gtd/RRE)\n'
    '不把 GT 写入方法，不把 completed 计为独立支撑',
    '#fdeaea', '#b23b3b')
box(8.0, 4.15, 7.6, 2.15, '固定预算相互优化循环（≤2 轮）',
    'Round 1: T→S verified source edges → R→T 深度/边优化\n'
    'Round 2: 更新后的 target 几何 → T→S 复验 source 边\n'
    '         → R→T 用新 verified source 先验重新过滤/补全\n'
    '冻结: 投影带宽 band_px、边过滤阈值、补全长度上限\n'
    '防自确认: completed 边不计独立支持；记录 ancestry\n'
    '最终输出: target 深度图 D_final + 结构边(B/C/P)+J\n'
    '          source verified edges + 双向 provenance',
    '#eaf6ea', '#3b8a4a')

box(0.4, 1.05, 15.2, 2.45, '预期输出与判定（本轮先做 pair1 条件模式，不得当论文主结果）',
    '• 可视化对比: before (单侧 target 111 边, 背景杂线) vs after (source 先验过滤后 B/C/P + J) on target RGB/depth;\n'
    '  source verified edges overlaid on source RGB; labelled projected prior boundaries.\n'
    '• 深度诊断: D_rec vs D_final 与 gtd 的误差比例（仅离线打印，不进方法）；背景平滑/标签碎片是否减少。\n'
    '• 失败模式: 粗位姿误差导致投影带错位 → 用带宽/双向观测支撑门控；source/target 视角差异物体消失→T→S 复验剔除；\n'
    '  背景 dense 仍可能含上游补全误差 → provenance 标 completed_upstream；不透支 FPS 预算。',
    '#fff5e0', '#c07a12')

arrow(7.6, 7.3, 7.6, 6.4, '回流')
arrow(15.6, 7.3, 15.6, 6.4)
arrow(8.0, 5.2, 7.7, 5.2)
arrow(3.0, 4.1, 3.0, 3.6)
arrow(12.0, 4.1, 12.0, 3.6)
fig.savefig(OUT, dpi=130, bbox_inches='tight')
print('saved', OUT)
