"""Pipeline for P0 matcher/acceptance fixes + unified A/B/C executor."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = Path('/home/data/return/paper_exam/FreeReg/idea-stage/figures/arch_p0_fix_pipeline.png')
fig, ax = plt.subplots(figsize=(18, 13))
ax.set_xlim(0, 18); ax.set_ylim(0, 15); ax.axis('off')

def box(x, y, w, h, title, body, fc, ec, fs=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.14',
                                facecolor=fc, edgecolor=ec, linewidth=1.4))
    ax.text(x + 0.14, y + h - 0.10, title, fontsize=fs + 1.2, fontweight='bold', color=ec, va='top')
    ax.text(x + 0.14, y + h - 0.46, body, fontsize=fs, color='#222', va='top', linespacing=1.28)

def arr(x1, y1, x2, y2, color='#555'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=13,
                                 linewidth=1.3, color=color))

# inputs
box(0.3, 12.9, 5.3, 1.8, 'S0 source 结构（离线预计算/更新）',
    'SAM3 masks（同 prompt 多实例 NMS 保留）\n+ 关键结构 prompt 词表 + DA3 depth\n→ 多边形 3D 角点：剔除边界裁剪顶点\n→ 对齐 incident edges (type=B,dir,instance)',
    '#e8f1fb', '#2f6fb0')
box(6.0, 12.9, 5.3, 1.8, 'T0 target 结构（raw sparse depth）',
    '两层平面重建 D_rec / B,C,P / J + provenance\n→ 目标角点清理：边界剔除、近平行边去重\n、非共享实例不合并、对齐 incident edges',
    '#eaf6ea', '#3b8a4a')
box(11.7, 12.9, 5.9, 1.8, '固定独立观测（循环外，不参与拟合）',
    '① target raw sparse depth (有效像素)\n② 单侧 raw 重建固定骨架（未经 source prior 过滤）\n③ source mask 轮廓 3D 点云（DA3）',
    '#fff5e0', '#c07a12')

# descriptor/matcher
box(0.3, 9.4, 8.3, 3.0, 'P0-1 跨模态描述子 / 匹配器（struct_match.py）',
    '角点描述子 = 对齐的带类型 incident-edge 列表\nUnary: 枚举子集单射 M（≥2 边），同一 M 同时计\n  类型代价 + 角内夹角残差 + 二面角残差 → 记录 M\nPairwise: 复用两端 M 计 frame-angle/夹角/类型残差\n  + 距离比 → 兼容图 + 多峰尺度分布\n方向残差: shared_dir_residual(R, cs, ct, M)\n固定预算 RANSAC 三元组 + Umeyama → top-K 假设',
    '#f3eaf7', '#7a4a9c')
arr(2.95, 12.85, 3.2, 12.45); arr(8.65, 12.85, 5.5, 12.45)
arr(7.0, 12.85, 6.8, 12.45)

# unified executor
box(9.0, 9.4, 8.6, 3.0, '统一执行器（executor.py，开关消融）',
    'flags: dual∈{0,1}, cycle∈{1,2}, major∈{rgb,depth,adaptive},\n       dedup∈{0,1}, accept_gate∈{0,1}, branch_validate∈{0,1}\nA = dual=1, cycle=1 ; B = dual=0, cycle=1/2, major固定/自适应\nC = dual=1, cycle=1/2\n每块: 分支配对+假设 → 分支可靠性/尺度一致性验证\n→ ancestry 去重合并 → 独立验收门控决定接受/拒绝\n拒绝→保留上一轮已接受 pose+状态',
    '#e8f1fb', '#2f6fb0')
arr(4.45, 9.35, 4.45, 9.15)
box(0.3, 6.0, 8.3, 2.75, 'P0-2/P0-3 独立验收门控（acceptance.py）',
    '输入: 候选 T + pairs + 固定独立观测\n① raw sparse depth 一致率（strict/wide, ≥60 samples）\n② 固定 raw 骨架 8px 带支持率\n③ 对应确定奇偶半折 CV：一半拟合，一半评估留出残差\nscore = 0.5*raw_wide + 0.5*geom\n硬门: raw_ok & geom_ok & cv_ok & n_inview\n循环: score < prev_score - margin → reject / keep prev',
    '#fdeaea', '#b23b3b')
arr(4.45, 6.0, 4.45, 5.6)
arr(12.0, 9.35, 4.9, 8.8)

# state update
box(9.0, 6.0, 8.6, 2.75, '条件状态更新（B/C 循环）',
    '仅当 T_k 通过验收：\nT→S: render source prior + verify source 边\nR→T: source-aware merge + hybrid depth + 过滤/重建 target 边\n→ 下一轮 target 角点清理 + 描述子重算\n未通过: 状态与 pose 保持上一轮；记录 reject reason',
    '#eaf6ea', '#3b8a4a')
arr(12.0, 6.0, 12.0, 5.6)

# output/eval
box(0.3, 2.1, 17.4, 3.1, 'Sealed 输出 → 独立离线评测（eval_formal.py，GT 仅此处读取）',
    '每对每配置输出: final T (s,R,t), accepted correspondences (s_idx,t_idx,x_s,x_t,dirs_s,dirs_t, ancestry), blocks 日志 (major/验收指标/接受或拒绝/耗时)\n'
    'ScanNet holdout 24 pairs（6 scenes × 4 pairs）; identity baseline; 失败/弃权计入分母\n'
    '官方指标（阈值同 FreeReg scannet.yaml）: IR (3D<0.3m 比例均值), IN (平均内点数), FMR (IR>0.05 比例), RR (RRE<20° & RTE<0.5m), RRE/RTE (均值/中位), FPS (pairs/s)\n'
    '消融矩阵: A_dual1, C_dual1, C_dual2, B_rgb1/2, B_depth1/2, B_adap1/2, A_nodedup, C_dual2_nodedup, C_dual2_noacc, B_rgb2_noacc, A_single_rgb/depth',
    '#eee', '#555')
arr(4.45, 2.1, 4.45, 1.8 if False else 2.1); arr(4.45, 5.95, 4.45, 5.25)
arr(13.3, 5.95, 13.3, 5.25)

# loop arrow on right
ax.annotate('', xy=(17.85, 5.8), xytext=(17.85, 9.6),
            arrowprops=dict(arrowstyle='-|>', color='#b23b3b', lw=1.6, connectionstyle='arc3,rad=-0.28'))
ax.text(17.98, 7.7, 'k+1 (cycle)', color='#b23b3b', fontsize=9, rotation=90, va='center')

fig.suptitle('P0 跨模态描述子/匹配修复 + 独立验收门控 + 统一 A/B/C 执行器（no GT in method, training-free）',
             fontsize=14.5, fontweight='bold', y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(OUT, dpi=125, bbox_inches='tight')
print('saved', OUT)
