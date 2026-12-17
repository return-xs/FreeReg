"""Flowchart comparing three cross-modal architecture candidates (A dual-branch, B cyclic, C nested)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = Path('/home/data/return/paper_exam/FreeReg/idea-stage/figures/arch_compare_pipeline.png')
fig, axes = plt.subplots(1, 3, figsize=(24, 11.5))
for ax in axes:
    ax.set_xlim(0, 8); ax.set_ylim(0, 13); ax.axis('off')

def box(ax, x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.14',
                                facecolor=fc, edgecolor=ec, linewidth=1.4))
    ax.text(x + 0.14, y + h - 0.10, title, fontsize=9.8, fontweight='bold', color=ec, va='top')
    ax.text(x + 0.14, y + h - 0.43, body, fontsize=8.0, color='#222', va='top', linespacing=1.26)

def arr(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=13,
                                 linewidth=1.3, color='#555'))

# ---------- A: Dual branch (parallel, one pass) ----------
ax = axes[0]
ax.set_title('A. 双分支并行（单次，不循环）', fontsize=12.5, fontweight='bold')
box(ax, 0.3, 11.2, 7.4, 1.35, '初始状态 (同一份 self-built 结构)',
    'Source: SAM3+GPT key-edge+DA3 → 3D edges/corners\nTarget: raw depth → 平面重建 D_rec/B/C/P/J + raw ancestry', '#eee', '#555')
box(ax, 0.3, 8.35, 3.5, 2.35, 'Branch 1 RGB-major',
    '以 source RGB/SAM3/DA3 为主\n→ 跨模态角点/边描述子匹配\n→ 对应/相似假设 H_rgb\n→ 帮助 target 深度\n  优化关键边 (R→T 过滤/补全)\n输出: H_rgb + 对应 + target 边', '#e8f1fb', '#2f6fb0')
box(ax, 4.2, 8.35, 3.5, 2.35, 'Branch 2 Depth-major',
    '以 target 深度/点云为主\n→ 反向匹配/描述子 (CT→CS)\n→ 对应/相似假设 H_depth\n→ 帮助 source RGB\n  验证/定位关键边 (T→S)\n输出: H_depth + 对应 + source 边', '#eaf6ea', '#3b8a4a')
box(ax, 0.3, 5.3, 7.4, 2.35, '合并 (ancestry 去重，不重复计票)',
    'Corr_union = dedup(Corr_rgb, Corr_depth)\nH_union = Umeyama(Corr_union) 或按支持选择\nTarget 边来自 Branch1；Source 边来自 Branch2\n输出: edgesS/edgesT + H_union + provenance', '#f3eaf7', '#7a4a9c')
box(ax, 0.3, 2.7, 7.4, 2.1, '评测 (GT 仅离线)',
    'IR/IN/FMR (cross-modal correspondences)\nRR/RRE/RTE (H_union vs GT)\nedges precision/recall/clutter, FPS\n无迭代状态更新（baseline architecture）', '#fdeaea', '#b23b3b')
arr(ax, 4.0, 11.15, 2.05, 10.75); arr(ax, 4.0, 11.15, 5.95, 10.75)
arr(ax, 2.05, 8.30, 2.05, 7.7); arr(ax, 5.95, 8.30, 5.95, 7.7)
arr(ax, 4.0, 5.25, 4.0, 4.85)
box(ax, 0.3, 0.45, 7.4, 1.75, '关键约束',
    '两分支共享原始输入但 ancestry 独立记录；\n不把两分支同意当权重×2；不读 GT；固定预算', '#fff5e0', '#c07a12')

# ---------- B: Cyclic single correspondence block ----------
ax = axes[1]
ax.set_title('B. 跨模态循环优化（每次 1 个对应 block）', fontsize=12.5, fontweight='bold')
box(ax, 0.3, 11.15, 7.4, 1.4, '初始状态 S0, T0 (自建结构)',
    'Source SAM3+DA3 结构边/角点；Target 深度平面重建边/角点；\n无初始位姿；H0 由结构匹配假设给出', '#eee', '#555')
box(ax, 0.3, 8.9, 7.4, 1.75, 'Block k: 选择主侧 (major-side rule)',
    '依据当前两侧实际质量/置信度选择:\n- RGB-major: 用 source 主导匹配 CS→CT\n- Depth-major: 用 target 主导匹配 CT→CS (反向假设求逆)\n记录 major、置信度、成本', '#fff5e0', '#c07a12')
box(ax, 0.3, 6.4, 3.5, 2.0, '一次跨模态对应',
    '主侧角点/边描述子与另一侧\n兼容图匹配 → 对应集合 C_k\n→ 相似假设 H_k (Umeyama)\n→ 重新投影/验证带', '#e8f1fb', '#2f6fb0')
box(ax, 4.2, 6.4, 3.5, 2.0, '状态更新 S_k, T_k',
    'H_k 条件化:\nT→S 验证 source 边状态\nR→T 过滤/补全 target 边\n重建角点 J + 更新 descriptor\n记录 ancestry/轮次', '#eaf6ea', '#3b8a4a')
box(ax, 0.3, 3.7, 7.4, 2.1, '迭代控制 k=1..K (K=2, 固定预算)',
    'H_k 更新自建 pose；S_k, T_k 作为下一 block 输入\n对比: 固定 K=1/2/3；固定 major(RGB/depth) vs 自适应质量门控\n防自确认: 记录每轮新原始观测祖先/留出块；不把自产 prior 当新观测', '#f3eaf7', '#7a4a9c')
box(ax, 0.3, 0.9, 7.4, 2.15, '输出与评测',
    '最终 S_K, T_K, H_K, blocks 日志 (major/对应数/inlier/耗时)\n离线: RRE/RTE/IR/IN/FMR/RR + edge clutter/recall + FPS\n重点问题: 循环是否真的改善 pose/edge/对应，\n还是只增加计算/自确认', '#fdeaea', '#b23b3b')
arr(ax, 4.0, 11.10, 4.0, 10.7); arr(ax, 4.0, 8.85, 2.05, 8.45); arr(ax, 4.0, 8.85, 5.95, 8.45)
arr(ax, 2.05, 6.35, 2.05, 5.85); arr(ax, 5.95, 6.35, 5.95, 5.85)
arr(ax, 4.0, 3.65, 4.0, 3.1)
# loop arrow
ax.annotate('', xy=(0.05, 9.2), xytext=(0.05, 4.7),
            arrowprops=dict(arrowstyle='-|>', color='#b23b3b', lw=1.5, connectionstyle='arc3,rad=-0.25'))
ax.text(-0.12, 6.9, 'k+1', color='#b23b3b', fontsize=9, rotation=90, va='center')

# ---------- C: Nested (dual branch as block in cycle) ----------
ax = axes[2]
ax.set_title('C. 循环嵌套双分支（Dual Branch = 一个 Block）', fontsize=12.5, fontweight='bold')
box(ax, 0.3, 11.15, 7.4, 1.4, '初始状态 S0, T0 (自建结构)',
    'Source SAM3+DA3 描述子/角点；Target 深度平面重建边/角点\n自建结构匹配 → 初始 H0；无 FreeReg 分支', '#eee', '#555')
box(ax, 0.3, 7.55, 7.4, 3.1, 'Cycle k Block: 双分支并行（作为 1 个跨模态对应 block）',
    'Inner Branch RGB-major:  source 主体 → 匹配 → H_rgb + Corr_rgb → 更新 target 边\n'
    'Inner Branch Depth-major: target 主体 → 反向匹配 → H_depth + Corr_depth → 更新 source 边\n'
    'Merge: ancestry 去重合并 Corr_k / H_k（防止同源双票）\n'
    'State update: S_k, T_k 更新边/角点/descriptor，H_k 更新\n'
    '可配置: 单/双分支开关、major 自适应、每轮是否更新 pose',
    '#e8f1fb', '#2f6fb0')
box(ax, 0.3, 4.6, 7.4, 2.15, '外部循环 k=1..K (固定 K=2)',
    '若选 Dual-only 则 K=1（退化为 A）\n若关掉一条 inner branch 则退化为 B (单 block major)\n对比: A vs B vs C 在相同输入/块数/候选/阈值预算下\n记录每轮 state delta/correspondence 新增唯一祖先/耗时', '#f3eaf7', '#7a4a9c')
box(ax, 0.3, 1.1, 7.4, 2.65, '评测与消融矩阵',
    'C vs A vs B: edge F1/clutter, correspondence IR/IN/FMR,\nRRE/RTE/RR (GT 仅离线), FPS/耗时\n消融: (i) RGB-only / Depth-only (ii) dual inners (iii) K=1/2\n(iv) 主侧自适应 vs 固定 (v) ancestry 去重 on/off\n预期: C 在源/目标信噪比不对称时可自适应，\n需证明优于 A/B 且无循环自确认', '#fdeaea', '#b23b3b')
arr(ax, 4.0, 11.10, 4.0, 10.7)
arr(ax, 4.0, 7.5, 4.0, 6.8)
arr(ax, 4.0, 4.55, 4.0, 3.8)
ax.annotate('', xy=(0.05, 8.6), xytext=(0.05, 5.6),
            arrowprops=dict(arrowstyle='-|>', color='#b23b3b', lw=1.5, connectionstyle='arc3,rad=-0.25'))
ax.text(-0.12, 6.9, 'k+1', color='#b23b3b', fontsize=9, rotation=90, va='center')

fig.suptitle('三种跨模态架构候选：A 双分支并行 / B 跨模态循环（单块） / C 循环内嵌双分支（统一实验矩阵）',
             fontsize=15, fontweight='bold', y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(OUT, dpi=125, bbox_inches='tight')
print('saved', OUT)
