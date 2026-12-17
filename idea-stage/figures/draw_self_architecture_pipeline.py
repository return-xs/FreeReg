"""Flowchart: self-built training-free structure registration architecture (no FreeReg branch)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = Path('/home/data/return/paper_exam/FreeReg/idea-stage/figures/self_architecture_pipeline.png')
fig, ax = plt.subplots(figsize=(16.5, 12.5)); ax.set_xlim(0, 16.5); ax.set_ylim(0, 12.8); ax.axis('off')
ax.text(8.25, 12.45, '自建 Training-Free 结构配准架构（无 FreeReg 分支/无缓存对应/无 A 臂姿态）',
        ha='center', fontsize=15, fontweight='bold')

def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.15',
                                facecolor=fc, edgecolor=ec, linewidth=1.5))
    ax.text(x + 0.18, y + h - 0.12, title, fontsize=11.5, fontweight='bold', color=ec, va='top')
    ax.text(x + 0.18, y + h - 0.52, body, fontsize=9.1, color='#222', va='top', linespacing=1.30)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=16,
                                 linewidth=1.6, color='#555'))

box(0.4, 10.25, 7.6, 1.85, 'Stage 1  Source 结构模块（自建）',
    '输入: source RGB + DA3 depth Ds + Ks + GPT关键结构边缘词表(离线缓存)\n'
    'SAM3 开放词表分割 → 每 prompt 最佳 mask/轮廓\n'
    '轮廓多边形近似 + DA3 深度反投影 → 3D 结构角点 (x, dirs, angles, type=B)\n'
    '仅用原始 RGB/SAM3/DA3；不用 FreeReg 特征/权重/缓存对应',
    '#e8f1fb', '#2f6fb0')
box(8.5, 10.25, 7.6, 1.85, 'Stage 2  Target 深度结构模块（自建）',
    '输入: target raw sparse depth + Kt\n'
    '局部深度包络 near 点 → 两层 RANSAC 平面 (depth-residual core 归属)\n'
    '→ 平面重建深度 D_rec + 标签 L + B/C/P 边 + 交点角点 J\n'
    'provenance: raw inlier 祖先/重建来源分离；不读 GT/RGB',
    '#eaf6ea', '#3b8a4a')

box(0.4, 7.75, 15.7, 1.95, 'Stage 3  自建结构匹配 + 多峰尺度 + 全局位姿/尺度假设（替代 FreeReg A 臂）',
    'source 3D 角点 CS (32) + target 3D 角点 CT (47) → 兼容图（类型/角度/归一化距离/帧角）\n'
    '成对距离比 → 多峰尺度分布 (pair1 peak≈0.878) → RANSAC 三元组 + Umeyama 相似假设 T=sR x+t\n'
    'pair1 自建首位假设：s≈0.989, inliers=11；离线诊断(仅GT评测)：RRE≈5.95°, RTE≈0.20m；pose solve ≈4.95s\n'
    '不做“只信 A 臂/初始位姿”；保留多假设列表供后续验证',
    '#fff5e0', '#c07a12')

box(0.4, 5.2, 7.6, 2.15, 'Stage 4  T→S：target 几何 → 验证/定位 source 边',
    'source SAM3 轮廓（去图像边界、投影入 target 视野）\n'
    '→ 自建 T=sR x+t 投影到 target；检查 target skeleton 8px 支持 + target 深度一致性\n'
    '状态: geometry_supported / geometry_supported_depth_conflict /\n'
    '       depth_consistent_no_boundary / not_visible_in_target / unsupported\n'
    'source RGB 法向梯度亚像素残差 r_loc（记录不用于硬门控）',
    '#e8f1fb', '#2f6fb0')
box(8.5, 5.2, 7.6, 2.15, 'Stage 5  R→T：verified source 先验 + target 原始观测 → 优化深度/边',
    'verified source masks/DA3 经自建 T 投影 → target prior boundary\n'
    'source-aware 组件级 protected 合并（法向重拟合）\n'
    '深度: near 层 raw 平面重建保留 + 背景 dense 平滑（completed_upstream）\n'
    '边: B 按 target 观测保留；C/P 按 source 先验带 + raw 平面支撑过滤；重建 J\n'
    '固定 2 轮: T→S → 更新 prior → 同轮 R→T 过滤，防状态错位',
    '#f3eaf7', '#7a4a9c')

box(0.4, 2.15, 15.7, 2.35, 'Stage 6  评测与消融（GT 仅独立离线评测；不进入方法）',
    '当前 pair1 条件原型：B0 单侧 target 111边/47J；B1 固定背景 hybrid 75；B2 +source-aware merge 144；B3 完整自建 76边(B20/C33/P23)/35J\n'
    '自建 pose vs FreeReg A 臂对照（离线）：自建 5.95°/0.20m/s=0.989/4.95s；A 臂(已弃用) 3.90°/0.144m/0.33s\n'
    '已知问题：自建 pose 误差仍较大导致部分 source prior 错位/白板误支持；depth 数值提升仍来自 B1 固定背景替换；需多假设验证/位姿精化/空间块留出\n'
    '最终评测: 3DMatch/KITTI_DC/ScanNet 的 IR/IN/FMR/RR/RRE/RTE/FPS（scene-level dev/test，失败计入统计）',
    '#fdeaea', '#b23b3b')

box(0.4, 0.25, 15.7, 1.45, '输出（一条自建架构）',
    '结构边网络 (source verified edges + target B/C/P + J) + 自建尺度/位姿假设 T + provenance + 可复现测试脚本\n'
    '代码: experiments/freereg_biedge/{self_pose.py, depth_plane_target.py, edge_depth_v2.py, cross_modal_loop.py, global_scale_pose.py}',
    '#eaf6ea', '#3b8a4a')
arrow(4.2, 10.2, 4.2, 9.75); arrow(12.3, 10.2, 12.3, 9.75)
arrow(4.2, 7.7, 4.2, 7.4); arrow(12.3, 7.7, 12.3, 7.4)
arrow(4.2, 5.15, 4.2, 4.55); arrow(12.3, 5.15, 12.3, 4.55)
arrow(8.25, 2.1, 8.25, 1.75)
fig.savefig(OUT, dpi=130, bbox_inches='tight'); print('saved', OUT)
