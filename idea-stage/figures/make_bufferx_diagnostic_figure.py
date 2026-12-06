"""Generate the v2 A/B/C/C-fixed inference-flow figure for the BUFFER-X diagnostic.

Shows the actual input processing that v1 omitted: shared voxel/radius,
patch sampling with padding, centering, PCA reference axis, division by radius,
keypoint feature transfer, branch normalization, and metric coordinates at the solver.
Ground truth is only connected to the independent scoring process.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]

W, H = 23.0, 11.2
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, text, fc="#ffffff", ec="#333333", fs=7.6, lw=1.1, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw, zorder=2, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, fontweight="bold" if bold else "normal")


def arrow(p1, p2, color="#333333", lw=1.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=9,
                                 lw=lw, color=color, linestyle=ls, zorder=1,
                                 shrinkA=1.5, shrinkB=1.5))


ax.text(0.2, H - 0.28, "BUFFER-X 诊断的实际推理流程（无训练；真值只进独立评分）",
        fontsize=14, fontweight="bold", ha="left")
ax.text(0.2, H - 0.58,
        "所有臂共享关键点、扩散特征、掩码、融合权重、互选、剪枝与求解；只改几何分支的输入处理与描述子。"
        "求解始终用米制坐标；局部归一化坐标只用于 Mini-SpinNet。",
        fontsize=7.8, color="#555555", ha="left")

PW = 5.35
cols = [
    dict(x=0.20, name="A  当前基线", sub="固定体素 FCGF + 扩散特征",
         accent="#333333", kind="fcgf"),
    dict(x=5.90, name="B  只换体素策略", sub="BUFFER-X 共享自适应 v + 原 FCGF",
         accent="#1f7a3f", kind="adaptive_fcgf"),
    dict(x=11.60, name="C  完整 BUFFER-X 输入处理", sub="共享 v/r + 冻结 Mini-SpinNet 32 维",
         accent="#b36b00", kind="bufferx"),
    dict(x=17.30, name="C-fixed  固定体素/半径", sub="同一 Mini-SpinNet，固定 v/r",
         accent="#8e44ad", kind="fixed_bufferx"),
]

for c in cols:
    x, kind = c["x"], c["kind"]
    ax.add_patch(FancyBboxPatch((x, 0.28), PW, 10.05,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="none", ec=c["accent"], lw=1.4, ls="--", zorder=0))
    ax.text(x + PW / 2, 10.02, c["name"], ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(x + PW / 2, 9.72, c["sub"], ha="center", va="center", fontsize=7.4, color="#555555")

    # input
    box(x + 0.15, 8.85, PW - 0.30, 0.62,
        "源 RGB → 预测深度 → 伪点云；目标深度 → 点云\n"
        "关键点 = 扩散特征网格坐标（1408，三臂同一集合）",
        fc="#eef4ff", fs=7.2)
    arrow((x + 0.95, 8.85), (x + 0.95, 8.15))
    arrow((x + 4.40, 8.85), (x + 4.40, 8.15))

    # geometry row
    gy, gh = 6.95, 1.20
    if kind == "fcgf":
        box(x + 0.90, gy, PW - 1.80, gh,
            "FCGF\n固定体素：室内 0.025 m / KITTI 0.3 m\n逐点 32 维", fc="#ffffff", fs=7.4)
        desc_x = x + 0.90
    elif kind == "adaptive_fcgf":
        box(x + 0.15, gy, 2.05, gh,
            "共享自适应 v\n较密一片云估计\n源/目标同一 v", fc="#e8f7ee", ec="#1f7a3f", fs=7.0)
        box(x + 2.35, gy, PW - 2.50, gh,
            "FCGF\n用 v 稀疏量化\n逐点 32 维", fc="#e8f7ee", ec="#1f7a3f", fs=7.2)
        arrow((x + 2.20, gy + gh / 2), (x + 2.35, gy + gh / 2))
    else:
        fixed = (kind == "fixed_bufferx")
        box(x + 0.15, gy, 2.05, gh,
            ("固定 v / r_m\n官方预训练配置" if fixed else
             "共享 v + 密度半径 r_m\n较密一片云估计\n源/目标同一组"),
            fc=("#f4ecf7" if fixed else "#fff1d6"),
            ec=("#8e44ad" if fixed else "#b36b00"), fs=6.9)
        box(x + 2.35, gy, PW - 2.50, gh,
            "patch：打乱点序 + ball query；最后槽位强制中心点\n"
            "PCA 最小轴为 z（is_aligned_to_global_z=False）\n"
            "坐标除以 r → 冻结 Mini-SpinNet → 32 维",
            fc=("#f4ecf7" if fixed else "#fff1d6"),
            ec=("#8e44ad" if fixed else "#b36b00"), fs=6.5)
        arrow((x + 2.20, gy + gh / 2), (x + 2.35, gy + gh / 2))

    # keypoint transfer / mask
    ty, th = 6.25, 0.45
    transfer = kind in ("fcgf", "adaptive_fcgf")
    box(x + 0.55, ty, PW - 1.10, th,
        ("体素特征→关键点最近邻转移 + 前向有效掩码" if transfer else
         "关键点直接输出 32 维（不做额外转移）+ 前向掩码"),
        fc="#f7f7f7", fs=6.6)
    arrow((x + PW / 2, gy), (x + PW / 2, ty + th))

    # diffusion
    dy, dh = 5.30, 0.62
    box(x + 0.15, dy, 2.15, dh, "SD1.5/ControlNet\n冻结扩散特征", fc="#eef4ff", fs=6.9)
    box(x + 2.45, dy, PW - 2.60, dh, "逐对 PCA\n3 层 × 128 = 384 维", fc="#eef4ff", fs=7.0)
    arrow((x + 2.30, dy + dh / 2), (x + 2.45, dy + dh / 2))
    # diffusion is fed by the source RGB; geometry is a separate parallel branch
    ax.text(x + 0.20, dy + dh + 0.12, "源 RGB 并行送入扩散分支（不经过几何分支）", fontsize=5.4, color="#666666")

    # branch norm + concat
    cy, ch = 4.45, 0.62
    box(x + 0.55, cy, PW - 1.10, ch,
        "分支归一化 + 拼接 384 + 32 = 416", fc="#f2f2f2", fs=7.4, bold=True)
    arrow((x + 4.40, dy), (x + 4.40, cy + ch))
    arrow((x + PW / 2, ty), (x + PW / 2, cy + ch))

    # matching / pruning / solver
    y1, h1 = 3.60, 0.52
    y2 = 2.88
    y3, h3 = 1.95, 0.60
    box(x + 0.55, y1, PW - 1.10, h1, "双向互最近邻（一对一硬边）", fc="#ffffff", fs=7.2)
    box(x + 0.55, y2, PW - 1.10, h1, "τ = 0.3 尺度剪枝", fc="#ffffff", fs=7.2)
    box(x + 0.55, y3, PW - 1.10, h3,
        "τ 剪枝用两侧米制 xyz；PnP 用源像素坐标\n+ 目标米制点 + 内参；非归一化坐标",
        fc="#ffffff", fs=6.6)
    arrow((x + PW / 2, cy), (x + PW / 2, y1 + h1))
    arrow((x + PW / 2, y1), (x + PW / 2, y2 + h1))
    arrow((x + PW / 2, y2), (x + PW / 2, y3 + h3))

    # output + scoring
    oy, oh = 1.20, 0.48
    box(x + 1.05, oy, PW - 2.10, oh, "输出 SE(3) 位姿", fc="#d9ead3", fs=8.2, bold=True)
    arrow((x + PW / 2, y3), (x + PW / 2, oy + oh))
    sy, sh = 0.50, 0.42
    box(x + 0.35, sy, PW - 0.70, sh, "独立评分：真值位姿/深度只在此处", fc="#fce5cd",
        ec="#b45f06", fs=6.6, ls="--")
    arrow((x + PW / 2, oy), (x + PW / 2, sy + sh), color="#b45f06", ls="--")

# bottom controls note
ax.text(0.2, 0.10,
        "对照：C-zero = C 的几何分支置零；C-shuffle = C 的描述子在样本间打乱。二者用于检查收益是否只是“减少原几何干扰”或“多一个 32 维分支”。"
        "A/B/C/C-fixed 的差异只在几何分支；C−B 不叫“描述子单独收益”。",
        fontsize=6.9, color="#333333", ha="left")

fig.savefig("idea-stage/figures/bufferx_diagnostic_20261204.png", dpi=220, bbox_inches="tight")
print("saved idea-stage/figures/bufferx_diagnostic_20261204.png")
