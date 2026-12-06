"""Generate the A/B/C inference-flow figure for the BUFFER-X replacement plan.

No training in any arm. Ground truth is only connected to the scoring box.
Each panel is self-contained so the three arms read independently.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]

W, H = 18.0, 10.6
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, text, fc="#ffffff", ec="#333333", fs=8.5, lw=1.2, bold=False, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.07",
                       fc=fc, ec=ec, lw=lw, zorder=2, linestyle=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, fontweight="bold" if bold else "normal")
    return (x, y, w, h)


def arrow(p1, p2, color="#333333", lw=1.2, ls="-"):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11,
                        lw=lw, color=color, linestyle=ls, zorder=1,
                        shrinkA=2, shrinkB=2)
    ax.add_patch(a)


ax.text(0.2, H - 0.30, "实际推理流程：三臂只差几何分支（全程无训练）",
        fontsize=15, fontweight="bold", ha="left")
ax.text(0.2, H - 0.62,
        "计时范围：源 RGB/深度输入 → 描述子 → 拼接 → 互选 → 剪枝 → 求解 → 位姿输出；"
        "模型常驻、同步 CUDA、同分辨率；目标 ≤ 3× 原版 FreeReg。",
        fontsize=8.8, color="#555555", ha="left")

cols = [
    dict(x=0.25, name="A  当前基线", sub="固定体素 FCGF + 冻结扩散特征",
         accent="#333333", adapt=None,
         desc="FCGF\n固定体素 0.025 m\n32 维", desc_fc="#ffffff", desc_ec="#333333",
         tag="", tag_fc="#ffffff"),
    dict(x=6.25, name="B  只做输入适配", sub="BUFFER-X 几何自举 + 原 FCGF",
         accent="#1f7a3f", adapt="BUFFER-X 几何自举\n球度自适应体素 v\n密度感知半径 r",
         desc="FCGF\n32 维", desc_fc="#e8f7ee", desc_ec="#1f7a3f",
         tag="只改输入", tag_fc="#e8f7ee"),
    dict(x=12.25, name="C  输入适配 + 局部描述子", sub="BUFFER-X 自举 + 冻结 Mini-SpinNet",
         accent="#b36b00", adapt="BUFFER-X 几何自举\n球度自适应体素 v\n密度感知半径 r_m",
         desc="冻结 Mini-SpinNet\n(官方 Desc 权重)\n32 维 / 关键点", desc_fc="#fff1d6",
         desc_ec="#b36b00", tag="换描述子", tag_fc="#fff1d6"),
]

PW = 5.45
for c in cols:
    x = c["x"]
    # panel frame
    ax.add_patch(FancyBboxPatch((x, 0.30), PW, 9.05,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="none", ec=c["accent"], lw=1.5, ls="--", zorder=0))
    ax.text(x + PW / 2, 9.05, c["name"], ha="center", va="center",
            fontsize=13, fontweight="bold")
    ax.text(x + PW / 2, 8.72, c["sub"], ha="center", va="center",
            fontsize=8.6, color="#555555")

    # input
    box(x + 0.20, 7.85, PW - 0.40, 0.62,
        "输入：源 RGB → DA3(冻结) → 伪点云；目标深度 → 反投影 → 点云\n"
        "两侧各 1408 个关键点（三臂同一集合）", fc="#eef4ff", fs=8.2)

    # geometry row
    gy, gh = 6.65, 0.78
    if c["adapt"]:
        box(x + 0.20, gy, 2.45, gh, c["adapt"], fc="#e8f7ee", ec="#1f7a3f", fs=7.8)
        box(x + 2.80, gy, PW - 3.00, gh, c["desc"], fc=c["desc_fc"], ec=c["desc_ec"], fs=8.2)
        arrow((x + 2.65, gy + gh / 2), (x + 2.80, gy + gh / 2))
    else:
        box(x + 1.45, gy, PW - 2.90, gh, c["desc"], fc=c["desc_fc"], ec=c["desc_ec"], fs=8.5)

    # input -> geometry and diffusion
    arrow((x + 1.35, 7.85), (x + 1.35, gy + gh))
    arrow((x + 4.10, 7.85), (x + 4.10, gy + gh))

    # diffusion row
    dy, dh = 5.55, 0.65
    box(x + 0.20, dy, 2.45, dh, "SD1.5 / ControlNet\n冻结扩散特征", fc="#eef4ff", fs=8.0)
    box(x + 2.80, dy, PW - 3.00, dh, "逐对 PCA\n3 层 × 128 = 384 维", fc="#eef4ff", fs=8.2)
    arrow((x + 2.65, dy + dh / 2), (x + 2.80, dy + dh / 2))
    arrow((x + 1.35, 7.85), (x + 1.35, dy + dh))

    ax.text(x + PW / 2, 6.47, "几何分支对源、目标各跑一次", ha="center",
            va="center", fontsize=7.6, color="#666666")

    # concat
    cy, ch = 4.70, 0.62
    box(x + 1.00, cy, PW - 2.00, ch, "拼接 384 + 32 = 416 维（源/目标各自）",
        fc="#f2f2f2", fs=8.4, bold=True)
    arrow((x + 4.10, gy), (x + 4.10, cy + ch))
    arrow((x + 4.10, dy), (x + 4.10, cy + ch))

    # matching / pruning / solver
    y1, h1 = 3.82, 0.55
    y2 = 3.05
    y3, h3 = 2.10, 0.62
    box(x + 1.00, y1, PW - 2.00, h1, "双向互最近邻（一对一硬边）", fc="#ffffff", fs=8.3)
    box(x + 1.00, y2, PW - 2.00, h1, "τ = 0.3 尺度剪枝", fc="#ffffff", fs=8.3)
    box(x + 1.00, y3, PW - 2.00, h3, "加权 RANSAC 20 px / 2000\n+ 10→5 精修 + pose_fix",
        fc="#ffffff", fs=8.0)
    arrow((x + PW / 2, cy), (x + PW / 2, y1 + h1))
    arrow((x + PW / 2, y1), (x + PW / 2, y2 + h1))
    arrow((x + PW / 2, y2), (x + PW / 2, y3 + h3))

    # output
    oy, oh = 1.30, 0.52
    box(x + 1.55, oy, PW - 3.10, oh, "输出 SE(3) 位姿", fc="#d9ead3", fs=9, bold=True)
    arrow((x + PW / 2, y3), (x + PW / 2, oy + oh))

    # scoring isolation
    sy, sh = 0.55, 0.50
    box(x + 0.65, sy, PW - 1.30, sh, "独立评测进程：真值位姿/深度只在此处使用",
        fc="#fce5cd", ec="#b45f06", fs=7.6, ls="--")
    arrow((x + PW / 2, oy), (x + PW / 2, sy + sh), color="#b45f06", lw=1.0, ls="--")

ax.text(0.25, 0.08,
        "A：固定体素 FCGF；B：只把 BUFFER-X 的球度体素/密度半径用于 FCGF 输入；"
        "C：在 B 的输入条件下，用冻结 Mini-SpinNet 32 维局部描述子替换 FCGF。"
        "三臂共享同一关键点、扩散特征、互选、剪枝、求解与评分；真值不进入任何前向。",
        fontsize=7.8, color="#333333", ha="left")

fig.savefig("idea-stage/figures/bufferx_replace_20261204.png", dpi=220, bbox_inches="tight")
print("saved idea-stage/figures/bufferx_replace_20261204.png")
