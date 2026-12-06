"""Flow diagram for the UniCorrn native query-decoder / coordinate-regression pre-check."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]

W, H = 16.0, 10.0
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, text, fc="#ffffff", ec="#333333", fs=9, lw=1.2, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, zorder=2, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, fontweight="bold" if bold else "normal")


def arrow(p1, p2, color="#333333", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11,
                                 lw=lw, color=color, linestyle=ls, zorder=1,
                                 shrinkA=2, shrinkB=2))


ax.text(0.2, H - 0.32, "UniCorrn 原生查询解码/坐标回归：前置核查流程（无训练）",
        fontsize=14, fontweight="bold", ha="left")
ax.text(0.2, H - 0.62,
        "只换“查询来源”为允许输入；模型结构、权重、解码器、坐标回归头不动。真值只在独立评分端使用。",
        fontsize=8.6, color="#555555", ha="left")

# inputs
box(0.3, 8.1, 3.0, 0.75, "源 RGB\n(原始图像)", fc="#eef4ff", fs=9)
box(0.3, 6.9, 3.0, 0.75, "目标点云\n(目标观测深度/点云 + 内参)", fc="#eef4ff", fs=8.4)
box(0.3, 5.7, 3.0, 0.85,
    "允许输入查询像素\nFreeReg 扩散网格关键点\n(不读真值/不读源实测深度)", fc="#e8f7ee", ec="#1f7a3f", fs=8.1)

# encoders
box(4.2, 8.05, 2.7, 0.85, "图像编码器\n(冻结)", fc="#ffffff", fs=9)
box(4.2, 6.85, 2.7, 0.85, "点云编码器\n(冻结)", fc="#ffffff", fs=9)
box(7.6, 7.45, 3.0, 1.05, "联合特征编码/上采样\n(冻结)", fc="#fff1d6", ec="#b36b00", fs=8.6)
box(7.6, 5.7, 3.0, 1.05, "查询解码块\n(query decoder)\n(冻结)", fc="#fff1d6", ec="#b36b00", fs=8.6)
box(11.4, 5.7, 3.1, 1.05, "坐标回归头\n+ 置信度头\n(冻结)", fc="#fff1d6", ec="#b36b00", fs=8.6)

arrow((3.30, 8.48), (4.20, 8.48))
arrow((3.30, 7.28), (4.20, 7.28))
arrow((6.90, 8.48), (7.60, 8.10))
arrow((6.90, 7.28), (7.60, 7.70))
arrow((9.10, 7.45), (9.10, 6.75))
arrow((3.30, 6.12), (7.60, 6.12))
arrow((10.60, 6.22), (11.40, 6.22))

# output prediction
box(11.4, 4.25, 3.1, 0.85,
    "回归输出：归一化目标三维点\n→ 反归一化 ×length + centroid\n→ 米制目标三维点", fc="#d9ead3", fs=8.0, bold=True)
arrow((12.95, 5.70), (12.95, 5.10))

# PnP
box(11.4, 3.0, 3.1, 0.80, "PnP-RANSAC（目标点云系→源相机系）\n查询像素 + 米制三维点 + 源内参", fc="#ffffff", fs=7.8)
arrow((12.95, 4.25), (12.95, 3.80))
box(11.4, 1.75, 3.1, 0.70, "输出位姿 SE(3)", fc="#d9ead3", fs=10, bold=True)
arrow((12.95, 3.00), (12.95, 2.45))

# GT scoring isolation
box(11.4, 0.55, 3.1, 0.70, "独立评分：真值位姿/真值对应\n只在此处使用", fc="#fce5cd", ec="#b45f06", fs=7.8, ls="--")
arrow((12.95, 1.75), (12.95, 1.25), color="#b45f06", ls="--")

# forbidden path
box(0.3, 3.4, 4.0, 1.15,
    "原生加载器的 GT 查询\n(深度 + 真值位姿生成的 queries)\n本轮不使用", fc="#f4cccc", ec="#990000", fs=8.2, ls="--")
ax.text(0.3, 3.05, "禁止进入前向：targets / transform / target_pos / img_corr_pixels",
        fontsize=8.0, color="#990000")

# notes
ax.text(0.3, 2.35,
        "锁定：UniCorrn commit 1cc6cc6；原始 Stage2 SHA256 d7e264a…；排除 12scenes/ScanNet/Sun3D/TUM 与 model_best_img2pcd_* 微调权重。\n"
        "冻结：model.eval() + torch.no_grad()；参数 requires_grad_(False)；无优化器。\n"
        "重载：两个独立进程重建 RGB/点云/查询/模型/随机状态，比较 corr_predictions、info、desc、PnP 位姿；abs 1e-5 / rel 1e-4，不过就记“未通过”。",
        fontsize=7.6, color="#333333", ha="left")
ax.text(0.3, 1.35,
        "本轮只做三项前置核查，不跑 48 对/全量/配准指标；前置核查通过不等于原生路径有效。",
        fontsize=8.2, color="#333333", ha="left")

fig.savefig("idea-stage/figures/unicorrn_native_precheck_20261204.png", dpi=220, bbox_inches="tight")
print("saved idea-stage/figures/unicorrn_native_precheck_20261204.png")
