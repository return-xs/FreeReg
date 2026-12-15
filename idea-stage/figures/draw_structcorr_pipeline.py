"""Draw the structural-correspondence I2P pipeline (pose-first, second-order maps)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "idea-stage/figs_structview"
OUT.mkdir(parents=True, exist_ok=True)
SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

W, H = 2600, 1680
BG = (248, 249, 251)
FG = (28, 32, 38)
MUTED = (90, 98, 110)
BLUE = (38, 96, 160)
TEAL = (24, 132, 128)
ORANGE = (196, 108, 28)
RED = (176, 54, 54)
PURPLE = (104, 70, 150)
FILL = (255, 255, 255)

_fonts = {}
def F(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(BOLD if bold else SANS, size, index=2)
    return _fonts[key]

def wrap(draw, text, font, maxw):
    lines = []
    for raw in text.split("\n"):
        cur = ""
        for ch in raw:
            if draw.textlength(cur + ch, font=font) <= maxw or not cur:
                cur += ch
            else:
                lines.append(cur)
                cur = ch
        lines.append(cur)
    return "\n".join(lines)

def box(d, xy, title, body="", color=BLUE, fill=FILL, title_size=24, body_size=18):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, radius=16, fill=fill, outline=color, width=3)
    d.rectangle((x0, y0, x0 + 9, y1), fill=color)
    pad = 16
    d.text((x0 + pad, y0 + 10), title, font=F(title_size, True), fill=color)
    if body:
        body = wrap(d, body, F(body_size), x1 - x0 - 2 * pad)
        d.multiline_text((x0 + pad, y0 + 10 + title_size + 12), body,
                         font=F(body_size), fill=FG, spacing=6)

def arrow(d, p0, p1, color=MUTED, width=3):
    d.line((p0, p1), fill=color, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    L = 13
    for s in (-0.5, 0.5):
        d.line((p1, (p1[0] - L * math.cos(ang + s), p1[1] - L * math.sin(ang + s))),
               fill=color, width=width)

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

d.text((50, 34), "Training-Free 结构对应 I2P：从两侧结构表示到最终位姿", font=F(46, True), fill=FG)
d.text((50, 94), "唯一目标 = 最终位姿（RR / RRE / RTE / FPS）；覆盖率/平面数/候选 F1 只作失败诊断，不作目标",
       font=F(23), fill=MUTED)
d.line((50, 136, W - 50, 136), fill=(210, 214, 220), width=2)

xs = [40, 660, 1280, 1900]
bw = 560
y1, h1 = 170, 280
y2, h2 = 500, 260

# Row 1: left -> right
box(d, (xs[0], y1, xs[0] + bw, y1 + h1), "输入",
    "源 RGB I_s\n源单目深度 D_s（DA3 米制）\n目标无色点云/深度 P_t", BLUE)
box(d, (xs[1], y1, xs[1] + bw, y1 + h1), "第一层数据",
    "深度 D\n透视法向 N\n主曲率 (k1,k2)\n点云坐标 X", BLUE)
box(d, (xs[2], y1, xs[2] + bw, y1 + h1), "第二层结构图（核心研究）",
    "平面安排：平面 → 两面交线（折棱）→ 三面交点（墙角）\n"
    "曲率：shape index、脊/谷线、抛物/脐点\n"
    "不连续：深度/法向跳变、凸/凹折棱\n"
    "区域/骨架：中轴、AO、距离场（候选）", TEAL, title_size=24, body_size=19)
box(d, (xs[3], y1, xs[3] + bw, y1 + h1), "结构图 G=(V,E)",
    "V: 平面 / 折棱 / 交点 / 脊谷段 / 区域\n"
    "E: 邻接、二面角、循环序、曲率/形状属性\n"
    "（侧内先建图，跨侧尚未对应）", TEAL, title_size=24, body_size=19)

# Row 2: right -> left
box(d, (xs[3], y2, xs[3] + bw, y2 + h2), "跨模态对应（training-free）",
    "侧内不变量兼容图（|n_i·n_k|、邻接、二面角、shape index）\n"
    "两对非平行平面 → 只求 R（法向符号枚举）\n"
    "法向一致性扩展；容量关系 φ⊆V_s×V_t", ORANGE, title_size=23, body_size=18)
box(d, (xs[2], y2, xs[2] + bw, y2 + h2), "联合求解",
    "SE(3)：三法向张成 R³ → 求 t\n"
    "Sim(3) 条件分支：rank[M d~]=4 → (t,s)\n"
    "容量重关联 + 鲁棒精化 2–3 次", ORANGE, title_size=23, body_size=18)
box(d, (xs[1], y2, xs[1] + bw, y2 + h2), "位姿与诊断",
    "位姿 / 部分位姿 / 歧义集 / 弃配\n"
    "L_h 保留近最优；U_h 条件信息排序\n"
    "秩/λ_min 硬门；多模态聚类", RED, title_size=23, body_size=18)
box(d, (xs[0], y2, xs[0] + bw, y2 + h2), "评测（只认最终位姿）",
    "RR（多阈值口径）\n中位/均值 RRE、RTE\n灾难率 / FPS", RED, title_size=23, body_size=19)

# Row 1 arrows
for i in range(3):
    arrow(d, (xs[i] + bw, y1 + h1 // 2), (xs[i + 1], y1 + h1 // 2))
# Vertical structural graph -> correspondence
arrow(d, (xs[3] + bw // 2, y1 + h1), (xs[3] + bw // 2, y2), color=TEAL)
# Row 2 arrows right -> left
for i in (3, 2, 1):
    x_from = xs[i]
    x_to = xs[i - 1] + bw
    arrow(d, (x_from, y2 + h2 // 2), (x_to, y2 + h2 // 2), color=ORANGE)

# Bottom band: candidates
box(d, (40, 810, 1740, 1270),
    "第二层结构图候选库（每次只加一种，用最终位姿判定）",
    "① 平面安排：平面/两面交线/三面交点（v0 主线）→ 结构图骨架\n"
    "② Shape index + curvedness：球面/柱面/鞍面分类 → 区域对应\n"
    "③ 脊/谷线（主曲率极值）+ 凸/凹折棱 → 补充平面交线、提供符号\n"
    "④ 法向/深度不连续：遮挡/折棱分类 → 过滤伪边、门控\n"
    "⑤ 中轴/骨架 + 距离场 + AO → 布局骨架、弱纹理对应\n"
    "⑥ 对称/重复检测（法向/深度自相关）→ 多模态/歧义检测\n"
    "⑦ 交点/角点图：折棱端点、三面交点、曲率脐点 → 人眼“关键角点”\n"
    "原则：不用覆盖率/候选 F1 当结论；只看最终 RR/RRE/RTE。",
    PURPLE, title_size=24, body_size=18)

# Bottom right: keypoints + why
box(d, (1780, 810, W - 40, 1035), "关键点/角点（人眼视角）",
    "图像：平面角点、线交点、曲率脐点\n"
    "点云：三面交点、折棱端点、脊谷交点\n"
    "对应：角点图 + 循环序 + 局部结构签名", PURPLE, title_size=22, body_size=17)
box(d, (1780, 1055, W - 40, 1270), "为什么用第二层图",
    "第一层受噪声、尺度、视角影响；\n"
    "第二层结构更接近“物体/房间骨架”，\n"
    "跨模态更稳定，且能提供符号/类型。", PURPLE, title_size=22, body_size=17)

# Footer
d.text((50, 1310), "E0（先做）：平面安排 → 两平面对 R → 三法向 t / rank4 (t,s) → 容量精化 → 位姿；6–8 对跑通，24 对报告 RR/RRE/RTE/FPS。",
       font=F(22, True), fill=FG)
d.text((50, 1355), "E0 之后：②–⑦ 逐项加入，统一用最终位姿评估；任何中间指标只在失败诊断中出现，不单独成实验。",
       font=F(21), fill=MUTED)
d.text((50, 1420), "阈值口径不统一：项目官方 RR=20°/0.5m（ScanNet/3DMatch）、10°/4m（KITTI）；PlanaReLoc 报 10°/0.2m、15°/0.5m、30°/1.0m；5°/0.2m 仅作严格内部口径，不称标准。",
       font=F(19), fill=MUTED)

out = OUT / "structcorr_pipeline.png"
img.save(out)
print("saved", out, img.size)
