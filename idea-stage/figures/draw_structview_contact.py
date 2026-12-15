"""Compose the four structural-view pilots into one readable contact sheet.

Run:  python idea-stage/figures/draw_structview_contact.py
Out:  idea-stage/structview_contact_sheet.jpg
"""
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/data/return/paper_exam/FreeReg"
FIG = f"{ROOT}/idea-stage/figs_structview"
OUT = f"{ROOT}/idea-stage/structview_contact_sheet.jpg"

SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

BG = "#f6f4ef"
SURFACE = "#fffdf8"
FG = "#1d2426"
MUTED = "#5f6b6b"
LINE = "#d9d4c8"
ACCENT = "#0d6b66"
BAD = "#9b2c2c"
WARN = "#a3511a"
BAD_SOFT = "#f6e0dc"
WARN_SOFT = "#f7e7d6"
ACCENT_SOFT = "#dcefe9"

W = 1600
M = 64
CW = W - 2 * M

_fonts = {}


def F(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(BOLD if bold else SANS, size, index=2)
    return _fonts[key]


def wrap(text, font, maxw):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        trial = cur + ch
        if font.getlength(trial) <= maxw or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def block(d, x, y, text, font, fill, maxw, lh=None, bold=False):
    f = F(font, bold)
    lh = lh or int(font * 1.5)
    for ln in wrap(text, f, maxw):
        d.text((x, y), ln, font=f, fill=fill)
        y += lh
    return y


def card(d, x, y, w, h, fill=SURFACE):
    d.rounded_rectangle([x, y, x + w, y + h], radius=16, fill=fill, outline=LINE, width=2)


def image(d, path, x, y, w):
    im = Image.open(path).convert("RGB")
    h = round(w * im.height / im.width)
    im = im.resize((w, h), Image.LANCZOS)
    canvas.paste(im, (x, y))
    d.rectangle([x, y, x + w, y + h], outline=LINE, width=2)
    return h


canvas = Image.new("RGB", (W, 12000), BG)
d = ImageDraw.Draw(canvas)
y = 56

# ---------------- header ----------------
d.text((M, y), "TRAINING-FREE  ·  NO GT  ·  NO TASK-SPECIFIC TRAINING  ·  2026-12-14",
       font=F(22, True), fill=ACCENT)
y += 46
d.text((M, y), "结构优先配准：窄盆精化", font=F(76, True), fill=FG)
y += 104
y = block(d, M, y, "关键结构边 / 法向是第一性表示；四组 pilot 加 P9 复核，检验它能不能把粗位姿拉回。"
                   "结论先说：结构精化是窄盆局部器——RRE≲1.3° 能拉回，6° 失效。", 31, MUTED, CW, lh=46)
y += 26
d.line([M, y, W - M, y], fill=LINE, width=2)
y += 40

# ---------------- verdict cards ----------------
items = [
    ("P4 · 生成同位姿 RGB", "失败", BAD, BAD_SOFT,
     "冻结深度 ControlNet 生成的是另一个房间；边 F 与光流都不随位姿误差单调。"),
    ("P5 · VGGT 视图归一化", "半成立", WARN, WARN_SOFT,
     "旋转 1.74–6.78° 接近 A 臂；平移尺度恢复失败，RTE 1.42–2.24 m。"),
    ("P6 · 跨视角法向匹配", "弱信号", WARN, WARN_SOFT,
     "纯 DINOv2 法向匹配 5.9–14.3°、0.11–0.37 m；逐对不稳，仍差于 A，但不用 RoMa。"),
    ("P7 · 法向渲染对比", "部分成立", ACCENT, ACCENT_SOFT,
     "修正透视法向后角分单调：A 33.7° < rotY±3 39–41° < rotY±6 46–49°。"),
]
gap = 20
cw = (CW - 3 * gap) // 4
ch = 214
for i, (label, pill, pc, ps, body) in enumerate(items):
    x = M + i * (cw + gap)
    card(d, x, y, cw, ch)
    d.text((x + 22, y + 20), label, font=F(20, True), fill=MUTED)
    pw = d.textlength(pill, font=F(20, True)) + 26
    d.rounded_rectangle([x + 22, y + 52, x + 22 + pw, y + 88], radius=18, fill=ps)
    d.text((x + 35, y + 57), pill, font=F(20, True), fill=pc)
    block(d, x + 22, y + 104, body, 21, FG, cw - 44, lh=32)
y += ch + 26

# red callout
d.rounded_rectangle([M, y, W - M, y + 104], radius=12, fill=WARN_SOFT)
d.rectangle([M, y, M + 6, y + 104], fill=WARN)
d.text((M + 26, y + 18), "桥是局部的：RRE≲1.3° 能稳住，6° 完全失效。",
       font=F(26, True), fill=FG)
block(d, M + 26, y + 56, "法向能纠部分旋转，但也会拉坏好位姿；边 DT 在 pair23 最后一步内回到 A 附近，"
      "却没有净收益；pair0 直接发散。投影方向 bug 已修，旧强表述撤回。", 20, MUTED, CW - 60, lh=28)
y += 150

# ---------------- pipeline ----------------
d.text((M, y), "结构优先流程", font=F(42, True), fill=FG)
y += 62
y = block(d, M, y, "源 RGB / 单目深度 → 结构边；目标米制深度 / 点云 → 3D 结构边；粗位姿 PnP；折棱 PnL；"
                   "验证与弃配。六臂 A/B/C0/C_res/C_sup/D 全部不使用 GT、标注或 oracle。", 22, MUTED, CW, lh=34)
y += 14
h = image(d, f"{FIG}/pipeline.png", M, y, CW)
y += h + 18
d.text((M, y), "绿色 = 源结构边；橙色 = 目标 3D 结构边；结构约束只进入精化与验证，粗位姿仍由点匹配给出。",
       font=F(19), fill=MUTED)
y += 60

# ---------------- edge extraction snapshot ----------------
d.text((M, y), "关键结构边缘提取（ipynb 快照）", font=F(42, True), fill=FG)
y += 60
y = block(d, M, y, "这组图就是 `idea-stage/edge_extraction_vis.ipynb` 的前三节输出：源平面 + 标签边界；"
                   "目标折线 / 遮挡边分离；目标折线在 A 位姿下投影到源图。之前的总览图只放了位姿结果，漏掉了这一步。",
           22, MUTED, CW, lh=34)
y += 14
h = image(d, f"{ROOT}/output/freereg_creasepnp/edgeviz/source_edges.png", M, y, CW)
y += h + 14
d.text((M, y), "源：11 个平面、12004 个二面角≥20° 的边界像素。注意沙发坐垫接缝也被分成多个平面，边界里有平滑面过分割。",
       font=F(19), fill=MUTED)
y += 40
h = image(d, f"{ROOT}/output/freereg_creasepnp/edgeviz/target_edges_split.png", M, y, CW)
y += h + 14
d.text((M, y), "目标：红=折线（9549 px），蓝=遮挡边（1482 px）。折线里仍混有大量过分割边界；加连通面片+两侧支撑后只剩 9 条，"
                "中位残差 4.6–9.7 mm、RMSE 5.5–13.9 mm、偏离 8–22 mm。", font=F(19), fill=MUTED)
y += 40
h = image(d, f"{ROOT}/output/freereg_creasepnp/edgeviz/projection_at_A_pair23.png", M, y, CW)
y += h + 14
d.text((M, y), "A 位姿（1.33°）下目标折线投影（绿）与源边（红）：主要轮廓贴合，但地面/前景有大量散点，"
                "正是 DT 被边密度带偏的原因。", font=F(19), fill=MUTED)
y += 60

# ---------------- salvage / P11 ----------------
d.text((M, y), "E10–E14 salvage：前端可复用，P11 plane_score", font=F(42, True), fill=FG)
y += 60
y = block(d, M, y, "GT-free 审计否掉的是“GT 渲染/人工节点求粗位姿”，不是前端模块。可复用 E21 法向图、"
                   "floor_plane、image/cloud elements、E13 亚像素线、E32 交点、E14 LOO/Umeyama、E54 plane_score；"
                   "作废的是 GT 位姿数字。ScanNet 实测 image/cloud elements：pair23 3/2、pair0 4/0，"
                   "检测四边形直接喂 E13 会退化 → 沙发场景走平面/法向。", 22, MUTED, CW, lh=34)
y += 14
h = image(d, f"{ROOT}/output/freereg_creasepnp/edgeviz/p11_plane_score.png", M, y, CW)
y += h + 14
d.text((M, y), "P11 修正后：pair23 A 0.768 最高；pair0 A 0.751 最高，但 rotY+6(3.07°) 与 tX−0.15(RTE 0.071) "
                "更优却没被选中 → 保守验证器，不是提升器。",
       font=F(19), fill=MUTED)
y += 40
h = image(d, f"{ROOT}/output/freereg_creasepnp/edgeviz/p12_multichannel.png", M, y, CW)
y += h + 14
d.text((M, y), "P12 多通道：pair23 A 的 combined/edge 最高，全局统计与错位边把错误位姿排得更高；pair0 combined 仍 A 最高，"
                "但 edge 单独选 rotY−6（0.180 vs A 0.095）。边消融：B 仅法向+平面（0.893/0.906）也选 A，C 加边（0.631/0.636）仍选 A "
                "→ 当前无边的独立增量；P12 只是实现原型。",
       font=F(19), fill=MUTED)
y += 40
h = image(d, f"{ROOT}/output/freereg_creasepnp/edgeviz/p13_dev.png", M, y, CW)
y += h + 14
d.text((M, y), "P13 修复（surfel/固定支持/分量 Chamfer/方向类型/非循环错位）：pair23 B/C/D/E 全选 A；"
                "pair0 B 选 tz−0.1(RTE 0.215)、C/D/E 选 rotz+3(RRE 8.04)，都劣于 A → 修复仍无效，always-A 最好。",
       font=F(19), fill=MUTED)
y += 40
h = image(d, f"{ROOT}/output/freereg_creasepnp/edgeviz/p13_blind.png", M, y, CW)
y += h + 14
d.text((M, y), "P13 盲评（22 对，15 候选，冻结选择）：A/B/C/D/E/D-local 成功 17/17/19/18/18/17；"
                "D vs B W=3/L=2（净 +1 < 2），A 成功→失败 2/17，未过预注册门槛。控制 B 后 edge_fixed 偏 Spearman +0.030 "
                "→ 边分无法向/平面之外的条件信息。C 的 19 仅诊断（p=0.25）。判定 STOP_D：结构边不作位姿选择/校正。",
       font=F(19), fill=MUTED)
y += 60

# ---------------- P4 ----------------
d.text((M, y), "P4 · 冻结深度 ControlNet 生成的是另一个房间", font=F(42, True), fill=FG)
y += 60
img_w = 760
top = y
h4 = image(d, f"{FIG}/p4_generated_rgb.png", M, top, img_w)
tx = M + img_w + 44
tw = CW - img_w - 44
ty = top
ty = block(d, tx, ty, "七组位姿下，源 RGB 与渲染目标深度送进 depth-ControlNet；生成图合理，但家具和布局与源场景不同。",
           24, FG, tw, lh=38)
ty += 18
rows = [("A", "1.33°", "0.074 m", "0.071", "1.61 px"),
        ("rotY−3", "2.19°", "0.074 m", "0.195", "0.20 px"),
        ("rotY+3", "4.09°", "0.074 m", "0.496", "2.70 px"),
        ("rotY+6", "7.05°", "0.074 m", "0.138", "1.49 px")]
hdr = ["位姿", "RRE", "RTE", "边 F", "光流"]
colx = [0, 150, 260, 380, 480]
for j, htxt in enumerate(hdr):
    d.text((tx + colx[j], ty), htxt, font=F(19, True), fill=MUTED)
ty += 32
d.line([tx, ty - 6, tx + tw, ty - 6], fill=LINE, width=1)
for r in rows:
    for j, v in enumerate(r):
        d.text((tx + colx[j], ty), v, font=F(21, True if j == 0 else False), fill=FG)
    ty += 38
ty += 12
ty = block(d, tx, ty, "最差的 rotY−3 反而有更高的边 F；最好的 A 不是最高分。分数不能用于优化。",
           22, MUTED, tw, lh=34)
ty += 16
ty = block(d, tx, ty, "原因：One-Shot Refiner 的条件是“渲染图 + 参考图 + Gaussian 特征”，冻结 depth-ControlNet 缺了参考条件。",
           22, BAD, tw, lh=34)
y = max(top + h4, ty) + 60

# ---------------- P4b: IP-Adapter ----------------
d.text((M, y), "P4b · 下载 IP-Adapter 后：同类沙发，几何不跟位姿", font=F(42, True), fill=FG)
y += 60
top = y
h4b = image(d, f"{ROOT}/output/freereg_creasepnp/p10_ipadapter_pair23.png", M, top, img_w)
tx = M + img_w + 44
ty = top
ty = block(d, tx, ty, "SD1.5 + depth ControlNet + IP-Adapter（参考图=源 RGB）。no-IP 是“另一个房间”；"
                      "IP 0.8 变成同类沙发，但扶手/坐垫不跟 depth control。", 22, FG, tw, lh=34)
ty += 16
rows = [("A", "0.285", "0.410"), ("rotY−3", "0.302", "0.360"),
        ("rotY+3", "0.246", "0.225"), ("rotY−6", "0.257", "0.261"),
        ("rotY+6", "0.241", "0.250"), ("tX−0.15", "0.238", "0.419"),
        ("tX+0.15", "0.288", "0.454")]
hdr = ["位姿", "no-IP F", "IP 0.8 F"]
colx = [0, 150, 300]
for j, htxt in enumerate(hdr):
    d.text((tx + colx[j], ty), htxt, font=F(19, True), fill=MUTED)
ty += 30
d.line([tx, ty - 6, tx + tw, ty - 6], fill=LINE, width=1)
for r in rows:
    for j, v in enumerate(r):
        d.text((tx + colx[j], ty), v, font=F(21, True if j == 0 else False), fill=FG)
    ty += 32
ty += 10
ty = block(d, tx, ty, "tX+0.15 的 F 最高、rotY+3 低于 A；光流也不随 RRE 单调。"
                      "换错误参考后不是简单复制，但也没有几何对应。", 21, WARN, tw, lh=32)
ty += 12
ty = block(d, tx, ty, "结论：当前 depth ControlNet + 全局 IP 条件没有可靠的位姿判别增量，不能当评分器。"
                      "缺的是参考局部细节与候选几何的对应，不是“有一张参考图”。", 21, BAD, tw, lh=32)
y = max(top + h4b, ty) + 60

# ---------------- P7 ----------------
d.text((M, y), "P7 · 法向渲染：修正透视法向后恢复单调", font=F(42, True), fill=FG)
y += 60
top = y
h7 = image(d, f"{FIG}/p7_normal_render.png", M, top, img_w)
tx = M + img_w + 44
ty = top
ty = block(d, tx, ty, "目标法向在源位姿下渲染，逐像素比较角度。旧图的 9.67° / rotY−6 3.93° 是未用内参的伪法向造成的。",
           24, FG, tw, lh=38)
ty += 18
rows = [("A", "1.33°", "33.66°", "22.1%"),
        ("rotY−3", "2.19°", "38.95°", "22.6%"),
        ("rotY+3", "4.09°", "40.62°", "21.1%"),
        ("rotY−6", "5.09°", "46.14°", "22.1%"),
        ("rotY+6", "7.05°", "48.65°", "19.9%"),
        ("tX−0.15", "1.33°", "43.19°", "22.2%"),
        ("tX+0.15", "1.33°", "44.51°", "20.8%")]
hdr = ["位姿", "RRE", "中位角 (Zoe)", "覆盖"]
colx = [0, 160, 300, 470]
for j, htxt in enumerate(hdr):
    d.text((tx + colx[j], ty), htxt, font=F(19, True), fill=MUTED)
ty += 32
d.line([tx, ty - 6, tx + tw, ty - 6], fill=LINE, width=1)
for r in rows:
    for j, v in enumerate(r):
        d.text((tx + colx[j], ty), v, font=F(21, True if j == 0 else False), fill=FG)
    ty += 36
ty += 12
ty = block(d, tx, ty, "A 最低，|扰动| 越大分越高；DA3 略好（A 32.3°）。但边界像素法向恒 90°，不能当证据。",
           22, MUTED, tw, lh=34)
ty += 16
ty = block(d, tx, ty, "法向对沿平面平移没有切向分量；它能纠部分旋转，不能单独定位平移。",
           22, WARN, tw, lh=34)
y = max(top + h7, ty) + 50

# ---------------- P9 ----------------
d.text((M, y), "P9 · 窄盆：RRE≲1.3° 能拉回，6° 失效", font=F(42, True), fill=FG)
y += 60
y = block(d, M, y, "P9c 先用已知变换自渲染做实现审计：第一版抓到坐标 x/y 写反、支持集随候选变化两个 bug；"
                   "修正后 7 个起点全部精确回到 T0。P9d 再上真实边：多尺度、固定支持集、z-buffer 可见性。",
           22, MUTED, CW, lh=34)
y += 18
p9 = [
    ("P9a · pair23 旋转", "7.05° → 3.36°", "8/8 朝正确方向；四轮最大行程 3.75°，不是全部拉回。"),
    ("P9a · pair0 反例", "3.85° → 6.63°", "roty+3 本已优于 A 6.19°，法向搜索把它拉坏。"),
    ("P9d · 边 DT pair23", "0.164 → 0.082 m", "A 最终变换一致，但轨迹到 0.0637；扰动距 A 1 cm，目标值同 15.95，无净收益。"),
    ("P9d · 边 DT pair0", "A 自己移动 0.29 m", "RRE 6.19°；A 0.209→0.337，tx−0.1 0.114→0.499，全部发散。"),
]
ch3 = 196
for i, (label, num, body) in enumerate(p9):
    x = M + i * (cw + gap)
    card(d, x, y, cw, ch3)
    d.text((x + 22, y + 18), label, font=F(19, True), fill=MUTED)
    d.text((x + 22, y + 50), num, font=F(30, True), fill=FG)
    block(d, x + 22, y + 94, body, 19, FG, cw - 44, lh=28)
y += ch3 + 22
y = block(d, M, y, "shifted-edge 对照在 pair23 上给出更低的 RTE（0.061/0.046）→ 当前 DT 仍被边密度主导，"
                   "身份特异性不足。结构精化只能坐在好的粗位姿之后。", 22, WARN, CW, lh=34)
y += 50

# ---------------- P5 ----------------
d.text((M, y), "P5 · VGGT 视图归一化：旋转可用，平移不可用", font=F(42, True), fill=FG)
y += 60
y = block(d, M, y, "源 RGB + 目标深度伪 RGB → VGGT 相对位姿。旋转接近 A 臂，但平移输出失真："
                   "把 t 置零反而只有 0.152/0.250 m（VGGT 1.42/2.24 m）；track 跨 RGB↔深度模态，PnP 0/8 内点。",
           22, MUTED, CW, lh=34)
y += 12
h5 = image(d, f"{FIG}/p5_vggt.png", M, y, CW)
y += h5 + 18
d.text((M, y), "pair 0   6.78° / 1.42 m   （A：6.19° / 0.209 m）           "
                "pair 23   1.74° / 2.24 m   （A：1.33° / 0.074 m）",
       font=F(23, True), fill=FG)
y += 64

# ---------------- P6 ----------------
d.text((M, y), "P6 · 跨视角法向匹配：可行的结构通道，但不够准", font=F(42, True), fill=FG)
y += 60
y = block(d, M, y, "源法向 + 目标点云法向，各自过 DINOv2，在 token 层做跨视角匹配，再用 PnP 求位姿。"
                   "完全不用 RoMa、不用训练，但逐对不稳且仍差于 A。", 22, MUTED, CW, lh=34)
y += 12
h6 = image(d, f"{FIG}/p6_normal_match.png", M, y, CW)
y += h6 + 18
d.text((M, y), "pair 0   Zoe 10.65°/0.184（9 内点），DA3 14.27°/0.370  ·  "
                "pair 23   Zoe 5.91°/0.172（20 内点），DA3 4.36°/0.107（30 内点）",
       font=F(23, True), fill=FG)
y += 64

# ---------------- mechanism ----------------
d.text((M, y), "机制：结构精化是窄盆局部器", font=F(42, True), fill=FG)
y += 62
mech = [
    ("生成侧", "One-Shot Refiner 需要渲染图 + 参考图 + Gaussian 特征；冻结 depth-ControlNet 缺参考图，生成的是通用室内场景。"),
    ("归一化侧", "VGGT 旋转可用、平移失真（t=0 反而 0.152/0.250 m）；track 跨 RGB↔深度模态，PnP 0/8 内点。"),
    ("表示侧", "旧法向是未用 K 的伪法向；改成透视法向后角分单调。DA3 略优但绝对值仍大；边界像素法向无效。"),
    ("身份侧", "折棱 PnL 与边 DT 在 6° 下都失败；shifted-edge 分数更低 → 当前残差仍被边密度主导。"),
]
ch2 = 238
for i, (label, body) in enumerate(mech):
    x = M + i * (cw + gap)
    card(d, x, y, cw, ch2)
    d.text((x + 22, y + 20), label, font=F(24, True), fill=ACCENT)
    block(d, x + 22, y + 62, body, 21, FG, cw - 44, lh=33)
y += ch2 + 50

# ---------------- plan ----------------
d.text((M, y), "v5.2：分层边 + 可见性 + 多尺度方向 DT", font=F(42, True), fill=FG)
y += 64
plan = [
    ("边分层", "折线、遮挡边、伪边分开；二维标签相邻不等于三维相接，遮挡边视角依赖，伪边丢弃。"),
    ("可见性", "每个候选位姿用完整目标点云 z-buffer；边点投影深度一致才参与。"),
    ("多尺度", "固定目标 3D 边点投影，查询缓存源方向 DT；1/8 覆盖 ~15 px，逐级到 full；方向重投影。"),
    ("冻结验收", "权重/评估点搜索前冻结；出界与失配计代价；固定验收集只做最终判断。"),
    ("验证", "pair0/23 只做开发；20–30 个新场景 pair，先真实 A 起点；输出锁定后统一 GT 评分。"),
]
for i, (label, body) in enumerate(plan):
    yy = y + i * 58
    d.text((M + 8, yy), f"{i+1}. {label}", font=F(24, True), fill=ACCENT)
    block(d, M + 170, yy - 2, body, 23, FG, CW - 170, lh=34)
y += len(plan) * 58 + 18

# pre-registered gates
gates = ("预注册门槛：P9c 审计比较输出变换；固定旋转测仅边 tx/ty/tz；公平消融仅法向/仅边/联合/shuffle；"
         "再做候选选择（A+12 扰动+≤2 粗匹配备选，比较原选择/简单门控/空间留出验证/错位边），"
         "30–50 对、至少 3 个新场景，报全体 RR/RRE/RTE、尾部、非回退、跨 seed、pair/s。"
         "只有选择器胜过 A 和简单门控，才做小信任域更新。λ=1，0.5/2 仅敏感性。")
gh = 170
d.rounded_rectangle([M, y, W - M, y + gh], radius=12, fill=WARN_SOFT)
d.rectangle([M, y, M + 6, y + gh], fill=WARN)
block(d, M + 26, y + 20, gates, 22, FG, CW - 60, lh=34)
y += gh + 34

# blocker
d.rounded_rectangle([M, y, W - M, y + 132], radius=12, fill=ACCENT_SOFT)
d.rectangle([M, y, M + 6, y + 132], fill=ACCENT)
d.text((M + 26, y + 18), "需要的外部权重", font=F(24, True), fill=ACCENT)
block(d, M + 26, y + 56,
      "One-Shot Refiner 联合模型 / refiner checkpoint（未发布）；或 NoPoSplat / pixelSplat / MASt3R / Cosmos 的参考条件式 NVS 权重。"
      "CGenReg 代码已就绪，权重未下载。", 21, FG, CW - 60, lh=32)
y += 132 + 36

d.text((M, y), "图与原始结果：output/freereg_creasepnp/    ·    报告：idea-stage/STRUCTURAL_VIEW_RESEARCH_20261214.md",
       font=F(18), fill=MUTED)
y += 40

canvas = canvas.crop((0, 0, W, min(y, 12000)))
canvas.save(OUT, quality=92, optimize=True)
print("saved", OUT, canvas.size)
