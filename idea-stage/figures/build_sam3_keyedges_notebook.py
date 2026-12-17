"""Build + execute SAM3 GPT key-structural-edge prompt notebook and redraw target figure."""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/sam3_key_edge_prompt_probe.ipynb'
nb = nbf.v4.new_notebook(); cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# GPT“关键结构边缘”提示词 + SAM3（pair1 RGB）与第三次重绘

对照实验：询问 GPT 视觉模型：
> “这张图中能分割出什么关键结构边缘？给我一个提示词表”

GPT 返回：`["table", "wall", "whiteboard", "chair", "computer desk", "monitor", "floor", "water bottle"]`。

用这 8 个 prompt 重跑本地 SAM3（不训练、无 GT）：
- 新增 `wall`（左右墙区域）、`floor`（地面区域），可得到墙面交线/墙-地/桌-墙等区域边界候选；
- 不再出现电线、插座、踢脚线、显示器支架等细小/点云不显著部件；
- 去重后重绘 `idea-stage/figures/key_structure_edge_target.png`。

注意：target 侧无色点云/深度不能直接跑 RGB SAM3；这里仍作为 source 侧结构候选与目标定义。
"""))

cells.append(nbf.v4.new_code_cell(r"""import json, numpy as np, cv2
from pathlib import Path
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage as ndi
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
ROOT = Path('/home/data/return/paper_exam/FreeReg')
out = ROOT / 'output/freereg_biedge/sam3_pair1_keyedges'
meta = json.load(open(out / 'sam3_meta.json'))
masks_all = np.load(out / 'sam3_masks.npz')['masks']
rgb = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
H, W = rgb.shape[:2]
print('prompts:', meta['prompts'])
print('SAM3 key-edge run: load %.2fs image %.2fs prompts %.2fs | raw detections %d' % (
    meta['t_load_s'], meta['t_image_s'], meta['t_prompts_s'], len(meta['detections'])))
det = meta['detections']
# dedup IoU/containment >0.6 keep higher score
order = np.argsort([-d['score'] for d in det]); keep = []
for i in order:
    mi = masks_all[i]
    if mi.sum() < 200: continue
    dup = False
    for j in keep:
        mj = masks_all[j]
        inter = (mi & mj).sum(); union = (mi | mj).sum()
        if inter / max(union, 1) > 0.6 or inter / max(min(mi.sum(), mj.sum()), 1) > 0.6:
            dup = True; break
    if not dup: keep.append(int(i))
keep = sorted(keep)
masks = masks_all[keep]; det = [det[i] for i in keep]
print('unique masks:', len(keep))
for d in det:
    print('  %-14s score %.2f area %6d' % (d['prompt'], d['score'], d['area']))
"""))

cells.append(nbf.v4.new_code_cell(r"""# overview + contours + major polygon corners
REGION = {'wall', 'floor'}
palette = plt.cm.tab10(np.linspace(0, 1, 10))[:, :3]
ov = rgb.astype(float) / 255.0
boundary = np.zeros((H, W), bool)
polys = []
for i, (m, d) in enumerate(zip(masks, det)):
    col = palette[i % 10]
    ov[m] = 0.55 * ov[m] + 0.45 * col
    boundary |= m & ~ndi.binary_erosion(m, iterations=1)
    u8 = (m.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    per = cv2.arcLength(c, True)
    major = cv2.approxPolyDP(c, max(3.0, 0.025 * per), True).reshape(-1, 2)
    polys.append(dict(i=i, name=d['prompt'], score=d['score'], area=int(m.sum()),
                      contour=c.reshape(-1, 2), major_polygon=major,
                      region=(d['prompt'] in REGION)))

fig, ax = plt.subplots(1, 2, figsize=(18, 8.5))
ax[0].imshow(rgb); ax[0].set_title('pair1 source RGB'); ax[0].axis('off')
ax[1].imshow(ov)
ys, xs = np.nonzero(boundary); ax[1].scatter(xs, ys, s=0.35, c='white', alpha=0.85)
for p in polys:
    x0, y0 = p['contour'].min(0)
    col = '#a9e7ff' if p['region'] else 'white'
    ax[1].text(x0 + 4, max(18, y0 + 18), '%s %.2f' % (p['name'], p['score']),
               color='black', fontsize=8, bbox=dict(fc=col, alpha=0.78, ec='none', pad=1))
ax[1].set_title('SAM3 + GPT“关键结构边缘”提示词：物体 + wall/floor 区域 mask'); ax[1].axis('off')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/sam3_keyedges_pair1_overview.png', dpi=140, bbox_inches='tight')
plt.show()
print('objects:', sum(not p['region'] for p in polys), '| regions:', sum(p['region'] for p in polys))
print('major corners: objects %d, regions %d' % (
    sum(p['n_major_corners'] if 'n_major_corners' in p else len(p['major_polygon']) for p in polys if not p['region']),
    sum(len(p['major_polygon']) for p in polys if p['region'])))
"""))

cells.append(nbf.v4.new_code_cell(r"""# redraw target figure using GPT key-edge prompts (no cables/outlets/baseboards)
B = '#ff2d55'; CAND = '#00d4ff'; J = '#ffd60a'
fig, ax = plt.subplots(figsize=(16, 12))
ax.imshow(rgb); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
# draw region masks first (cyan dashed/thin), then object contours red
for p in sorted(polys, key=lambda q: (not q['region'])):
    cont = np.asarray(p['contour'], float)
    if len(cont) < 2: continue
    if p['region']:
        ax.plot(cont[:, 0], cont[:, 1], color='black', lw=3.2, alpha=0.35, ls=(0, (5, 3)), zorder=3)
        ax.plot(cont[:, 0], cont[:, 1], color=CAND, lw=1.5, ls=(0, (5, 3)), zorder=4)
        maj = np.asarray(p['major_polygon'], float)
        ax.scatter(maj[:, 0], maj[:, 1], s=45, c=J, edgecolors='black', linewidths=0.5, zorder=7)
    else:
        ax.plot(cont[:, 0], cont[:, 1], color='black', lw=5.2, alpha=0.5, zorder=5)
        ax.plot(cont[:, 0], cont[:, 1], color=B, lw=2.3, zorder=6)
        maj = np.asarray(p['major_polygon'], float)
        ax.scatter(maj[:, 0], maj[:, 1], s=85, c=J, edgecolors='black', linewidths=0.9, zorder=8)
handles = [
    Line2D([0], [0], color=B, lw=2.6, label='物体外轮廓 → B 遮挡/轮廓边候选'),
    Line2D([0], [0], color=CAND, lw=1.8, ls=(0, (5, 3)),
           label='wall/floor 区域边界 → C 折棱 / 墙面交线候选'),
    Line2D([0], [0], marker='o', color=J, markerfacecolor=J, markeredgecolor='black',
           markersize=9, lw=0, label='mask 轮廓主顶点 → 候选角点 J'),
]
ax.legend(handles=handles, loc='upper left', fontsize=10, framealpha=0.65,
          facecolor='black', labelcolor='white', edgecolor='white')
ax.text(0.012, 0.015,
        '说明：GPT 改为询问“关键结构边缘”后，提示词表为 table/wall/whiteboard/chair/computer desk/\n'
        'monitor/floor/water bottle；SAM3 不再分割电线/插座等细小纹理，并新增 wall/floor 区域边界。\n'
        'C 折棱仍需深度/法向 dihedral 验证；target 无色点云不能直接用 RGB SAM3，本图不手画边。',
        transform=ax.transAxes, fontsize=9.0, color='white', va='bottom', ha='left', linespacing=1.45,
        bbox=dict(boxstyle='round,pad=0.45', fc='black', ec='white', alpha=0.62, lw=0.8))
ax.set_title('GPT“关键结构边缘”提示词 + SAM3 重绘：物体轮廓 B + wall/floor 区域边界 C 候选 + 角点 J',
             fontsize=12, weight='bold')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/sam3_keyedges_pair1_target.png', dpi=150, bbox_inches='tight')
fig.savefig(ROOT / 'idea-stage/figures/key_structure_edge_target.png', dpi=150, bbox_inches='tight')
fig.savefig(ROOT / 'idea-stage/figures/key_structure_edge_target_on_rgb.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 对比结论

- 第一次 GPT 问“能分割出什么” → 提示词表包含 cable×8、power outlet×3、baseboard×3、monitor stand、whiteboard frame 等，SAM3 47 raw → 26 unique；很多细线/小纹理在稀疏 target 点云中不可见或没有结构意义，容易污染配对。
- 第二次 GPT 问“能分割出什么关键结构边缘” → 提示词表 8 个高层结构/区域词，SAM3 11 raw → 10 unique（table/whiteboard/chair/computer desk/monitor/water bottle + wall×2 + floor）；没有电线/插座/踢脚线/支架，且 wall/floor 区域边界提供墙面交线/区域边界候选。
- 但 wall/floor 是区域 mask，其轮廓中混合了与前景物体的遮挡边界和真正的折棱/墙-地交点；仍需深度法向 dihedral 与 raw 点验证来区分 C 与 B，不能直接把区域 mask 边界全部当 C。
- 目标图已更新为更高层、更稀疏的结构边界候选；更符合稀疏点云配准需要的关键结构。
"""))

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, NB)
print('written', NB)
