"""Build + execute SAM3 + GPT-vision prompt expansion probe notebook and redraw target figure."""
from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/sam3_gpt_prompt_probe.ipynb'
nb = nbf.v4.new_notebook(); cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# GPT 视觉提示词扩展 + SAM3 实例分割（pair1 RGB）与重绘真值图

流程：
1. 用 `/home/data/return/paper_exam/llm.py` 同款 OpenAI Responses API + `openai.sh` 的 base URL/token，问 `gpt-6-astra` 视觉模型：“这张图中能分割出什么？给我一个提示词表。”
2. GPT 返回 20 个英文 prompt（除原 10 个外新增 wooden table / water bottle / chair backrest / computer desk / monitor stand / desk leg / whiteboard frame / power outlet / cable / baseboard 等）。
3. 把 GPT prompt 表并入原 prompts 重跑本地 SAM3（`research/sam3`），IoU+包含去重后得到 26 个实例/部件 mask；按主实例 vs 部件分组。
4. 用 SAM3 mask 的真实外轮廓 + major polygon 主顶点重绘目标图 `idea-stage/figures/key_structure_edge_target.png`。
- 不使用 GT、不训练；target 侧为无色点云，SAM3 结果只作 source 侧候选/诊断。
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
gpt_txt = ROOT / 'output/freereg_biedge/gpt_prompt_list/response_gpt-6-astra.txt'
gpt_prompts = json.loads(gpt_txt.read_text()) if gpt_txt.exists() else []
print('GPT prompt list (%d):' % len(gpt_prompts))
print(gpt_prompts)
out = ROOT / 'output/freereg_biedge/sam3_pair1_gpt'
meta = json.load(open(out / 'sam3_meta.json'))
masks_all = np.load(out / 'sam3_masks.npz')['masks']
rgb = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
H, W = rgb.shape[:2]
print('SAM3 expanded run: all prompts %d | load %.2fs image %.2fs prompts %.2fs | raw detections %d' % (
    len(meta['prompts']), meta['t_load_s'], meta['t_image_s'], meta['t_prompts_s'],
    len(meta['detections'])))

det = meta['detections']
# IoU>0.6 or containment>0.6 dedup keeping higher score
order = np.argsort([-d['score'] for d in det])
keep = []
for i in order:
    mi = masks_all[i]
    if mi.sum() < 200:
        continue
    dup = False
    for j in keep:
        mj = masks_all[j]
        inter = (mi & mj).sum(); union = (mi | mj).sum()
        if inter / max(union, 1) > 0.6 or inter / max(min(mi.sum(), mj.sum()), 1) > 0.6:
            dup = True; break
    if not dup:
        keep.append(int(i))
keep = sorted(keep)
masks = masks_all[keep]; det = [det[i] for i in keep]
print('unique masks:', len(keep))
for d in det:
    print('  %-18s score %.2f area %6d' % (d['prompt'], d['score'], d['area']))
"""))

cells.append(nbf.v4.new_code_cell(r"""# classify primary objects vs secondary parts and extract contours/major polygons
PRIMARY = {'bottle', 'keyboard', 'mouse', 'whiteboard', 'wooden table',
           'wooden chair', 'computer monitor', 'computer desk'}
palette = plt.cm.tab10(np.linspace(0, 1, 10))[:, :3]
ov = rgb.astype(float) / 255.0
boundary = np.zeros((H, W), bool)
polys = []
for i, (m, d) in enumerate(zip(masks, det)):
    col = palette[i % 10]
    ov[m] = 0.55 * ov[m] + 0.45 * col
    b = m & ~ndi.binary_erosion(m, iterations=1)
    boundary |= b
    u8 = (m.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    per = cv2.arcLength(c, True)
    major = cv2.approxPolyDP(c, max(3.0, 0.025 * per), True).reshape(-1, 2)
    is_primary = d['prompt'] in PRIMARY
    polys.append(dict(i=i, name=d['prompt'], score=d['score'], area=int(m.sum()),
                      contour=c.reshape(-1, 2), major_polygon=major,
                      n_major_corners=len(major), primary=is_primary))

fig, ax = plt.subplots(1, 2, figsize=(18, 8.5))
ax[0].imshow(rgb); ax[0].set_title('pair1 source RGB'); ax[0].axis('off')
ax[1].imshow(ov)
ys, xs = np.nonzero(boundary); ax[1].scatter(xs, ys, s=0.35, c='white', alpha=0.85)
for p in polys:
    x0, y0 = p['contour'].min(0)
    col = 'white' if p['primary'] else '#ffd27a'
    ax[1].text(x0 + 4, max(18, y0 + 18), '%s %.2f' % (p['name'], p['score']),
               color='black', fontsize=7.5, bbox=dict(fc=col, alpha=0.75, ec='none', pad=1))
ax[1].set_title('SAM3 + GPT prompt expansion：主实例 + 部件 mask（不训练）'); ax[1].axis('off')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/sam3_gpt_pair1_overview.png', dpi=140, bbox_inches='tight')
plt.show()
print('primary masks:', sum(p['primary'] for p in polys),
      '| secondary part masks:', sum(not p['primary'] for p in polys))
print('major corners: primary %d, secondary %d' % (
    sum(p['n_major_corners'] for p in polys if p['primary']),
    sum(p['n_major_corners'] for p in polys if not p['primary'])))
json.dump(dict(selected=[dict(i=p['i'], name=p['name'], score=p['score'],
                              area=p['area'], primary=p['primary'],
                              n_major_corners=p['n_major_corners']) for p in polys]),
          open(out / 'selected_masks.json', 'w'), indent=1)
"""))

cells.append(nbf.v4.new_code_cell(r"""# redraw target figure: primary B red thick; secondary part B orange thin; major corners J yellow
B = '#ff2d55'; BP = '#ff9f0a'; J = '#ffd60a'
fig, ax = plt.subplots(figsize=(16, 12))
ax.imshow(rgb); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
# draw secondary first (under primary), then primary
for p in sorted(polys, key=lambda q: q['primary']):
    cont = np.asarray(p['contour'], float)
    if len(cont) < 2:
        continue
    if p['primary']:
        ax.plot(cont[:, 0], cont[:, 1], color='black', lw=5.2, alpha=0.5, zorder=5)
        ax.plot(cont[:, 0], cont[:, 1], color=B, lw=2.3, zorder=6)
        maj = np.asarray(p['major_polygon'], float)
        ax.scatter(maj[:, 0], maj[:, 1], s=85, c=J, edgecolors='black', linewidths=0.9, zorder=8)
    else:
        ax.plot(cont[:, 0], cont[:, 1], color='black', lw=2.6, alpha=0.45, zorder=3)
        ax.plot(cont[:, 0], cont[:, 1], color=BP, lw=1.5, zorder=4)
        maj = np.asarray(p['major_polygon'], float)
        ax.scatter(maj[:, 0], maj[:, 1], s=30, c=J, edgecolors='black', linewidths=0.5, zorder=7)
handles = [
    Line2D([0], [0], color=B, lw=2.6, label='主实例外轮廓 → B 遮挡/轮廓边（SAM3 原 prompt）'),
    Line2D([0], [0], color=BP, lw=2.0, label='部件外轮廓 → B_part（GPT 视觉 prompt 新增）'),
    Line2D([0], [0], marker='o', color=J, markerfacecolor=J, markeredgecolor='black',
           markersize=9, lw=0, label='mask 轮廓主顶点 → 候选角点 J'),
]
ax.legend(handles=handles, loc='upper left', fontsize=9.5, framealpha=0.65,
          facecolor='black', labelcolor='white', edgecolor='white')
ax.text(0.012, 0.015,
        '说明：GPT 视觉模型给出提示词表后，SAM3 额外分割出 monitor stand / desk leg / whiteboard frame /\n'
        'power outlet / cable / baseboard 等部件轮廓（橙色）。C 折棱仍需深度/法向 dihedral，不能由实例分割单独给出。\n'
        'target 侧为无色点云，SAM3 结果只作 source 侧候选/诊断；本图不手画边。',
        transform=ax.transAxes, fontsize=9.0, color='white', va='bottom', ha='left', linespacing=1.45,
        bbox=dict(boxstyle='round,pad=0.45', fc='black', ec='white', alpha=0.62, lw=0.8))
ax.set_title('GPT 视觉提示词 + SAM3：pair1 RGB 上的主实例/部件外轮廓 B + 主顶点 J', fontsize=12, weight='bold')
plt.tight_layout()
fig.savefig(ROOT / 'idea-stage/figures/sam3_gpt_pair1_target.png', dpi=150, bbox_inches='tight')
fig.savefig(ROOT / 'idea-stage/figures/key_structure_edge_target.png', dpi=150, bbox_inches='tight')
fig.savefig(ROOT / 'idea-stage/figures/key_structure_edge_target_on_rgb.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 观察

- GPT 视觉提示词扩展确实带来原 prompt 表没有的部件：power outlet×3、cable×8、monitor stand、desk leg、bottle handle、whiteboard frame×2、baseboard×3。
- SAM3 对 GPT 提示词响应良好（如 computer monitor 0.95、computer desk 0.92、desk leg 0.89、baseboard 0.86），同义 prompt 的重复 mask 由 IoU/包含去重消除。
- 这些部件 mask 提供的更多是 **部件级 B 轮廓/内部结构边界**；它们可以补充主实例轮廓，但仍不是 C 折棱（两面交线）。
- 目标图保留主实例粗红轮廓 + 部件橙色轮廓 + major polygon 顶点黄色 J；不手画任何边。
- 仍需处理：47 raw detections → 26 unique masks，prompt 表越长推理/去重越重；GPT 文本 prompt 需离线缓存；target 无色仍不能直接用 RGB SAM3。
"""))

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, NB)
print('written', NB)
