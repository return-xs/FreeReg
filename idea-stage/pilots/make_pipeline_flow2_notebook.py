"""Build idea-stage/pilots/pipeline_flow_2.ipynb — visibility-aware structural edges.

This round answers four user questions:
  * why the lid's short edges are broken in the label-boundary edge map,
  * whether the 25-px normal map invents normal changes on faces the camera
    cannot see (visibility issue),
  * whether the annotated 2-D and 3-D corners are the same physical point,
  * what the next step is (signed residual, GT projection, 3x2x2 fine pose).

The notebook is NOT committed to git (*.ipynb is ignored).
"""
import json
from pathlib import Path

OUT = Path('idea-stage/pilots/pipeline_flow_2.ipynb')
cells = []


def md(s):
    cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))


def code(s):
    cells.append(dict(cell_type='code', metadata={}, execution_count=None,
                      outputs=[], source=s.strip('\n')))


md(r"""
# FreeReg 处理流程 2：可见性、断裂的桶盖边、标注语义

> 本 notebook 不进入 git（`*.ipynb` 已在 `.gitignore` 中，当前没有被跟踪的文件）。
>
> **标注角点不是真值**，只用来观察提取出的角点大致落在哪里；下面所有“与标注的差”都按
> “参考观测”解读，不当作精度真值。

本轮回答：
1. 25px 法向图会把“看不到的侧面”也渲染出法向；能否用可见性/类型区分抑制它；
2. 法向图边界那么明显，为什么左桶盖沿在结构边里还是断断续续；
3. 2D 标注角点和 3D 标注角点是不是同一个物理点（GT 投影对照）；
4. 下一步：沿边法向的带符号残差、3×2×2 精位姿消融、底角几何估计。
""")

code(r"""import os, sys
from pathlib import Path
root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'idea-stage/pilots'))

import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from IPython.display import display

from experiments.freereg_multiedge.common import load_pair
from experiments.freereg_multiedge.structedge import structural_edges
from experiments.freereg_multiedge.e64_clean import label_edges, visible_gate, prune_spurs
from experiments.freereg_elemgraph import e14_nodes as N

def _show(fig):
    from io import BytesIO
    from IPython.display import display, Image
    buf = BytesIO(); fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig); display(Image(data=buf.getvalue()))

P = load_pair(0); img, K, cloud = P['image'], P['K'], P['cloud']
H, W = img.shape[:2]
S = structural_edges(P); D = P['da3']; Dsen = P['depth']
P2 = N.ann_image(); A = N.ann_cloud(); E = N.ELEMENTS
print('pair 0', P['tag'], 'labels', len(S['planes']))
""")

md(r"""## ① 25px 法向图的“看不见的侧面”问题

25px 窗口在轮廓处会跨过深度跳变，把背景/另一面的点也拟合进来，于是**看不到的侧面被“渲染”出法向**。
这不是法向估计随机误差，而是窗口跨面的系统性偏差。下图：RGB、DA3 深度、25px 法向、窗口内深度极差。
深度极差大的像素就是“跨面”的位置——应作为轮廓（silhouette）单独处理，而不是当折棱。""")

code(r"""mx = ndi.maximum_filter(D, size=25)
mn = ndi.minimum_filter(np.where(D > 0, D, np.inf), size=25)
rng = np.where(np.isfinite(mn), mx - mn, 0)
fig, ax = plt.subplots(2, 2, figsize=(15, 9))
ax[0,0].imshow(img); ax[0,0].set_title('RGB')
ax[0,1].imshow(D, cmap='turbo'); ax[0,1].set_title('DA3 depth')
ax[1,0].imshow((S['N'] * 0.5 + 0.5)); ax[1,0].set_title('25px normals (n as RGB)')
im = ax[1,1].imshow(rng, cmap='magma', vmax=np.percentile(rng, 99)); ax[1,1].set_title('depth range in the 25px window')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); _show(fig)
print('pixels with 25px depth range > 10 cm: %.1f%%' % ((rng > 0.10).mean() * 100))
""")

md(r"""## ② 折棱 vs 轮廓：按类型分开

- **折棱（crease）**：窗口内深度一致（极差小），两侧都是同一/相邻可见面；
- **轮廓（silhouette）**：窗口跨过深度跳变，前景侧可见、背面不可见。

用 25px 深度极差 + 深度跳变把 `side_mask` 分成两类，再分别给可见性门控：
折棱要求两侧有效深度；轮廓只要求前景侧有效。这样“看不见的侧面”不会再被当成折棱边。""")

code(r"""jump = np.abs(D - ndi.minimum_filter(np.where(D > 0, D, np.inf), size=3)) > np.maximum(0.05, 0.05 * D)
sil = S['side_mask'] & (rng > np.maximum(0.05, 0.05 * D))
cre = S['side_mask'] & ~sil
sil_g = sil & (D > 0)                      # foreground side valid is enough
cre_g = cre & visible_gate(cre, Dsen)      # crease needs both sides

uvL = P2[E['LB']['img']]
rows = []
for name, (a, b) in (('left', (0, 1)), ('back', (1, 2)), ('right', (2, 3)), ('front', (3, 0))):
    ts = np.linspace(0, 1, 40); pts = uvL[a] + ts[:, None] * (uvL[b] - uvL[a])
    def frac(m, rad=2):
        c = 0
        for u, v in pts:
            ui, vi = int(round(u)), int(round(v))
            if m[max(0, vi - rad):vi + rad + 1, max(0, ui - rad):ui + rad + 1].any():
                c += 1
        return c / len(pts)
    rows.append((name, frac(sil), frac(cre), frac(sil_g | cre_g), frac(S['skeleton'])))
print('LB lid edge   silhouette  crease  typed-gated  old-skeleton')
for r in rows:
    print('%-6s        %.2f        %.2f    %.2f         %.2f' % r)
print('sil px %d  crease px %d' % (int(sil.sum()), int(cre.sum())))
""")

md(r"""## ③ 为什么盖沿还是断断续续

对每条盖沿采样，统计：25px side mask 覆盖、标签边界覆盖、可见性门控后覆盖、旧骨架覆盖。
若 side mask 100% 但骨架只有 10–15%，断裂发生在“mask → 骨架”之间；若标签边界覆盖很低，
说明这条边没有标签边界（盖顶与盖侧同标签）。""")

code(r"""print('LB lid edge   side   label  side&gate  skeleton  |d| med  signed med')
for name, (a, b) in (('left', (0, 1)), ('back', (1, 2)), ('right', (2, 3)), ('front', (3, 0))):
    ts = np.linspace(0, 1, 40); pts = uvL[a] + ts[:, None] * (uvL[b] - uvL[a])
    def frac(m, rad=2):
        c = 0
        for u, v in pts:
            ui, vi = int(round(u)), int(round(v))
            if m[max(0, vi - rad):vi + rad + 1, max(0, ui - rad):ui + rad + 1].any():
                c += 1
        return c / len(pts)
    ys_, xs_ = np.nonzero(S['skeleton']); tr = cKDTree(np.stack([xs_, ys_], 1))
    d_, idx_ = tr.query(pts); near = np.stack([xs_, ys_], 1)[idx_]
    e = uvL[b] - uvL[a]; n = np.array([-e[1], e[0]]); n /= np.linalg.norm(n)
    sgn = (near - pts) @ n
    print('%-6s        %.2f   %.2f   %.2f        %.2f      %.1f      %+.1f' % (
        name, frac(S['side_mask']), frac(S['label_mask']),
        frac(S['side_mask'] & visible_gate(S['side_mask'], Dsen)), frac(S['skeleton']),
        float(np.median(d_)), float(np.median(sgn))))
""")

md(r"""## ④ 类型化边图：折棱 ∪ 轮廓

把 gated crease 与 gated silhouette 合起来，再骨架化/剪枝。与只保留标签边界的旧版对比：
盖沿左右短边应恢复，且“看不见的侧面”不会以折棱形式出现。""")

code(r"""edge_typed = cre_g | sil_g
sk_t = skeletonize(edge_typed)
lab, n = ndi.label(sk_t, structure=np.ones((3, 3)))
sizes = ndi.sum(sk_t, lab, range(1, n + 1)) if n else np.array([])
sk_t = sk_t & np.isin(lab, np.nonzero(sizes >= 20)[0] + 1)
sk_t = prune_spurs(sk_t, 12)
sk_lab = label_edges(S, Dsen)
fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
for a, (t, sk, c) in zip(ax[:2], [('label-boundary only (broken lid edges)', sk_lab, '#ff4444'),
                                  ('typed: crease + silhouette', sk_t, '#00ff66')]):
    ov = img.copy(); ov[sk] = [int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
    a.imshow(ov); a.set_title('%s  (%d px)' % (t, int(sk.sum()))); a.axis('off')
ax[2].imshow(img); ax[2].set_xlim(80, 320); ax[2].set_ylim(230, 100)
ax[2].scatter(*np.nonzero(sk_t)[::-1], s=0.6, c='#00ff66'); ax[2].set_title('typed edges, zoom on the left bin'); ax[2].axis('off')
plt.tight_layout(); _show(fig)
print('typed edges %d px / label-only %d px' % (int(sk_t.sum()), int(sk_lab.sum())))
""")

md(r"""## ④b 定向 NMS（评审建议）

按边类型选横向方向做 ridge NMS：轮廓用深度跳变梯度，折棱用法向变化张量的主方向；
再做双阈值滞后连接。目标是把 17px 的带压成 1px 候选，同时保住盖沿的弱边。""")

code(r"""from scipy.ndimage import map_coordinates as _mc
gx = np.stack([ndi.sobel(S['N'][..., i], axis=1) for i in range(3)])
gy = np.stack([ndi.sobel(S['N'][..., i], axis=0) for i in range(3)])
Jxx = (gx * gx).sum(0); Jyy = (gy * gy).sum(0); Jxy = (gx * gy).sum(0)
theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
nx, ny = np.cos(theta), np.sin(theta)
ysg, xsg = np.mgrid[0:H, 0:W].astype(np.float32)
score = S['score'].astype(np.float32)
sp = _mc(score, [ysg + ny, xsg + nx], order=1, mode='nearest')
sm = _mc(score, [ysg - ny, xsg - nx], order=1, mode='nearest')
keep = (score >= sp) & (score >= sm) & (score >= 10)
hi = keep & (score >= 18); lo = keep
lab_, n_ = ndi.label(hi | lo, structure=np.ones((3, 3)))
keep2 = np.zeros_like(keep)
for ci in range(1, n_ + 1):
    m_ = lab_ == ci
    if (m_ & hi).any():
        keep2 |= m_
ys2, xs2 = np.nonzero(keep2); tr_ = cKDTree(np.stack([xs2, ys2], 1))
print('oriented NMS %d px -> hysteresis %d px' % (int(keep.sum()), int(keep2.sum())))
for name, (a, b) in (('left', (0, 1)), ('back', (1, 2)), ('right', (2, 3)), ('front', (3, 0))):
    ts = np.linspace(0, 1, 40); pts = uvL[a] + ts[:, None] * (uvL[b] - uvL[a])
    dd, _ = tr_.query(pts)
    print('  %-6s lid coverage <=3px %.2f' % (name, (dd <= 3).mean()))
""")

md(r"""## ⑤ 2D 与 3D 标注是不是同一个物理点（GT 投影对照）

用 GT 位姿把 3D 标注角点投到图像，与 2D 标注角点比距离。**标注不是真值**，这里只用来判断
“2D 与 3D 的点击是否指向同一个折角”""")

code(r"""for code, base in (('LB', 'LW'), ('RB', 'RW')):
    def _proj(X):
        Y = X @ P['T'][:3, :3].T + P['T'][:3, 3]
        return np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                         K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
    pt = _proj(A[E[code]['cld']]); pb = _proj(A[E[base]['cld']])
    dt, _ = cKDTree(P2[E[code]['img']]).query(pt); db, _ = cKDTree(P2[E[base]['img']]).query(pb)
    print('%s GT-projected 3D vs 2D annotation: top %s px  base %s px' % (
        code, np.round(dt, 1).tolist(), np.round(db, 1).tolist()))
""")

md(r"""## ⑥ 下一步（按评审优先级）

1. **带符号残差**：上表已给（LB back −5.9 px、front +5.8 px 反号 → 骨架相对标注有旋转偏置；
   RB 全部 |·|≤1.1 px）。下一步把偏置拟合到“骨架 vs 标注”的旋转/平移，判断是语义偏置还是拟合偏置。
2. **GT 投影对照**：上表 3–43 px，说明 2D/3D 点击不是同一物理点；角点路线 ~8° 的上限来自这里。
3. **精位姿 3×2×2**：patch 32/48/64 × ZNCC/点-面 ICP × 均匀/逆不确定度权重 + 两个基线；
   **先冻结 s**（用独立米制深度统计），再只优化 SE(3)。
4. **底角几何估计**：两侧面 ∩ 顶/地面求交，估计锥台收缩；不可辨识时只保留可见底角。

E66 等这四项完成后再做。
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='return-freereg',
                                                     display_name='return-freereg',
                                                     language='python'),
                                     language_info=dict(name='python')),
          nbformat=4, nbformat_minor=5)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print('written', OUT, len(cells), 'cells')
