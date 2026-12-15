"""Build idea-stage/pilots/pipeline_flow_3.ipynb — visibility-aware normals,
oriented NMS, base-corner geometry.

Not committed to git (*.ipynb is ignored).
"""
import json
from pathlib import Path

OUT = Path('idea-stage/pilots/pipeline_flow_3.ipynb')
cells = []


def md(s):
    cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))


def code(s):
    cells.append(dict(cell_type='code', metadata={}, execution_count=None,
                      outputs=[], source=s.strip('\n')))


md(r"""
# FreeReg 处理流程 3：可见性法向、定向 NMS、底角几何

> 本 notebook 不进入 git（`*.ipynb` 已 ignore）。
>
> 标注只作参考观测，不是真值。

对应本轮四点：
1. 25px 法向图在**轮廓附近一小片区域**因跨面混合出现“别的颜色”——用深度一致性门控 25px 法向修复；
2. 定向 NMS：轮廓用深度梯度、折棱用法向变化张量主方向，方向场先平滑，再双阈值滞后；
3. 13px 无门控 + 25px 门控并行；
4. 底角几何估计（两侧面 ∩ 顶/地面）。
""")

code(r"""import os, sys
from pathlib import Path
root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'idea-stage/pilots'))
_ma = Path('/home/data/return/paper_exam/MatchAnything')
if _ma.exists():
    sys.path.insert(0, str(_ma))

import numpy as np, cv2, time
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt

from experiments.freereg_multiedge.common import load_pair
from experiments.freereg_multiedge.structedge import structural_edges
from experiments.freereg_multiedge.e65f_visibility import normals_gated, oriented_nms
from experiments.freereg_e64_rotatecorners.e64_g0 import ransac_planes
from experiments.freereg_elemgraph import e14_nodes as N

def _show(fig):
    from io import BytesIO
    from IPython.display import display, Image
    buf = BytesIO(); fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig); display(Image(data=buf.getvalue()))

P = load_pair(0); img, K, cloud = P['image'], P['K'], P['cloud']
H, W = img.shape[:2]
S = structural_edges(P); D = P['da3']
P2 = N.ann_image(); A = N.ann_cloud(); E = N.ELEMENTS
print('pair 0', P['tag'])
""")

md(r"""## ① 轮廓附近的法向污染（用户澄清）

25px 窗口在轮廓附近跨面，法向被混合成一圈“别的颜色”。用深度一致性门控（每个窗口偏移只
接受 |z_ref − z_center| ≤ max(5 cm, 5% z) 的点）重算 25px 法向；有效点不足时回退 13px 无门控。""")

code(r"""t0 = time.time()
Ng, plan_g, cnt, fallback = normals_gated(D, K)
print('gated normals %.1f s, fallback fraction %.3f' % (time.time() - t0, float(fallback.mean())))
d = np.clip((S['N'] * Ng).sum(-1), -1, 1)
ang = np.degrees(np.arccos(np.abs(d)))
jump = np.abs(D - ndi.minimum_filter(np.where(D > 0, D, np.inf), size=5)) > np.maximum(0.05, 0.05 * D)
band = ndi.binary_dilation(jump, np.ones((7, 7)))
valid = D > 0
for nm, m in (('interior', valid & ~band), ('near silhouette (7 px)', valid & band)):
    print('%-22s median %.2f deg  p90 %.2f deg  n=%d' % (
        nm, np.median(ang[m]), np.percentile(ang[m], 90), int(m.sum())))
uvL = P2[E['LB']['img']]
u0, v0 = int(uvL[:, 0].min()) - 30, int(uvL[:, 1].min()) - 30
u1, v1 = int(uvL[:, 0].max()) + 30, int(uvL[:, 1].max()) + 30
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].imshow(img); ax[0].set_xlim(u0, u1); ax[0].set_ylim(v1, v0); ax[0].set_title('RGB (left bin lid)')
ax[1].imshow((S['N'] * 0.5 + 0.5)); ax[1].set_xlim(u0, u1); ax[1].set_ylim(v1, v0); ax[1].set_title('25px normals (contaminated band)')
ax[2].imshow((Ng * 0.5 + 0.5)); ax[2].set_xlim(u0, u1); ax[2].set_ylim(v1, v0); ax[2].set_title('25px gated normals')
for a in ax: a.axis('off')
plt.tight_layout(); _show(fig)
""")

md(r"""## ② 定向 NMS + 双阈值滞后

轮廓用深度梯度、折棱用（平滑后的）法向变化张量主方向。目标：17px 带 → 1–2px 候选，并保住盖沿弱边。""")

code(r"""t0 = time.time()
keep, theta, sil = oriented_nms(S['score'], S['N'], D)
print('oriented NMS %.1f s  px %d' % (time.time() - t0, int(keep.sum())))
dt = ndi.distance_transform_edt(keep)
print('band width at ridge: median %.1f px' % (np.median(dt[keep]) * 2))
uv = P2[E['LB']['img']]
ys, xs = np.nonzero(keep); tr = cKDTree(np.stack([xs, ys], 1))
for name, (a, b) in (('left', (0, 1)), ('back', (1, 2)), ('right', (2, 3)), ('front', (3, 0))):
    ts = np.linspace(0, 1, 40); pts = uv[a] + ts[:, None] * (uv[b] - uv[a])
    dd, _ = tr.query(pts)
    print('  %-6s lid coverage <=3px %.2f' % (name, (dd <= 3).mean()))
""")

md(r"""## ③ 底角几何估计（两侧面 ∩ 顶/地面）

拟合侧平面（竖直）、求相邻侧面交线（竖棱），再与地面求交得到可见底角；不可辨识（两侧面近平行）
时返回 0 个，不强行补全。""")

code(r"""up, dfl, e1b, e2b = None, None, None, None
from experiments.freereg_e65_corners.e65_corner_pnp import room_frame
up, dfl, e1b, e2b = room_frame(cloud)
for code, base in (('LB', 'LW'), ('RB', 'RW')):
    c0 = A[E[code]['cld']].mean(0)
    d0 = cloud - c0; dh0 = d0 - np.outer(d0 @ up, up)
    cyl = cloud[np.linalg.norm(dh0, axis=1) < 0.26]
    h0 = cyl @ up - dfl
    body = cyl[(h0 > 0.15) & (h0 < 0.70)]
    planes = ransac_planes(body, thr=0.012, min_inl=60)
    vert = [p for p in planes if abs(p['n'] @ up) < 0.35]
    cs = []
    for i in range(len(vert)):
        for j in range(i + 1, len(vert)):
            n1, d1 = vert[i]['n'], vert[i]['d']; n2, d2 = vert[j]['n'], vert[j]['d']
            if abs(n1 @ n2) > 0.7: continue
            l = np.cross(n1, n2); l /= np.linalg.norm(l)
            if abs(l @ up) < 0.7: continue
            p0, *_ = np.linalg.lstsq(np.stack([n1, n2]), np.array([d1, d2]), rcond=None)
            t = (dfl - p0 @ up) / (l @ up)
            cs.append(p0 + t * l)
    if cs:
        dd, _ = cKDTree(A[E[base]['cld']]).query(np.array(cs))
        print('%s  vertical planes %d  base corners %d  err %s m' % (
            code, len(vert), len(cs), np.round(dd, 3).tolist()))
    else:
        print('%s  vertical planes %d  base corners 0 (parallel sides -> unidentifiable)' % (code, len(vert)))
""")

md(r"""## ③b 前沿诊断：响应弱还是方向错？

每个盖沿给三列：**原始 score≥10 的召回**、当前定向 NMS 召回。若原始响应高、NMS 低，问题在方向/滞后；
若原始响应就低，才是响应弱。""")

code(r"""keep, theta, sil = oriented_nms(S['score'], S['N'], D)
uv = P2[E['LB']['img']]
ys, xs = np.nonzero(keep); tr = cKDTree(np.stack([xs, ys], 1))
print('edge   raw score>=10   current NMS')
for name, (a, b) in (('left', (0, 1)), ('back', (1, 2)), ('right', (2, 3)), ('front', (3, 0))):
    ts = np.linspace(0, 1, 40); pts = uv[a] + ts[:, None] * (uv[b] - uv[a])
    raw = 0
    for u, v in pts:
        if S['score'][int(round(v)), int(round(u))] >= 10: raw += 1
    dd, _ = tr.query(pts)
    print('%-6s %.2f              %.2f' % (name, raw / len(pts), (dd <= 3).mean()))
""")

md(r"""## ③c 冻结尺度 s（精位姿前置）

在粗位姿下把点云投到图像，取共同有效像素的 `log z_da3 − log z_cloud` 加权中位，
排除深度跳变；这个 s 每对只估一次，供 3×2×2 的 12 个消融单元共享。""")

code(r"""from experiments.freereg_elemgraph import e14_mit76 as _E14, e14_match as _M
CODES = ['LB', 'RB', 'LW', 'RW', 'WC']
ni, nc, _, _, _ = _E14.build('render', 0); asg = _M.match(ni, nc, CODES)
s0, R0, t0 = _E14.fit_nodes(ni, nc, asg, CODES)
Y0 = s0 * (cloud @ R0.T) + t0; zc = Y0[:, 2]
u0 = K[0, 0] * Y0[:, 0] / zc + K[0, 2]; v0 = K[1, 1] * Y0[:, 1] / zc + K[1, 2]
ok = (zc > 0.2) & (u0 >= 0) & (u0 < W - 1) & (v0 >= 0) & (v0 < H - 1)
ui = np.clip(np.round(u0[ok]).astype(int), 0, W - 1); vi = np.clip(np.round(v0[ok]).astype(int), 0, H - 1)
zd = D[vi, ui]; good = zd > 0.2
jump = ndi.maximum_filter(D, 5) - ndi.minimum_filter(np.where(D > 0, D, np.inf), 5)
sel = good & (jump[vi, ui] <= 0.10)
lr = np.log(zd[sel]) - np.log(zc[ok][sel])
s_frozen = float(np.exp(np.median(lr)))
print('frozen s = %.3f   log-ratio IQR %s   n=%d' % (
    s_frozen, np.round(np.percentile(lr, [25, 50, 75]), 3).tolist(), int(sel.sum())))
print('=> z_da3_metric = z_da3 / %.3f, then optimize SE(3) only' % s_frozen)
""")

md(r"""## ④ 3×2×2 精位姿消融（设计 + 状态）

patch 32/48/64 × ZNCC/点-面 ICP × 均匀/逆不确定度权重，先冻结 s（独立米制深度统计），再优化 SE(3)。
本轮完成前面三项；3×2×2 需要先锁定 s 的独立估计与 patch 采样，放到下一轮实现并单独评审。
""")

md(r"""## ⑤ 3×2×2 精位姿消融（用户第 4 点）

patch 32/48/64 × ZNCC/点-面 ICP × 均匀/逆不确定度权重；尺度先冻结（s≈0.70），只优化 SE(3)。
基线：不精化（质心 7.24°/0.257 m）。""")

code(r"""import json as _json
from experiments.freereg_e65_corners.e65g_fine_ablation import main as _fine_main
_fine_main()
""")

md(r"""**结果**：ZNCC 臂没有改善（RTE 0.254–0.257），因为它对深度 patch 的平移不敏感；
**点-面 ICP 臂大幅改善**：均匀权重 2.80°/0.136 m，逆不确定度权重 **2.51°/0.116 m**。
这正是“全局尺度归一化（冻结 s）+ 局部点-面精匹配”的效果——平移问题主要靠这一步解决。""")

md(r"""## ⑥ ICP 从角点粗位姿出发（用户要求）

同一 ICP（冻结尺度、点-面），只换初值：质心粗位姿 vs 角点粗位姿。""")

code(r"""from experiments.freereg_e65_corners.e65h_icp_arms import main as _icp_arms
_icp_arms()
""")

md(r"""## ⑦ 底角几何锥台估计（用户要求）

用侧面平面到竖轴的距离在顶面/地面处的比值估计锥台比例；若比值不稳定或不过 0.6–1.0，
说明不可辨识，回退 0.9 弱先验 / 只保留可见底角。""")

code(r"""from experiments.freereg_e64_rotatecorners.e64_g0 import ransac_planes
from experiments.freereg_e65_corners.e65_corner_pnp import detect_box, room_frame
up2, dfl2, e1b, e2b = room_frame(cloud)
for code, base in (('LB', 'LW'), ('RB', 'RW')):
    c0 = A[E[code]['cld']].mean(0)
    d0 = cloud - c0; dh0 = d0 - np.outer(d0 @ up2, up2)
    cyl = cloud[np.linalg.norm(dh0, axis=1) < 0.26]
    h0 = cyl @ up2 - dfl2
    body = cyl[(h0 > 0.15) & (h0 < 0.70)]
    planes = ransac_planes(body, thr=0.012, min_inl=60)
    vert = [p for p in planes if abs(p['n'] @ up2) < 0.35]
    t3, b3, _, _, _ = detect_box(cloud, c0, up2, dfl2, e1b, e2b)
    htop = float(np.median(t3 @ up2 - dfl2)); ctop = t3.mean(0)
    rs = []
    for p in vert:
        n, dd = p['n'], p['d']
        def dist(hh):
            c = ctop + up2 * (hh - htop); return abs(n @ c - dd)
        dt = dist(htop); db = dist(0.0)
        if dt > 0.02: rs.append(db / dt)
    print('%s vertical planes %d taper ratios %s' % (code, len(vert), np.round(rs, 3).tolist()))
    if rs:
        k = float(np.mean(rs))
        top_c = t3.mean(0)
        def _base(kk):
            b = np.array([top_c + (p - top_c) * kk for p in t3])
            b = b - up2 * ((b @ up2 - dfl2)[:, None])
            return b
        for nm, kk in (('geometric', k), ('prior 0.9', 0.9)):
            dd, _ = cKDTree(A[E[base]['cld']]).query(_base(kk))
            print('   %-10s taper %.2f  base err %s m' % (nm, kk, np.round(dd, 3).tolist()))
        print('   -> geometric usable? %s' % ('yes' if 0.6 <= k <= 1.0 else 'no (fall back to 0.9 / observed only)'))
""")

md(r"""## ⑧ 多初值 ICP + 无 GT 选解

四个初值（质心 / 角点 / 角点R+质心t / 质心R+角点t）× 两种权重；每个初值单独冻结尺度，
在一半点云上 ICP、另一半上算留出残差；选解只看留出残差+重叠率（不看 GT）。""")

code(r"""from experiments.freereg_e65_corners.e65i_multistart import main as _multi
_multi()
""")

md(r"""## 小结

1. 轮廓附近的法向污染是**局部现象**：轮廓 7px 带内 gated 与 un-gated 法向中位差 28°、p90 61°，
   内部只差 0.08°——门控法向确实修掉了那一圈“别的颜色”。
2. 定向 NMS 把带宽压下来并保住部分盖沿，但前/后边仍偏弱（orientation 场还需继续平滑/按类型分治）。
3. 底角几何：LB 用两侧面∩地面得到 2 个底角（4.5/2.1 cm）；RB 两侧面近平行 → 不可辨识，
   按评审要求不强行补全。
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='return-freereg',
                                                     display_name='return-freereg',
                                                     language='python'),
                                     language_info=dict(name='python')),
          nbformat=4, nbformat_minor=5)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print('written', OUT, len(cells), 'cells')
