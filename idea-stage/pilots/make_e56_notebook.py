"""Build idea-stage/pilots/e56_pipeline.ipynb — the E56 processing flow, visualised."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s))


def code(s):
    cells.append(nbf.v4.new_code_cell(s))


md(r"""# E56 处理流程可视化：多通道结构边证据

这个 notebook 按**实际执行的顺序**走一遍 `experiments/freereg_multiedge/`：

1. 数据：RGB、点云（`cloud_305.npy`，**本身在第 305 帧相机坐标系**）、GT 位姿，以及**图像帧自带的传感器深度**（只作评测参考）
2. 参考边：`sil`（深度跳变）/ `crease`（两侧平面求交）/ `contact`（一侧是地面）
3. 七个证据通道的响应图
4. 逐边定位：沿法向剖面 → 阈值 → 有符号偏移
5. 统计：覆盖率（扣随机基线）、固定像素预算 PR、通道相关 ρ
6. 融合归因：同号/异号样本对 MSE 降幅的贡献
7. 七对数据与评测不适定性的说明
8. 图像像素 ↔ 点云的对应可视化（plotly）

**一句话结论**：固定预算下融合没有扩展支持域（剪影除外）；坐标平均的 RMS 降幅
86–110 % 来自异号相消，且关键组合的样本几乎全来自一个场景，因此只能算机制诊断，
不能写成跨场景主张。详见 `research-wiki/ideas/E56_channel_study_results.md`。
""")

code(r"""import os, sys, json, itertools
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio

# 从任意位置运行都切到仓库根目录
root = Path.cwd()
while not (root / 'experiments').exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))
pio.renderers.default = "plotly_mimetype"
plt.rcParams['figure.dpi'] = 90

def _show(fig):
    # render reliably in nbconvert: plt.show() is occasionally swallowed here
    from IPython.display import display
    display(fig)
    plt.close(fig)

from experiments.freereg_multiedge.common import load_pair, project
print('repo:', root)
""")

# ---------------------------------------------------------------- step 1
md(r"""## 1. 数据：图像、点云、传感器深度

7 对 hard pairs 来自 SUN3D / ScanNet。每帧都带 `depth_XXXX.png`（uint16 毫米），
在 GT 位姿下把点云投影到该帧，与传感器深度一致（pair0 中位 |Δz| = 2.3 cm，79 % < 5 cm）。
**配准方法完全不用它**，它只用来构造评测参考。
""")

code(r"""P = load_pair(0)
img, D, K, T = P['image'], P['depth'], P['K'], P['T']
H, W = img.shape[:2]
print(P['tag'], 'image', img.shape, 'cloud', P['cloud'].shape, 'K fx,fy=', round(K[0,0],1), round(K[1,1],1))

# 点云在 GT 位姿下投影，与传感器深度比对
uv, ok, z = project(P['cloud'], K, T, W, H)
ui = np.clip(np.round(uv[ok, 0]).astype(int), 0, W - 1)
vi = np.clip(np.round(uv[ok, 1]).astype(int), 0, H - 1)
dd = D[vi, ui]
v = dd > 0
print('投影像素 %d，其中传感器深度有效 %d；|Δz| 中位 %.3f m，<5cm 占 %.1f%%'
      % (ok.sum(), v.sum(), np.median(np.abs(z[ok][v] - dd[v])), 100 * np.mean(np.abs(z[ok][v] - dd[v]) < 0.05)))

fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
ax[0].imshow(img); ax[0].set_title('RGB image'); ax[0].axis('off')
ax[1].imshow(D, cmap='viridis'); ax[1].set_title('sensor depth (m)  [eval only]'); ax[1].axis('off')
gx = np.abs(np.gradient(D, axis=1)); gy = np.abs(np.gradient(D, axis=0))
ax[2].imshow(np.maximum(gx, gy), cmap='magma'); ax[2].set_title('|∇depth|  (silhouettes)'); ax[2].axis('off')
ax[3].imshow(img, alpha=0.35)
ax[3].scatter(ui[::4], vi[::4], s=0.3, c='cyan'); ax[3].set_title('cloud projected with GT pose'); ax[3].axis('off')
plt.tight_layout(); _show(fig)
""")

# ---------------------------------------------------------------- step 2
md(r"""## 2. 参考边：三类，来自传感器深度

- **sil**：深度跳变，取**近（遮挡）侧**像素；
- **crease**：粗检测（25 px 窗口法向差）→ 两侧各拟合平面 → 求交线 → 把 band 重新居中再拟合一次；
- **contact**：折棱中一侧的法向与重力差 < 22°。

参考边在图像平面按 4 px 采样，每个样本带一个法向，供后面的剖面定位使用。

> 注意：类型判定是**几何启发式**，在边界处会互相混淆（例如桶身上的一条折痕可能因为一侧法向
> 接近地面而被判成 `contact`）。这本身就是结果的一部分，不是绘图错误。
""")

code(r"""from experiments.freereg_multiedge.reference import build_reference

ref = build_reference(P)
print('段数：', {t: sum(1 for e in ref['edges'] if e['type'] == t) for t in ('sil', 'crease', 'contact')})

fig, ax = plt.subplots(1, 2, figsize=(17, 6))
ax[0].imshow(img); ax[0].axis('off'); ax[0].set_title('image')
ax[1].imshow(img, alpha=0.45)
col = {'sil': 'red', 'crease': 'lime', 'contact': 'cyan'}
for e in ref['edges']:
    ax[1].plot(e['uv'][:, 0], e['uv'][:, 1], col[e['type']], lw=1.6, label=e['type'])
handles = [plt.Line2D([], [], c=col[t], lw=2, label=t) for t in col]
ax[1].legend(handles=handles, loc='lower right')
ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0); ax[1].set_title('reference edges')
plt.tight_layout(); _show(fig)

# 放大 pair0 的两个桶
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for a, xr in zip(ax, ((60, 300), (300, 480))):
    a.imshow(img[100:400, xr[0]:xr[1]])
    for e in ref['edges']:
        m = (e['uv'][:, 0] > xr[0]) & (e['uv'][:, 0] < xr[1]) & (e['uv'][:, 1] > 100) & (e['uv'][:, 1] < 400)
        if m.any():
            a.plot(e['uv'][m, 0] - xr[0], e['uv'][m, 1] - 100, col[e['type']], lw=1.6)
    a.set_title('zoom u∈[%d,%d]' % xr); a.axis('off')
plt.tight_layout(); _show(fig)
""")

# ---------------------------------------------------------------- step 3
md(r"""## 3. 七个证据通道（全部在图像平面）

图像侧：`rgb` 灰度梯度、`col` Lab 梯度、`d3d` DA3 深度 |∇log z|、`d3n` DA3 法向不连续（7 px）、
`d3p` DA3 25 px 平面边界分数。
点云侧（**用 GT 位姿投影，只是上界**）：`cldn` 点云法向不连续、`cldp` 点云平面交线。
""")

code(r"""from experiments.freereg_multiedge.channels import ALL_CHANNELS, channel_maps

M = channel_maps(P)
chans = ALL_CHANNELS + ['feat']
n = len(chans)
fig, ax = plt.subplots((n + 2) // 3, 3, figsize=(16, 4.2 * ((n + 2) // 3)))
for a, c in zip(np.ravel(ax), chans):
    a.imshow(M[c], cmap='magma')
    a.set_title(c + ('  (CLIP probe: negative)' if c == 'feat' else ''))
    a.axis('off')
for a in np.ravel(ax)[n:]:
    a.axis('off')
plt.tight_layout(); _show(fig)
""")

# ---------------------------------------------------------------- step 3b
md(r"""## 3b. 结构边算子：法向图 + 25 px 平面边界

这是在前面项目工作（`idea-stage/pilots/proto_planes.py`，E51/E53/E54 用的图像平面分割）上继续做的：

1. DA3 深度 → 25 px 窗口**法向图**；
2. 全局平面分割 → **平面标签**（地面/墙/物体面）；
3. **25 px 双侧平面角**：像素两侧各拟合一个平面，取夹角（带平面性门控）——这就是 `d3p` 想要的量，
   但现在两侧是真正的平面拟合，不是 1 px 法向差；
4. 两个平面标签的交界 → **标签边界**（用两平面的二面角加权）；
5. 合并 → 阈值 → 骨架 = 结构边图。
""")

code(r"""from experiments.freereg_multiedge.structedge import structural_edges

E = structural_edges(P)
def _nrgb(N): return np.clip((N + 1) / 2, 0, 1)
rng = np.random.default_rng(3)
cols = rng.uniform(0.25, 1, (max(E['L'].max() + 1, 1), 3))
lab_rgb = np.zeros(E['L'].shape + (3,)); m = E['L'] >= 0; lab_rgb[m] = cols[E['L'][m]]

fig, ax = plt.subplots(2, 3, figsize=(19, 9))
ax[0, 0].imshow(img); ax[0, 0].set_title('RGB'); ax[0, 0].axis('off')
ax[0, 1].imshow(_nrgb(E['N'])); ax[0, 1].set_title('normal map (25 px)'); ax[0, 1].axis('off')
ax[0, 2].imshow(lab_rgb); ax[0, 2].set_title('plane labels (%d)' % len(E['planes'])); ax[0, 2].axis('off')
im = ax[1, 0].imshow(E['side'], cmap='magma', vmin=0, vmax=60)
ax[1, 0].set_title('25-px symmetric side-plane angle'); ax[1, 0].axis('off')
plt.colorbar(im, ax=ax[1, 0], fraction=0.04)
im = ax[1, 1].imshow(E['label_score'], cmap='magma', vmin=0, vmax=90)
ax[1, 1].set_title('label-boundary dihedral'); ax[1, 1].axis('off')
plt.colorbar(im, ax=ax[1, 1], fraction=0.04)
ax[1, 2].imshow(img, alpha=0.45)
ys, xs = np.nonzero(E['skeleton']); ax[1, 2].scatter(xs, ys, s=0.6, c='cyan')
ax[1, 2].set_title('structural edges (skeleton, %d px)' % len(xs)); ax[1, 2].axis('off')
plt.tight_layout()
from IPython.display import display as _disp
_disp(fig); plt.close(fig)
""")

md(r"""## 3c. 点云侧的同类算子（尺度对齐）

3D 里没有“像素”，所以把尺度定成 **10 cm 半径 ≈ 2 m 处 25 px**：
对每个（2.5 cm 体素降采样后的）点，取 10 cm 邻域，在切平面内取 4 个方向，
把邻域按 (q-p)·d 分成两侧，各拟合一个平面，取最大二面角。为了抑制噪声，
两侧都要满足平面性（RMS < 1.5 cm）且有足够多的点。
""")

code(r"""from experiments.freereg_multiedge.cloudstruct import local_plane_boundary, project_scores
from experiments.freereg_multiedge.common import project as _proj

Q, sc_cloud = local_plane_boundary(P['cloud'], voxel=0.025, r=0.10)
full = project_scores(P['cloud'], Q, sc_cloud)
uvc, okc, zc = _proj(P['cloud'], K, T, W, H)

fig, ax = plt.subplots(1, 3, figsize=(20, 4.6))
ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
sel = okc & (full > 25)
ax[1].imshow(img, alpha=0.35)
ax[1].scatter(uvc[sel, 0], uvc[sel, 1], c=full[sel], s=2, cmap='turbo', vmin=0, vmax=90)
ax[1].set_xlim(0, W); ax[1].set_ylim(H, 0); ax[1].set_title('cloud 2-sided plane angle > 25 deg (projected)'); ax[1].axis('off')
ax[2].hist(sc_cloud, bins=40); ax[2].set_title('score histogram'); ax[2].set_xlabel('deg')
plt.tight_layout()
from IPython.display import display as _disp
_disp(fig); plt.close(fig)
print('voxel points %d, frac(score>25) %.2f' % (len(Q), np.mean(full > 25)))

# 与旧的点云通道在固定预算下的对比（来自 e56_pr.json）
try:
    prc = json.load(open('experiments/freereg_multiedge/e56_pr.json'))
    for name in ('cldn', 'cldp', 'cld2'):
        vals = [np.nanmean([r['ch'][name][b].get('by_type', {}).get('crease', np.nan) for r in prc])
                for b in ('0.005', '0.01', '0.02')]
        print('crease recall @0.5/1/2%%  %-5s %s' % (name, ' '.join('%.3f' % v for v in vals)))
except Exception as ex:
    print('PR json not available:', ex)
""")

# ---------------------------------------------------------------- step 4
md(r"""## 4. 逐边定位：沿法向的剖面

对每个参考样本，沿它的法向取 ±7 px 剖面（0.25 px 步长，双线性），
阈值取该通道响应图的 95 百分位（固定 5 % 像素预算；稀疏通道有 0.15 下限）。
峰值位置 − 参考位置 = **有符号偏移**。

下面取一条剪影边，画三个样本点上四个通道的剖面。
""")

code(r"""from experiments.freereg_multiedge.e56_study import peak_along
from scipy.ndimage import map_coordinates

# 选样本最多的剪影段
e = max([e for e in ref['edges'] if e['type'] == 'sil'], key=lambda e: len(e['uv']))
thr = {c: max(float(np.percentile(M[c][7:-7, 7:-7], 95)), 0.15) for c in ALL_CHANNELS}
print('edge type', e['type'], 'samples', len(e['uv']))

ts = np.arange(-7, 7.001, 0.25)
fig, ax = plt.subplots(3, 4, figsize=(20, 9))
for row, k in enumerate([len(e['uv']) // 5, len(e['uv']) // 2, 3 * len(e['uv']) // 4]):
    p, n = e['uv'][k], e['n'][k]
    q = p[None, :] + ts[:, None] * n[None, :]
    for col_i, c in enumerate(['rgb', 'd3d', 'd3n', 'cldn']):
        r = map_coordinates(M[c], [q[:, 1], q[:, 0]], order=1)
        t, v = peak_along(M[c], p, n)
        a = ax[row, col_i]
        a.plot(ts, r, label='profile')
        a.axvline(0, color='k', ls='--', lw=0.8, label='reference')
        a.axvline(t, color='r', lw=1.2, label='peak %.1f' % t)
        a.axhline(thr[c], color='gray', ls=':', lw=0.8, label='threshold')
        a.set_title('%s @ sample %d  (offset %+.1f px)' % (c, k, t))
        a.set_xlabel('t along normal (px)'); a.set_ylim(0, max(r.max() * 1.1, thr[c] * 1.2))
        if row == 0 and col_i == 0:
            a.legend(fontsize=7)
plt.tight_layout(); _show(fig)
""")

# ---------------------------------------------------------------- step 5
md(r"""## 5. 统计：覆盖率、固定预算 PR、相关性

- **覆盖率**必须扣随机基线：窗口搜索本身有命中率。用 >15 px 外的对照点、随机方向测得
  chance 只有 0.03–0.13（响应空间强相关，远低于独立像素的 1−0.95¹⁵≈0.54）。
- **固定预算 PR**：把每个方法的响应排序，**精确取前 N 个像素**（0.1–5 %），
  比较参考像素在 TOL 内被覆盖的比例。`N` 相同才公平——否则“全图都是边”会赢。
""")

code(r"""chance = {o['pair']: o for o in json.load(open('experiments/freereg_multiedge/e56_chance.json'))}
print('pair0 扣基线后的覆盖率 (obs / chance / net)')
for ty in ('sil', 'crease', 'contact'):
    row = []
    for c in ALL_CHANNELS:
        if ty in chance[0]['obs'] and c in chance[0]['obs'][ty]:
            o = chance[0]['obs'][ty][c]['hit']; ch = chance[0]['chance'][c]
            row.append('%s %+.2f' % (c, o - ch))
    print(' ', ty, ' | '.join(row))
""")

code(r"""pr = json.load(open('experiments/freereg_multiedge/e56_pr_tol4.json'))
budgets = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for a, ty in zip(ax, ('sil', 'crease')):
    for name, style in (('rgb', '--'), ('d3d', '-'), ('d3n', '-.'), ('mean_rgb+d3d', '-')):
        vals = []
        for b in budgets:
            cand = [kk for kk in pr[0]['ch'][name] if abs(float(kk) - b) < 1e-9]
            if not cand:
                vals.append(np.nan); continue
            per = [r['ch'][name][cand[0]].get('by_type', {}).get(ty, np.nan) for r in pr]
            vals.append(float(np.nanmean(per)) if np.any(np.isfinite(per)) else np.nan)
        a.plot([b * 100 for b in budgets], vals, style, marker='o', label=name)
    a.set_xlabel('detection budget (% of pixels)'); a.set_ylabel('recall @ TOL=4')
    a.set_title('reference type: %s' % ty); a.grid(alpha=0.3); a.legend()
plt.tight_layout(); _show(fig)
""")

code(r"""# 通道误差相关性（全局极大定位器；两边都检出的样本）
data = json.load(open('experiments/freereg_multiedge/e56_channels.json'))
rows = [r for o in data for r in o['rows'] if r['type'] in ('sil', 'crease')]
chs = [c for c in ALL_CHANNELS if c in rows[0]['ch']]
C = np.zeros((len(chs), len(chs)))
for i, a in enumerate(chs):
    for j, b in enumerate(chs):
        sel = [r for r in rows if r['ch'][a][1] >= 1 and r['ch'][b][1] >= 1]
        xa = np.array([r['ch'][a][0] for r in sel]); xb = np.array([r['ch'][b][0] for r in sel])
        C[i, j] = np.corrcoef(xa, xb)[0, 1] if xa.std() > 1e-9 and xb.std() > 1e-9 else np.nan
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(C, vmin=-1, vmax=1, cmap='coolwarm')
ax.set_xticks(range(len(chs))); ax.set_xticklabels(chs, rotation=45)
ax.set_yticks(range(len(chs))); ax.set_yticklabels(chs)
for i in range(len(chs)):
    for j in range(len(chs)):
        ax.text(j, i, '%.2f' % C[i, j], ha='center', va='center', fontsize=7)
ax.set_title('offset correlation  ρ  (sil + crease pooled)'); plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout(); _show(fig)
""")

# ---------------------------------------------------------------- step 6
md(r"""## 6. 融合归因：同号 vs 异号

“异号样本占比”≠“异号贡献的降幅”。把每个样本的二次误差改善 `e_single² − e_fused²`
按两个通道误差的符号分层求和，才能看出降幅从哪来。

结果：**所有组合的 MSE 改善都有 86–110 % 来自异号样本**——两个通道错在参考两侧，
平均后恰好落回参考。这不是“真共识”，而且是否等于真实收益，取决于参考误差是否零均值、
是否与通道误差独立（评审给的 I_z 公式），当前无法识别。
""")

code(r"""def _both(ty, a, b):
    out = []
    for o in data:
        for r in o['rows']:
            if r['type'] == ty and r['ch'][a][1] >= 1 and r['ch'][b][1] >= 1:
                out.append((r['ch'][a][0], r['ch'][b][0]))
    return np.array(out)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for a_, (ty, ca, cb) in zip(ax, (('sil', 'rgb', 'd3d'), ('crease', 'd3d', 'cldn'))):
    X = _both(ty, ca, cb)
    ea, eb = X[:, 0], X[:, 1]
    ef = 0.5 * (ea + eb)
    imp = ea ** 2 - ef ** 2
    opp = np.sign(ea) != np.sign(eb)
    a_.bar(['opposite sign', 'same sign'],
           [imp[opp].sum() / imp.sum(), imp[~opp].sum() / imp.sum()],
           color=['#d62728', '#1f77b4'])
    a_.set_title('%s  %s+%s  n=%d\nsamples opposite: %.0f%%'
                 % (ty, ca, cb, len(X), 100 * opp.mean()))
    a_.set_ylabel('share of total MSE improvement')
plt.tight_layout(); _show(fig)
print('读法：异号样本往往只占 30-57 %，却贡献 86-110 % 的降幅；同号子集贡献很小甚至为负。')
""")

# ---------------------------------------------------------------- step 7
md(r"""## 7. 七对数据与评测不适定性

七对是**五个独立场景**（pair1/4 都是 `hotel_umd`，pair5/6 都是 `scene0457_01`），
而且只有 pair0 有“两个桶盖”这类元素。E50 的端到端 0/7 把其余六对算作“检测失败”，
实际是评测协议不适定——这一点必须和“检测能力”分开报。
""")

code(r"""scenes = ['mit_76_studyroom', 'hotel_umd', 'brown_cogsci_1', 'brown_cs_2',
          'hotel_umd', 'scene0457_01', 'scene0457_01']
fig, ax = plt.subplots(2, 4, figsize=(22, 7.5))
for pi in range(7):
    Q = load_pair(pi)
    a = ax.ravel()[pi]
    a.imshow(Q['image']); a.axis('off')
    a.set_title('pair %d  %s%s' % (pi, scenes[pi], '  [two bins]' if pi == 0 else ''))
ax.ravel()[-1].axis('off')
plt.tight_layout(); _show(fig)
print('独立场景：', sorted(set(scenes)))
""")

# ---------------------------------------------------------------- step 8
md(r"""## 8. 图像 ↔ 点云对应（plotly；点云投影到它自己的深度相机平面）

按项目约定：**左边图像（RGB 相机平面），右边点云投影到深度相机平面**，不同颜色的线连接像素与点。
每个**元素**一条线：图像侧元素质心 ↔ 点云侧元素质心（与 E14 匹配器使用的节点对应一致）。

> 关键：`cloud_305.npy` 本身就在**第 305 帧的相机坐标系**里（z 就是深度），所以“点云自己的
> 图像平面”= 用同一 K 做**恒等投影**，不需要 GT 位姿、也不需要虚拟相机。左边的 `color_295`
> 与右边的 305 帧是两个相邻视角，所以线不要求水平。
>
> 两端都是**人工标注**的角点质心（E14 的标注），不是检测结果；连的是元素身份（显式 ID），
> 不是两个相机平面里的二维最近邻。自动匹配见 E14/E50，检测见 §3b。
""")

code(r"""import json as _json, base64, io
from PIL import Image as _PIL
from experiments.freereg_elemgraph import e14_nodes as N

A_img = _json.load(open('idea-stage/pilots/mit76_annotation.json'))['image']
A_cld = _json.load(open('idea-stage/pilots/mit76_cloud3d_annotation.json'))['cloud3d']
P2 = np.array([[q['x'], q['y']] for q in A_img['points']], float)
X3 = np.array(A_cld['points'], float)
els = ['LB', 'RB', 'LW', 'RW', 'WC']
cols = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4']

# 点云原生相机平面：cloud_XXX.npy 已在第 XXX 帧相机坐标系里 -> 恒等投影（不用 GT）
zc = P['cloud'][:, 2].astype(float)
uc_ = K[0, 0] * P['cloud'][:, 0] / np.maximum(zc, 1e-6) + K[0, 2]
vc_ = K[1, 1] * P['cloud'][:, 1] / np.maximum(zc, 1e-6) + K[1, 2]
okc = (zc > 0.1) & (uc_ >= 0) & (uc_ < W) & (vc_ >= 0) & (vc_ < H)

def _proj(idx):
    Yc = X3[idx]                       # 3-D corners are in the cloud's own camera frame
    return np.stack([K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2],
                     K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]], 1)

# 元素级对应：每个元素一条线，连“图像侧质心”与“点云侧质心”。
# 这是 E14 匹配器真正使用的对应（节点质心），不靠两个相机平面里的二维最近邻猜角点。
pairs = []
for k, c in zip(els, cols):
    ii = list(N.ELEMENTS[k]['img']); cc = list(N.ELEMENTS[k]['cld'])
    uv_i, uv_c = P2[ii], _proj(cc)
    pairs.append((uv_i[:, 0].mean(), uv_i[:, 1].mean(),
                  uv_c[:, 0].mean(), uv_c[:, 1].mean(), c, k))

# 图像以 base64 PNG 放进 plotly 的布局图。y 轴反向（range=[H,0]）：
# 图上 y 坐标直接等于像素行 v，图像行 0 在顶部、点也画在 v，不会再出现 H-v 与背景错位。
buf = io.BytesIO(); _PIL.fromarray(img).resize((W // 2, H // 2)).save(buf, format='PNG')
src = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
X0 = 700.0
fig = go.Figure()
fig.add_layout_image(dict(source=src, xref='x', yref='y', x=0, y=0, sizex=W, sizey=H,
                          sizing='stretch', layer='below'))
fig.add_trace(go.Scatter(x=X0 + uc_[okc], y=vc_[okc], mode='markers',
                         marker=dict(size=1.2, color='#9a9a9a'), name='cloud (native plane)'))
for (u1, v1, u2, v2, c, _k) in pairs:
    fig.add_trace(go.Scatter(x=[u1, X0 + u2], y=[v1, v2], mode='lines',
                             line=dict(color=c, width=1.1), showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[u1], y=[v1], mode='markers', marker=dict(color=c, size=6),
                             showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[X0 + u2], y=[v2], mode='markers',
                             marker=dict(color=c, size=7, symbol='diamond'),
                             showlegend=False, hoverinfo='skip'))
for k, c in zip(els, cols):
    uv_i = P2[N.ELEMENTS[k]['img']]
    fig.add_trace(go.Scatter(x=[uv_i[:, 0].mean()], y=[uv_i[:, 1].mean()],
                             mode='text', text=[k], textfont=dict(color=c), showlegend=False))
fig.update_xaxes(range=[0, X0 + W + 20], showgrid=False, zeroline=False, visible=False)
fig.update_yaxes(range=[H, 0], showgrid=False, zeroline=False, visible=False,
                 scaleanchor='x', scaleratio=1)
fig.update_layout(width=1280, height=470, margin=dict(l=10, r=10, t=30, b=10),
                  title='left: image (u,v)   |   right: cloud in its OWN camera plane (u,v)')
display(fig)

# 静态版（plotly 在部分查看器里不渲染时，这一张一定可见；方向由 imshow 保证）
from matplotlib.patches import ConnectionPatch
figm, (axL, axR) = plt.subplots(1, 2, figsize=(15, 5.4))
axL.imshow(img); axL.set_title('image plane (u,v)'); axL.axis('off')
axR.scatter(uc_[okc], vc_[okc], s=0.6, c='#c8c8c8')
axR.set_xlim(0, W); axR.set_ylim(H, 0); axR.set_aspect('equal')
axR.set_title('cloud in its own camera plane (u,v); identity projection, no GT'); axR.axis('off')
for (u1, v1, u2, v2, c, _k) in pairs:
    axL.plot(u1, v1, 'o', color=c, ms=5)
    axR.plot(u2, v2, 'D', color=c, ms=6)
    figm.add_artist(ConnectionPatch(xyA=(u1, v1), coordsA=axL.transData,
                                    xyB=(u2, v2), coordsB=axR.transData,
                                    color=c, lw=1.0, alpha=0.75))
for k, c in zip(els, cols):
    uv_i = P2[N.ELEMENTS[k]['img']]
    axL.text(uv_i[:, 0].mean(), uv_i[:, 1].mean() - 14, k, color=c, ha='center', fontsize=9)
plt.tight_layout(); _show(figm)
print('correspondence lines:', len(pairs), '(plotly + static)')
""")

md(r"""## 9. 这张 notebook 没覆盖的部分

- 参考边本身的不确定性：折棱的 band 参数从 (4,14) 换到 (8,26)，位置中位变化 2.2–5.1 px；
  剪影稳定在 1–2 px。所以折棱的绝对误差只能做相对排序。
- 点云通道 `cldn/cldp` 用了 GT 位姿投影，是**上界**，不是可部署通道。
- 融合 RMS 的降幅要作为“相对 silver reference 的相消型收益”读；要识别真实收益，
  需要不依赖旧参考的人工盲标（评审建议：全部 20 条 sil 段，两名标注者 + 第三人裁决）。

完整数字与修正清单见 `research-wiki/ideas/E56_channel_study_results.md`。
""")

nb['cells'] = cells
out = 'idea-stage/pilots/e56_pipeline.ipynb'
nbf.write(nb, out)
print('written', out, len(cells), 'cells')
