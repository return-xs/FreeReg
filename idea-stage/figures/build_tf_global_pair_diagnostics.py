"""Build the TF-Global offline diagnostic notebook from the existing ScanNet test24 runs.

Run from the project checkout with the return-freereg Python. --execute stores
all notebook outputs and PNG previews. No registration search or training runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/freereg_coarsepose/thresholdfree/pair_diagnostics'
RUNS = OUT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import Image as NotebookImage, display
from matplotlib.colors import BoundaryNorm, ListedColormap, LinearSegmentedColormap
from matplotlib.lines import Line2D
from PIL import Image
from plotly.subplots import make_subplots

from experiments.freereg_arch.data_io import load_intrinsics_from_files
from experiments.freereg_biedge.eval_protocol import pose_metrics
from experiments.freereg_coarsepose import thresholdfree_features as tf
from experiments.freereg_coarsepose.cloud_struct_region import CFG, build_target_cloud_region
from experiments.freereg_edgepx.dense_points import load_dense_depth

# Dataviz reference palette (light). Orange also has a different marker and a text label.
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SCALE = ['#cce3fd', '#84b9f3', BLUE, '#0e3d7e']
CM = LinearSegmentedColormap.from_list('structural', SCALE)
EXCLUDED = 'scene0025_01:0->5'  # Archived early/final global both fail; both pose errors worsen.


def read_json(path):
    return json.loads(path.read_text())


def rows_by_id(name, key):
    return {r['pair_id']: r for r in read_json(RUNS / f'test24_{name}.json')[key]}


def rows_to_show():
    manifest = read_json(ROOT / 'output/freereg_arch/manifests/scannet_test24.json')['pairs']
    overlaps = {r['pair_id']: r['overlap'] for r in read_json(RUNS / 'overlap_screen_source.json')['test24']}
    included = [r for r in manifest if overlaps[r['pair_id']] is not None and overlaps[r['pair_id']] >= .5]
    return [(r, overlaps[r['pair_id']], True) for r in included] + [
        (next(r for r in manifest if r['pair_id'] == EXCLUDED), overlaps[EXCLUDED], False)]


def structural(depth, K):
    feat = tf.local_features(depth, K, stride=4)
    mix = tf.plane_mixture(feat, k_max=6)
    edge = tf.continuous_edge_field(feat, mix)['edge_score']
    vc = feat['vc']
    points, normals = feat['X'][vc].astype(float), feat['N'][vc].astype(float)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    w = edge[vc].astype(float)
    w /= max(float(w.max()), 1e-6)
    ids = np.sort(np.random.RandomState(1).choice(len(points), min(2500, len(points)), replace=False))
    row, col = np.nonzero(vc)
    uv = np.column_stack([feat['xs0'][col], feat['ys0'][row]])[ids]
    return dict(feat=feat, mix=mix, edge=edge, P=points[ids], N=normals[ids], w=w[ids], uv=uv,
                confidence=mix['resp'][ids].max(1), entropy=mix['entropy'][ids])


def load_pair(row, overlap, included):
    pid = row['pair_id']
    rgb = np.array(Image.open(row['source_rgb']).convert('RGB'))
    da3_path = Path(row['source_depth_da3'])
    if hashlib.md5(da3_path.read_bytes()).hexdigest() != row['hashes']['source_depth_da3']:
        raise ValueError(f'Source depth differs from the archived run: {pid}')
    ds = np.load(da3_path).astype(np.float32)
    ds[~np.isfinite(ds) | (ds <= 0)] = 0
    dt, _ = load_dense_depth(ROOT / 'data/scannet' / row['scene'] / 'query' / f"{row['tgt']}.dense.depth.png")
    with Image.open(row['target_raw_depth']) as raw:
        h, w = raw.height, raw.width
    ks, kt = load_intrinsics_from_files(rgb.shape, (h, w), row['source_pix_calib'], row['target_pix_calib'])
    if ds.shape != rgb.shape[:2] or dt.shape != (h, w):
        raise ValueError(f'RGB/DA3 or raw/dense pixel grid mismatch: {pid}')
    source, target = structural(ds, ks), structural(dt, kt)
    # The old target front end does not produce a source-side counterpart.
    _, legacy_info, legacy = build_target_cloud_region({'Kt': kt}, dt)
    run = rows_by_id('TF_GLOBAL', 'records')[pid]
    v1 = rows_by_id('TF_GLOBAL_v1', 'records')[pid]
    stored = rows_by_id('TF_GLOBAL_metrics', 'pairs')[pid]
    assert len(source['P']) == run['n_src'] and len(target['P']) == run['n_tgt']
    pred, old = np.asarray(run['T']), np.asarray(v1['T'])
    # Identical direction to eval_coarsepose.load_gt, not the inverse evaluator direction.
    gt = np.linalg.inv(np.loadtxt(row['target_pose'])) @ np.loadtxt(row['source_pose'])
    pm = pose_metrics(gt, pred)
    np.testing.assert_allclose([pm['rre'], pm['rte']], [stored['rre'], stored['rte']], atol=1e-6)
    return dict(pid=pid, overlap=overlap, included=included, rgb=rgb, Dt=dt, source=source, target=target,
                legacy=legacy, legacy_info=legacy_info, run=run, old=old, pred=pred, gt=gt)


def description(pair):
    return f"{pair['pid']} | overlap.txt {pair['overlap']:.2%} | " + (
        'included in test24 ≥50% slice' if pair['included'] else 'LOW OVERLAP — diagnostic only')


def pose_label(gt, T):
    result = pose_metrics(gt, T)
    return f"{result['rre']:.2f}° / {result['rte']:.3f} m"


def overview(pairs):
    return pd.DataFrame([{'Pair': p['pid'], 'Overlap.txt': f"{p['overlap']:.2%}",
                          'Role': '≥50% subset' if p['included'] else 'Excluded example',
                          'Early global v1 (° / m)': pose_label(p['gt'], p['old']),
                          'TF-Global (° / m)': pose_label(p['gt'], p['pred'])} for p in pairs])


def marker_points(X, label, **kwargs):
    return go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode='markers', name=label, **kwargs)


def plotly_layout(fig, *, legend=False):
    fig.update_layout(template='plotly_white', height=470, margin=dict(l=12, r=12, t=56, b=12),
                      showlegend=legend, legend=dict(orientation='h', y=1.12),
                      font=dict(color='#191919'))
    fig.update_scenes(aspectmode='data', xaxis_title='x (m)', yaxis_title='y (m)', zaxis_title='z (m)',
                      camera=dict(up=dict(x=0, y=-1, z=0), eye=dict(x=1.2, y=-1.25, z=-1.4)))
    return fig


def native_clouds(pair):
    fig = make_subplots(rows=1, cols=2, specs=[[{'type': 'scene'}] * 2], horizontal_spacing=.08,
                        subplot_titles=('RGB / DA3 backprojection · source camera',
                                        'Point-cloud depth backprojection · target camera'))
    for col, side in enumerate(('source', 'target'), 1):
        data = pair[side]
        custom = np.column_stack((data['uv'], data['w'], data['N'], data['confidence'], data['entropy']))
        fig.add_trace(marker_points(data['P'], side, customdata=custom, marker=dict(
            size=2.8, opacity=.88, color=data['w'], coloraxis='coloraxis'),
            hovertemplate='u=%{customdata[0]:.0f}, v=%{customdata[1]:.0f}<br>edge=%{customdata[2]:.3f}'
                          '<br>n=(%{customdata[3]:.2f}, %{customdata[4]:.2f}, %{customdata[5]:.2f})'
                          '<br>max posterior=%{customdata[6]:.3f}, entropy=%{customdata[7]:.3f}'
                          '<br>xyz=(%{x:.2f}, %{y:.2f}, %{z:.2f}) m<extra>%{fullData.name}</extra>'), row=1, col=col)
    fig.update_layout(coloraxis=dict(colorscale=SCALE, cmin=0, cmax=1,
                                    colorbar=dict(title='Relative edge<br>weight', thickness=13)))
    return plotly_layout(fig)


def apply_pose(P, T):
    return P @ T[:3, :3].T + T[:3, 3]


def aligned(pair):
    p, q = pair['source']['P'], pair['target']['P']
    return q, [apply_pose(p, pair[k]) for k in ('old', 'pred', 'gt')]


def overlays(pair):
    q, sources = aligned(pair)
    fig = make_subplots(rows=1, cols=3, specs=[[{'type': 'scene'}] * 3], horizontal_spacing=.028,
                        subplot_titles=('Before · early global v1', 'After · TF-Global', 'GT pose · reference only'))
    bounds = np.concatenate([q, *sources])
    lo, hi = bounds.min(0), bounds.max(0)
    pad = np.maximum((hi - lo) * .04, .02)
    for col, s in enumerate(sources, 1):
        for label, pts, color, symbol in (('Target · depth', q, BLUE, 'circle'),
                                          ('Source · DA3', s, ORANGE, 'diamond')):
            fig.add_trace(marker_points(pts, label, legendgroup=label, showlegend=col == 1,
                                        marker=dict(size=2.4, color=color, symbol=symbol, opacity=.70)), row=1, col=col)
    fig.update_scenes(xaxis_range=[lo[0]-pad[0], hi[0]+pad[0]], yaxis_range=[lo[1]-pad[1], hi[1]+pad[1]],
                      zaxis_range=[lo[2]-pad[2], hi[2]+pad[2]])
    # An explicit common aspect ratio avoids Plotly re-fitting each panel's geometry.
    f = plotly_layout(fig, legend=True)
    extent = hi - lo + 2 * pad
    aspect = extent / max(extent)
    return f.update_scenes(aspectmode='manual', aspectratio=dict(zip('xyz', aspect)))


def save_preview(fig, pair, kind):
    stem = pair['pid'].replace(':', '_').replace('->', '_to_')
    path = OUT / 'previews' / f'{stem}_{kind}.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    # Explicit saved MIME output works without Plotly, a live kernel, or a
    # particular Matplotlib backend when the reader opens the notebook.
    display(NotebookImage(filename=str(path), width=1120))


def native_preview(pair):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), subplot_kw={'projection': '3d'}, layout='constrained')
    for ax, side, label in zip(axes, ('source', 'target'), ('Source · RGB / DA3', 'Target · dense depth')):
        data = pair[side]
        x, y, z = data['P'].T
        sc = ax.scatter(x, z, -y, c=data['w'], s=4, cmap=CM, vmin=0, vmax=1,
                        linewidths=0, depthshade=False)
        ax.set(title=f'{label} · {len(x)} points', xlabel='x (m)', ylabel='z (m)', zlabel='−y (m)')
        ax.set_box_aspect(np.maximum(np.ptp(data['P'], axis=0)[[0, 2, 1]], 1e-6))
        ax.view_init(elev=20, azim=-65)
    fig.colorbar(sc, ax=axes, shrink=.68, pad=.06, label='Relative edge weight')
    fig.suptitle(description(pair) + ' · native camera frames', fontsize=10)
    save_preview(fig, pair, 'native')


def pose_preview(pair):
    q, sources = aligned(pair)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharex=True, sharey=True, layout='constrained')
    titles = [f"Before · early global v1\n{pose_label(pair['gt'], pair['old'])}",
              f"After · TF-Global\n{pose_label(pair['gt'], pair['pred'])}", 'GT pose · reference only']
    for ax, p, name in zip(axes, sources, titles):
        ax.scatter(q[:, 0], q[:, 2], s=2, c=BLUE, alpha=.56, marker='o', linewidths=0)
        ax.scatter(p[:, 0], p[:, 2], s=2.5, c=ORANGE, alpha=.62, marker='D', linewidths=0)
        ax.set(title=name, xlabel='x (m)', aspect='equal'); ax.grid(color='#e7e7e7', lw=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('z (m)')
    fig.suptitle(description(pair) + ' · target camera, top-down x–z', fontsize=10)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=BLUE, label='Target · depth'),
                        Line2D([], [], marker='D', ls='', color=ORANGE, label='Source · DA3')],
               loc='outside lower center', ncols=2, frameon=False)
    save_preview(fig, pair, 'pose')


def front_end_preview(pair):
    data, legacy = pair['target'], pair['legacy']
    f, mix, vc = data['feat'], data['mix'], data['feat']['vc']
    dep, normal, v = legacy['Ds'], legacy['N'], legacy['vs']
    # Exact local depth and normal gates on horizontal neighbours only. The old
    # grower also uses a seed normal, seed residual, connectivity and later filters.
    valid = v[:, :-1] & v[:, 1:]
    a, b = normal[:, :-1], normal[:, 1:]
    la, lb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    dot = np.abs(np.sum(a*b, axis=-1)) / np.maximum(la*lb, 1e-9)
    passed = (np.abs(dep[:, 1:] - dep[:, :-1]) <= CFG['jump_thr']) & (la >= .5) & (lb >= .5) & (
        dot >= np.cos(np.deg2rad(CFG['local_ang'])))
    gate = np.full(v.shape, np.nan); gate[:, :-1] = np.where(valid, passed.astype(float), np.nan)
    labels = legacy['labels']
    # Show the largest retained region separately without treating component IDs as ordinal.
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    largest = ids[counts.argmax()] if len(ids) else -999
    hard = np.where(v, np.where(labels == largest, 2, np.where(labels >= 0, 1, 0)), np.nan)
    bc = np.zeros(v.shape, float)
    for i, kind in enumerate(('B', 'C', 'P'), 1):
        bc[legacy['btype'] == kind] = i
    bc[~v] = np.nan
    max_post = np.full(vc.shape, np.nan); max_post[vc] = mix['resp'].max(1)
    fig, ax = plt.subplots(3, 3, figsize=(11.6, 8.1), layout='constrained')
    fig.suptitle(description(pair) + ' · same target depth camera', fontsize=10)
    extent = (-.5, pair['Dt'].shape[1]-.5, pair['Dt'].shape[0]-.5, -.5)

    def panel(r, c, arr, title, *, vmin=None, vmax=None, cats=None):
        a = ax[r, c]
        if cats:
            colors, labels = zip(*cats)
            im = a.imshow(arr, cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(len(cats)+1)-.5, len(cats)),
                          interpolation='nearest', extent=extent)
            cb = fig.colorbar(im, ax=a, shrink=.72, ticks=range(len(cats))); cb.ax.set_yticklabels(labels)
        else:
            im = a.imshow(arr, cmap=CM, vmin=vmin, vmax=vmax, interpolation='nearest', extent=extent)
            fig.colorbar(im, ax=a, shrink=.72)
        a.set_title(title, fontsize=9); a.set_xticks([]); a.set_yticks([])
        a.set_facecolor('#f1f1f1')

    def cap(arr):
        finite = arr[np.isfinite(arr)]
        return max(float(np.quantile(finite, .99)), 1e-8)  # Display clip only.

    tr = np.where(vc, f['tangent_res'] * 1000, np.nan)
    nv = np.where(vc, f['normal_var'], np.nan)
    panel(0, 0, gate, 'D1 before · two local gates', cats=[(ORANGE, 'reject'), (BLUE, 'pass')])
    panel(0, 1, tr, 'D1 after · tangent residual (mm)', vmin=0, vmax=cap(tr))
    panel(0, 2, nv, 'D1 after · normal variation', vmin=0, vmax=cap(nv))
    panel(1, 0, hard, f"D2 before · {pair['legacy_info']['n_regions']} retained regions",
          cats=[('#eeeeee', 'unassigned'), (ORANGE, 'other'), (BLUE, 'largest')])
    panel(1, 1, max_post, f"D2 after · max posterior (K={mix['K']})", vmin=0, vmax=1)
    panel(1, 2, mix['ent_map'], 'D2 after · posterior entropy', vmin=0, vmax=1)
    panel(2, 0, bc, 'D3 before · legacy B/C/P skeleton',
          cats=[('#eeeeee', 'none'), (BLUE, 'B'), (ORANGE, 'C'), (AQUA, 'P')])
    panel(2, 1, np.where(vc, mix['post_boundary'], np.nan), 'D3 input · posterior boundary', vmin=0, vmax=1)
    panel(2, 2, np.where(vc, data['edge'], np.nan), 'D3 after · continuous edge score', vmin=0, vmax=1)
    save_preview(fig, pair, 'front_end')


def ranking(pair):
    # Current-code rescoring did not reproduce the archived scores. Do not
    # substitute a reconstructed score or imply the old selector was replayed.
    values = [dict(T=np.asarray(c['T']), rank=i, archived=c['score'],
                   **pose_metrics(pair['gt'], c['T']))
              for i, c in enumerate(pair['run']['cands'], 1)]
    assert values and np.allclose(values[0]['T'], pair['pred'])
    scores = np.array([v['archived'] for v in values])
    assert np.isfinite(scores).all() and np.all(np.diff(scores) <= 0)
    np.testing.assert_allclose(scores[0], pair['run']['score'], atol=1e-12)
    return pd.DataFrame(values).drop(columns=['T', 'rr', 'abstain', 'pred_scale'])


def ranking_preview(pair):
    tab = ranking(pair)
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.1), sharex=True, layout='constrained')
    for ax, (col, label) in zip(axes, [('archived', 'Archived score'), ('rre', 'RRE (°)'), ('rte', 'RTE (m)')]):
        ax.scatter(tab['rank'], tab[col], c='#777777', s=20, label='Saved candidates')
        ax.scatter(1, tab.iloc[0][col], c=BLUE, s=52, marker='D', label='Stored winner')
        ax.set(xlabel='Stored rank (1 = winner)', ylabel=label)
        ax.set_xticks(sorted(set([1, 5, 10, 15, len(tab)]) & set(tab['rank'])))
        ax.grid(color='#e7e7e7', lw=.5); ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False)
    fig.suptitle(description(pair) + ' · archived top 20 candidates', fontsize=10)
    save_preview(fig, pair, 'ranking')
    return tab


def build_notebook(execute=False):
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [md('''# TF-Global：四对真实结构点云与 D1–D5 前后对照

**打开即可看图**：每对先放已嵌入的 PNG，再放单独的 Plotly 交互单元。部分查看器不支持 Plotly 或会隐藏 Notebook 输出；可点每对标题下的 PNG 链接，不需要启动内核。

**口径**：ScanNet 历史 `test24`，前三对是 `overlap.txt ≥50%` 的全部样本；最后一对是事后挑选的低覆盖反例，早期和最终版均失配，且最终版两项误差都恶化，不参与汇总。这不是全量正式评测，也不是逐模块消融。RRE/RTE 都在历史源→目标约定下计算；不把历史 20°/0.5 m RR 当作当前 RMSE RR。已有输出；如需复跑，请使用 `return-freereg` 内核。

**读图顺序**：① 原生 3D 点云；② D1–D3 点云侧前端对照；③ D4/D5 早期全局 v1 → 最终姿态 → GT 姿态参考；④ D5 归档候选排序。源端是 RGB 相机的 DA3 深度反投影，目标端是目标深度相机的 dense depth 反投影。两边按当前代码重建，采样都是 stride 4 / 2500 / seed 1（均匀抽取有效几何点，并非只取边缘点）。历史位姿直接读存档；不能保证重建点权重与当时运行逐值一致。GT 只用于离线叠合与误差，GT 叠合也仍使用原 DA3 点，因此可能保留单目深度的偏差。没有输出匹配线：最终方法不导出 2D–3D 对应集，近邻是姿态相关的内部支持。'''), code('''from pathlib import Path
import sys
import plotly.io as pio
from IPython.display import display

root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / 'idea-stage/figures/build_tf_global_pair_diagnostics.py').is_file())
sys.path.insert(0, str(root / 'idea-stage/figures'))
import build_tf_global_pair_diagnostics as viz
# JupyterLab / VS Code with Plotly renderer. PNG outputs are independent.
pio.renderers.default = 'plotly_mimetype'
pairs = [viz.load_pair(*args) for args in viz.rows_to_show()]
display(viz.overview(pairs))'''), md('''## 阅读 D1–D5 对照的边界

- **D1**：旧图只画横向相邻像素的两道局部门（0.08 m、16°，带法向有效性），不是整个区域生长。新图画连续切平面残差、法向变化；色标只在 D1 连续图按图内 P99 截断，显示不改变算法。
- **D2**：旧图重点标出最大保留区域，其余区域归为 other，不用区域 ID 做连续色标；新图显示最大后验和归一化熵（只是模型内分配集中度，不是跨模态匹配置信度）。K 最大为 6，`K=6` 可能只是撞到搜索上界。旧新网格分别 stride 2/4。
- **D3**：旧 B/C/P 是骨架化的离散遮挡边/折线/弱候选；新场保留连续结构权重，并不定义相同分类。常量零特征在旧右秩=`1`，新中秩=`0.5` × 幅度=`0`；非零常量则不保证为零。
- **D4**：三组叠图同 pair、同结构点、同坐标范围，比较 `test24_TF_GLOBAL_v1.json` 与 `test24_TF_GLOBAL.json` 的归档位姿，不重新搜索，不是单模块消融。未用 `TF_ICP` 作比较基线：其旧源码错传权重参数、吞掉更新异常。
- **D5**：可看最终运行**归档的前 20 个候选**的分数排序与离线误差。当前代码对保存的位姿重评分未复现归档分数，因此不绘制或宣称 `robust-only → composite` 的选择器对照；原因未定位。GT 没有参与候选排序，误差只作纵轴。'''), md('''**来源**：详见 [D1–D5 诊断记录](../../../../idea-stage/TF_GLOBAL_PAIR_DIAGNOSTICS_20261217.md)。''')]
    for i, (row, overlap, included) in enumerate(rows_to_show()):
        role = '≥50% 样本' if included else '排除反例：不计入 ≥50% 小计'
        stem = row['pair_id'].replace(':', '_').replace('->', '_to_')
        links = ' · '.join(f'[{label}](previews/{stem}_{kind}.png)' for kind, label in
                           [('native', '双侧结构点云'), ('front_end', 'D1–D3'), ('pose', '位姿前后'), ('ranking', 'D5 排名')])
        cells += [md(f"## {row['pair_id']} · {overlap:.2%} · {role}\n\n直接打开 PNG：{links}"),
                  code(f"p = pairs[{i}]\nviz.native_preview(p)"),
                  code("display({side: {'BIC(K)': p[side]['mix']['bic_all'],\n                'K': p[side]['mix']['K'], 'n_sampled': len(p[side]['P'])}\n         for side in ('source', 'target')})\nviz.front_end_preview(p)"),
                  code('viz.pose_preview(p)'),
                  code('candidates = viz.ranking_preview(p)\ndisplay(candidates.round(6))'),
                  md('**可选：交互 3D**（需查看器支持 Plotly；不影响上方静态图）'),
                  code('viz.native_clouds(p).show()'),
                  code('viz.overlays(p).show()')]
    nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {
        'display_name': 'Python 3 (return-freereg via current environment)', 'language': 'python', 'name': 'python3'}})
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'TF_Global_pairs.ipynb'
    if execute:
        from nbclient import NotebookClient
        NotebookClient(nb, resources={'metadata': {'path': str(ROOT)}}, timeout=300).execute()
    nbformat.validate(nb)
    staged = target.with_suffix('.ipynb.new')
    nbformat.write(nb, staged)
    staged.replace(target)
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    build_notebook(parser.parse_args().execute)
