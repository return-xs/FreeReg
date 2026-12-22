"""Replay D1–D3 for SUN3D mit_76_studyroom color_295 + cloud_305; no pose solve."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'output/freereg_coarsepose/sun3d_295_305_edges'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import nbformat as nb
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from experiments.freereg_coarsepose import continuous_global as cg
from experiments.freereg_coarsepose import target_rendered_field as tgt
from experiments.freereg_coarsepose import thresholdfree_features as tf
from experiments.freereg_coarsepose.render_scannet_target_depth import render_cloud

MAP = LinearSegmentedColormap.from_list('evidence', ['#cce3fd', '#84b9f3', '#257de0', '#0e3d7e'])
INK = '#191919'


def dense_fields(D, K):
    f = tf.local_features(D, K, stride=4)
    m = tf.plane_mixture(f, k_max=6)
    vc = f['vc']
    edge = tf.continuous_edge_field(f, m)['edge_score']
    norm = max(float(edge[vc].max()), 1e-6)
    return f, m, np.where(vc, edge / norm, np.nan)


def overlay(background, field):
    """Display continuous scores without thresholding or renormalizing each panel."""
    score = np.nan_to_num(field, nan=0.0)
    h, w = background.shape[:2]
    alpha = np.asarray(Image.fromarray(score.astype(np.float32)).resize((w, h), Image.Resampling.BILINEAR))
    alpha = (1.0 - (1.0 - np.clip(alpha, 0, 1)) ** 2)[..., None] * .94
    return (1 - alpha) * background + alpha * np.array([.05, .34, .78])


def header(fig, title, subtitle):
    fig.text(.041, .976, title, va='top', fontsize=24, color=INK, weight='bold')
    fig.text(.042, .902, subtitle, va='top', fontsize=11, color='#455767')


def image(ax, array, title, cmap=None, **kw):
    im = ax.imshow(array, cmap=cmap, **kw)
    ax.set_title(title, loc='left', color=INK, fontsize=12, pad=9, weight='semibold')
    ax.set_axis_off()
    return im


def make_figures(rgb, D, fs, ms, es, ft, mt, et, factor, support, stats):
    rgb = rgb.astype(float) / 255
    lo, hi = np.percentile(D, [2, 98])
    gray = .18 + .68 * (1 - np.clip((D - lo) / (hi - lo), 0, 1))
    base = np.repeat(gray[..., None], 3, axis=-1)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK})
    fig, ax = plt.subplots(2, 3, figsize=(13.4, 9.9))
    fig.subplots_adjust(left=.042, right=.965, top=.83, bottom=.105, hspace=.25, wspace=.065)
    header(fig, 'Where do the structural edges come from?', 'SUN3D · mit_76_studyroom  |  RGB frame 295 + point-cloud frame 305  |  Native views · no registration')
    image(ax[0, 0], rgb, '01  Source input · RGB 295')
    image(ax[0, 1], overlay(rgb * .68 + .25, es), '02  Source output · D3 on RGB')
    image(ax[0, 2], support.astype(float), '03  Target · observed pixels', 'Greys_r', vmin=0, vmax=1)
    image(ax[1, 0], base, '04  Target input · rendered depth')
    image(ax[1, 1], overlay(base, et), '05  Before · D3, no confidence')
    image(ax[1, 2], overlay(base, et * factor), '06  After · V2 confidence')
    fig.text(.042, .059, 'Blue opacity shows continuous edge weight; panels 05 and 06 share the same scale and depth background.', fontsize=10.5)
    fig.text(.042, .032, 'The confidence term reduces edge weight farther from actual cloud projections. It does not move edges or fill new geometry.', fontsize=10.5)
    fig.savefig(OUT / 'structure_edges.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, ax = plt.subplots(2, 4, figsize=(15.0, 8.4))
    fig.subplots_adjust(left=.04, right=.96, top=.80, bottom=.12, wspace=.10, hspace=.32)
    header(fig, 'D1–D3 and the target confidence correction', 'Top: RGB 295 camera · cached DA3 depth   /   Bottom: cloud 305 camera · native point-cloud projection')
    src_n = np.where(fs['vc'], fs['normal_var'], np.nan)
    tgt_n = np.where(ft['vc'], ft['normal_var'], np.nan)
    np99 = max(float(np.nanpercentile(np.concatenate([src_n.ravel(), tgt_n.ravel()]), 99)), 1e-9)
    for row, nvar, m, e in [(0, src_n, ms, es), (1, tgt_n, mt, et)]:
        items = [(nvar, 'D1 · normal variation', 0, np99),
                 (m['ent_map'], f"D2 · plane entropy (K={m['K']})", 0, 1),
                 (e, 'D3 · edge weight', 0, 1)]
        for j, (field, title, a, b) in enumerate(items):
            im = image(ax[row, j], field, title, MAP, vmin=a, vmax=b, interpolation='nearest')
            fig.colorbar(im, ax=ax[row, j], fraction=.048, pad=.023)
    ax[0, 3].set_axis_off()
    ax[0, 3].text(.025, .72, 'No target confidence\nis applied to the\nsource branch.', transform=ax[0, 3].transAxes,
                  fontsize=15, color='#455767', va='center')
    im = image(ax[1, 3], factor, 'V2 · weight multiplier', MAP, vmin=.5, vmax=1, interpolation='nearest')
    fig.colorbar(im, ax=ax[1, 3], fraction=.048, pad=.023)
    fig.text(.041, .069, f"Target projected support: {stats['support_pct']:.1f}% of pixels · median projected spacing {stats['spacing_px']:.2f} px · confidence bandwidth {stats['sigma_px']:.2f} px.", fontsize=11)
    fig.text(.041, .041, 'D1 display clipped at pooled P99 only. D2 entropy is model assignment uncertainty, not ground-truth edge confidence. D3 edges are soft weights.', fontsize=10)
    fig.savefig(OUT / 'd1_d3_detail.png', dpi=165, facecolor='white')
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(12.6, 5.65))
    fig.subplots_adjust(left=.043, right=.954, top=.79, bottom=.20, wspace=.12)
    header(fig, 'What V2 changes on the target side', 'Same rendered depth and D3 field, in the native camera of cloud 305')
    for a, data, title in zip(ax, (et, et * factor, et * (1 - factor)),
                              ('Before · D3', 'After · D3 × confidence', 'Removed edge weight')):
        diff = a is ax[2]
        im = image(a, data, title, MAP, vmin=0, vmax=.5 if diff else 1, interpolation='nearest')
        fig.colorbar(im, ax=a, fraction=.048, pad=.028, ticks=[0, .25, .5] if diff else [0, .5, 1])
    removed = 100 * (1 - stats['weight_sum_after'] / stats['weight_sum_before'])
    fig.text(.043, .104, f'{removed:.1f}% less total edge weight across the same {stats["target_sampled_points"]:,} sampled points; no points or edges were moved.', fontsize=11)
    fig.text(.043, .061, 'Before and after share a 0–1 scale. The difference panel uses 0–0.5 to show where weight was removed.', fontsize=10.5)
    fig.savefig(OUT / 'target_weight_change.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pilots = ROOT / 'idea-stage/pilots'
    p = json.loads((pilots / 'hard7_pairs.json').read_text())[0]
    assert (p['ds'], p['scene'], p['image'], p['cloud']) == ('sun3d_gen', 'mit_76_studyroom', 'color_295.png', 'cloud_305.npy')
    base = ROOT.parent / 'datasets' / p['ds'] / 'data' / p['scene']
    with Image.open(base / p['image']) as src:
        rgb = np.array(src.convert('RGB'))
    K = np.loadtxt(base / 'camera-intrinsics.txt').reshape(3, 3)
    ds = np.load(pilots / 'da3_depth/0.npy', allow_pickle=False)
    C = np.load(base / p['cloud'], allow_pickle=False)
    H, W = rgb.shape[:2]
    assert ds.shape == (H, W) == (480, 640)
    captured = {}

    def capture(D, intr, **kwargs):
        result = cg.build_structural_cloud(D, intr, **kwargs)
        captured.update(D=D, result=result)
        return result

    # Run the actual V2 entry point. The wrapper records its depth and the
    # same D1–D3 cloud before confidence, without changing algorithm outputs.
    with patch.object(tgt, 'build_structural_cloud', side_effect=capture):
        P, N, wa, tr, meta = tgt.build_rendered_target_field(C, K, H, W)
    D = captured['D']; Pb, Nb, wb, trb = captured['result']
    for a, b in ((P, Pb), (N, Nb), (tr, trb), (D, render_cloud(C, K))):
        np.testing.assert_array_equal(a, b)
    support, uv = tgt.visible_support(C, K, H, W)
    dist = ndi.distance_transform_edt(~support)
    multiplier = meta['conf_floor'] + (1.0 - meta['conf_floor']) * np.exp(-.5 * (dist / meta['sigma_px']) ** 2)
    fs, ms, es = dense_fields(ds, K)
    ft, mt, et = dense_fields(D, K)
    uv_p = np.rint(P[:, :2] / P[:, 2, None] * [K[0, 0], K[1, 1]] + K[:2, 2]).astype(int)
    u, v = uv_p.T
    factor = multiplier[::4, ::4]
    np.testing.assert_allclose(wb, et[v // 4, u // 4], atol=1e-12)
    np.testing.assert_array_equal(wa, (wb * multiplier[v, u]).astype(np.float32))
    stats = dict(pair=p, source_depth='idea-stage/pilots/da3_depth/0.npy',
                 cloud_input_points=len(C), target_sampled_points=len(P),
                 source_K=ms['K'], target_K=mt['K'], support_pct=float(support.mean()*100),
                 weight_sum_before=float(wb.sum()), weight_sum_after=float(wa.astype(float).sum()),
                 multiplier_min=float(multiplier[v, u].min()),
                 multiplier_median=float(np.median(multiplier[v, u])), **meta)
    (OUT / 'summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n')
    make_figures(rgb, D, fs, ms, es, ft, mt, et, factor, support, stats)
    cells = [nb.v4.new_markdown_cell('''# SUN3D 295→305：关键结构边缘前后对照
左侧 RGB 是第 295 帧，右侧点云在第 305 帧原生相机平面中；不做配准，不画对应线。目标侧前后共用同一渲染深度、D1–D3、连续边权显示和点位置，只对比 V2 置信度重加权。''')]
    for i, name in enumerate(('structure_edges.png', 'target_weight_change.png', 'd1_d3_detail.png'), 1):
        import base64
        src = f"from IPython.display import Image, display\nfrom pathlib import Path\np = Path('{name}')\nif not p.is_file():\n    p = Path('output/freereg_coarsepose/sun3d_295_305_edges') / p\ndisplay(Image(filename=str(p)))"
        png = base64.b64encode((OUT / name).read_bytes()).decode('ascii')
        cells.append(nb.v4.new_code_cell(src, execution_count=i,
                     outputs=[nb.v4.new_output('display_data', data={'image/png': png, 'text/plain': name})]))
    document = nb.v4.new_notebook(cells=cells)
    nb.validate(document)
    nb.write(document, OUT / 'SUN3D_295_305_edges.ipynb')
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
