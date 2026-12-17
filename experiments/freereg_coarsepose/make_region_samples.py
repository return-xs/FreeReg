"""Extract a few visual samples of the region-growing + boundary-containment
cloud-side representation (no formal experiment/GT)."""
import sys, json, time
from pathlib import Path
import numpy as np, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_arch import data_io
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import region_sample_probe as RP, cloud_struct as CS, cloud_region_edges as CE

PAIRS = [
    ('scene0642_02', '0', '1'),
    ('scene0661_00', '18', '19'),
    ('scene0588_02', '0', '1'),
]
OUT = ROOT / 'output/freereg_coarsepose/samples'; OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / 'idea-stage/figures/region_samples_3pairs.png'

rows = []
stats = []
for scene, src, tgt in PAIRS:
    man = json.load(open(ROOT / 'output/freereg_arch/manifests/scannet_dev24.json'))
    row = [r for r in man['pairs'] if r['scene'] == scene and r['src'] == src and r['tgt'] == tgt][0]
    assets = data_io.load_pair_assets(row, view_ns='coarse')
    dp = ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.dense.depth.png'
    D, vt = DP.load_dense_depth(dp)
    out = RP.extract_regions(
        D, assets['Kt'], min_px=180, max_rms=.10, local_ang=16, global_ang=32,
        plane_tol=.12, merge_ang=20, merge_rms=.12, merge_dist=.12,
        absorb_ang=32, absorb_tol=.12,
        contain_ratio=.80, contain_frac=.55, crease_deg=22, min_boundary_comp=8)
    info = out['meta']
    # key-structure edges extracted from the final retained regions
    edges = CE.extract_region_edges(out['labels'], out['info'], out['Dc'], out['vc'],
                                    occl_jump=0.085, crease_deg=22.0, min_comp=8)
    einfo = edges['info']
    # old noisy skeleton from previous dense-grid cloud_struct
    t0 = time.time(); _, old_info, old_maps = CS.build_target_cloud(assets, D); dt_old = time.time() - t0
    stats.append(dict(pair=f'{scene}:{src}->{tgt}', n_regions=info['n_regions'],
                      n_suppressed=info['n_suppressed'],
                      inner_suppressed=info['n_inner_boundary_suppressed'],
                      n_frag_merged=info.get('n_frag_merged', 0),
                      frag_merged_px=info.get('frag_merged_px', 0),
                      frag_merged=info.get('frag_merged', []),
                      n_plane_merges=info.get('n_plane_merges', 0),
                      plane_merges=info.get('plane_merges', []),
                      n_gap_attached=info.get('n_gap_attached', 0),
                      boundary_px=einfo['n_edge_px'],
                      B=einfo['n_B'], C=einfo['n_C'], P=einfo['n_P'],
                      seg_B=einfo['n_seg_B'], seg_C=einfo['n_seg_C'], seg_P=einfo['n_seg_P'],
                      old_B=old_info['n_edges_B'], old_C=old_info['n_edges_C'],
                      old_skel=old_info['n_skel'], time_new=round(info['time_s'], 2), time_old=round(dt_old, 2)))
    rows.append((row['pair_id'], D, vt, out, old_maps, old_info, edges))

fig, ax = plt.subplots(len(rows), 4, figsize=(19, 4.2 * len(rows)))
for r, (pid, D, vt, out, old_maps, old_info, edges) in enumerate(rows):
    Dc = out['Dc']; lab = out['labels']; bm = edges['edge_mask']; bt = edges['edge_type']
    vc = out['vc']; H, W = Dc.shape
    ys0, xs0 = out['meta']['ys0'], out['meta']['xs0']
    # depth
    ax[r, 0].imshow(np.where(vc, Dc, np.nan), cmap='turbo', vmin=0, vmax=np.nanpercentile(Dc[vc], 95))
    ax[r, 0].set_title(f'{r+1}. target dense depth (holes=inf)'); ax[r, 0].axis('off')
    # regions colored
    nr = out['meta']['n_regions']
    rng = np.random.RandomState(3 + r)
    max_lab = int(lab.max()) + 1 if (lab >= 0).any() else 1
    pal = rng.uniform(0.15, 0.95, size=(max(max_lab + 1, nr + 3, 3), 3))
    rgb = np.ones((H, W, 3), float)  # white = valid but unlabeled/background
    for j in out['info'].keys():
        m = lab == j
        if m.any(): rgb[m] = pal[int(j) % len(pal)]
    rgb[~vc] = 0.0
    if out['suppressed']:
        for sid in out['suppressed']:
            # highlight suppressed region holes: derive from btype? not stored; skip mask
            pass
    ax[r, 1].imshow(rgb)
    ax[r, 1].set_title(f'retained regions={nr}, suppressed={out["meta"]["n_suppressed"]}')
    ax[r, 1].axis('off')
    # new boundaries by type on grayscale depth
    ax[r, 2].imshow(np.where(vc, Dc, np.nan), cmap='gray')
    ys, xs = np.nonzero(bm & vc)
    ys_g, xs_g = ys0[ys], xs0[xs]  # not used for axes? use coarse axes coordinates directly
    for typ, c in (('B', '#1f77ff'), ('C', '#ff2222'), ('P', '#22aa22')):
        m = np.array([[bt[y, x] == typ for x in range(W)] for y in range(H)])
        yy, xx = np.nonzero(m)
        if len(yy): ax[r, 2].scatter(xx, yy, s=0.7, c=c, label=f'{typ} ({len(yy)} px)')
    ax[r, 2].set_title('key structure edges from retained regions (C=red, B=blue, P=green)')
    ax[r, 2].legend(loc='upper right', fontsize=6); ax[r, 2].axis('off')
    # old noise skeleton for comparison
    ax[r, 3].imshow(np.where(vt[::2, ::2], D[::2, ::2], np.nan), cmap='gray')
    yy, xx = np.nonzero(old_maps['skC']); ax[r, 3].scatter(xx, yy, s=0.5, c='#ff2222', label=f'old C ({int(old_maps["skC"].sum())} px)')
    yy, xx = np.nonzero(old_maps['skB']); ax[r, 3].scatter(xx, yy, s=0.5, c='#1f77ff', label=f'old B ({int(old_maps["skB"].sum())} px)')
    ax[r, 3].set_title('old pointwise normal/depth skeleton (noisy)')
    ax[r, 3].legend(loc='upper right', fontsize=6); ax[r, 3].axis('off')
    ax[r, 0].text(-0.03, 0.5, f'{r+1}', transform=ax[r, 0].transAxes, fontsize=11, fontweight='bold', va='center')
plt.tight_layout()
plt.savefig(FIG, dpi=145, bbox_inches='tight'); plt.close(fig)
# also save individual sample PNGs
for k, (pid, D, vt, out, old_maps, old_info, edges) in enumerate(rows):
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    Dc = out['Dc']; lab = out['labels']; bt = edges['edge_type']; vc = out['vc']; H, W = Dc.shape
    nr = out['meta']['n_regions']; rng = np.random.RandomState(3 + k)
    max_lab = int(lab.max()) + 1 if (lab >= 0).any() else 1
    pal = rng.uniform(0.15, 0.95, size=(max(max_lab + 1, nr + 3, 3), 3))
    rgb = np.ones((H, W, 3), float)
    for j in out['info'].keys():
        m = lab == j
        if m.any(): rgb[m] = pal[int(j) % len(pal)]
    rgb[~vc] = 0
    ax[0].imshow(rgb); ax[0].set_title(f'{pid}: retained regions ({nr})'); ax[0].axis('off')
    ax[1].imshow(np.where(vc, Dc, np.nan), cmap='gray')
    for typ, c in (('B', '#1f77ff'), ('C', '#ff2222'), ('P', '#22aa22')):
        m = np.array([[bt[y, x] == typ for x in range(W)] for y in range(H)])
        yy, xx = np.nonzero(m); ax[1].scatter(xx, yy, s=0.7, c=c, label=typ)
    ax[1].set_title('new region boundary types'); ax[1].legend(loc='upper right', fontsize=7); ax[1].axis('off')
    ax[2].imshow(np.where(vt[::2, ::2], D[::2, ::2], np.nan), cmap='gray')
    yy, xx = np.nonzero(old_maps['skC']); ax[2].scatter(xx, yy, s=0.5, c='#ff2222')
    yy, xx = np.nonzero(old_maps['skB']); ax[2].scatter(xx, yy, s=0.5, c='#1f77ff')
    ax[2].set_title('old noisy skeleton'); ax[2].axis('off')
    plt.tight_layout(); plt.savefig(OUT / f'sample_{k+1}_{pid.replace(":", "_").replace("->", "_")}.png', dpi=135, bbox_inches='tight'); plt.close(fig)
json.dump(stats, open(OUT / 'sample_stats.json', 'w'), indent=1)
print(json.dumps(stats, indent=1))
print('saved', FIG)
