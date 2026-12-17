"""Prototype experiments for the 5 adaptive-threshold directions.

Outputs JSON summary + soft-edge figure; does not modify formal configs.
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_arch import data_io
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import (region_sample_probe as RP,
    cloud_region_edges as CE, adaptive_features as AF, image_struct as IS,
    cloud_struct_region as CSR, pair_match as PM, configs as CF)

PAIRS = [('scene0642_02:0->1','scene0642_02','1'),
         ('scene0661_00:18->19','scene0661_00','19'),
         ('scene0588_02:0->1','scene0588_02','1')]
MAN = json.load(open(ROOT / 'output/freereg_arch/manifests/scannet_dev24.json'))
OUTDIR = ROOT / 'output/freereg_coarsepose/adaptive_probe'; OUTDIR.mkdir(parents=True, exist_ok=True)

def auc_scores(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0: return None
    allv = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    order = np.argsort(allv); sv = allv[order]; sy = y[order]
    # average rank ties
    ranks = np.zeros(len(allv)); i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sv[j + 1] == sv[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0; i = j + 1
    rpos = ranks[y == 1].sum()
    return float((rpos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))

summary = {'D1': {}, 'D2': {}, 'D3': {}, 'D4': {}, 'D5': {}}
soft_rows_all = []

# load pair outputs once
pair_data = {}
for pid, sc, tgt in PAIRS:
    row = [r for r in MAN['pairs'] if r['pair_id'] == pid][0]
    assets = data_io.load_pair_assets(row, view_ns='coarse')
    D, vt = DP.load_dense_depth(ROOT / 'data/scannet' / sc / 'query' / f'{tgt}.dense.depth.png')
    K = assets['Kt']
    t0 = time.time()
    o = RP.extract_regions(D, K, min_px=180, max_rms=.10, local_ang=16, global_ang=32,
                           plane_tol=.12, merge_ang=20, merge_rms=.12, merge_dist=.12,
                           absorb_ang=32, absorb_tol=.12, contain_ratio=.80, contain_frac=.55,
                           crease_deg=22, min_boundary_comp=8)
    t_base = time.time() - t0
    edges = CE.extract_region_edges(o['labels'], o['info'], o['Dc'], o['vc'],
                                     occl_jump=0.085, crease_deg=22.0, min_comp=8)
    pair_data[pid] = dict(row=row, assets=assets, D=D, vt=vt, o=o, edges=edges, t_base=t_base)
    print('loaded', pid, 'base regions', o['meta']['n_regions'], 'time', round(t_base, 2))

# ---------- D1: local noise scale + fixed-threshold noise multiples ----------
BASE_THR = dict(jump_thr=0.08, plane_tol=0.12, max_rms=0.10, merge_rms=0.12,
                merge_dist=0.12, absorb_tol=0.12, occl_jump=0.085,
                plane_tol_attach=0.04)
for pid, sc, tgt in PAIRS:
    pd = pair_data[pid]; o = pd['o']; edges = pd['edges']
    sig = AF.local_depth_noise_scale(o['X'], o['Nc'], o['vc'])
    vc = o['vc']
    med = float(np.median(sig[vc]))
    p90 = float(np.percentile(sig[vc], 90))
    summary['D1'][pid] = dict(
        sigma_med=med, sigma_p90=p90,
        fixed_threshold_in_sigma={k: round(float(v) / max(med, 1e-9), 2) for k, v in BASE_THR.items()})
# cross-pair stability of fixed thresholds-in-sigma
for k in BASE_THR:
    vals = [summary['D1'][pid]['fixed_threshold_in_sigma'][k] for pid, _, _ in PAIRS]
    summary['D1'].setdefault('_multiples_summary', {})[k] = dict(
        vals=vals, min=float(min(vals)), max=float(max(vals)),
        ratio=float(max(vals) / max(min(vals), 1e-9)))

# ---------- D2: noise-scaled region thresholds ----------
sig_meds = {pid: summary['D1'][pid]['sigma_med'] for pid, _, _ in PAIRS}
sig_ref = float(np.median(list(sig_meds.values())))
for pid, sc, tgt in PAIRS:
    pd = pair_data[pid]; o = pd['o']; assets = pd['assets']; D = pd['D']; K = assets['Kt']
    scale = max(0.25, min(4.0, sig_meds[pid] / sig_ref))
    o2 = RP.extract_regions(D, K, min_px=180, max_rms=.10 * scale,
                            local_ang=16, global_ang=32, plane_tol=.12 * scale,
                            merge_ang=20, merge_rms=.12 * scale, merge_dist=.12 * scale,
                            absorb_ang=32, absorb_tol=.12 * scale,
                            contain_ratio=.80, contain_frac=.55,
                            crease_deg=22, min_boundary_comp=8)
    e2 = CE.extract_region_edges(o2['labels'], o2['info'], o2['Dc'], o2['vc'],
                                 occl_jump=0.085 * scale, crease_deg=22.0, min_comp=8)
    summary['D2'][pid] = dict(sigma_med=sig_meds[pid], scale=float(scale),
        base_regions=o['meta']['n_regions'], adaptive_regions=o2['meta']['n_regions'],
        base_edge_px=pd['edges']['info']['n_edge_px'], adaptive_edge_px=e2['info']['n_edge_px'],
        base_B=pd['edges']['info']['n_B'], adaptive_B=e2['info']['n_B'],
        base_C=pd['edges']['info']['n_C'], adaptive_C=e2['info']['n_C'])

# ---------- D3: soft B/C/P edge scores ----------
fig, ax = plt.subplots(len(PAIRS), 3, figsize=(18, 5.2 * len(PAIRS)))
for ri, (pid, sc, tgt) in enumerate(PAIRS):
    pd = pair_data[pid]; o = pd['o']; assets = pd['assets']; D = pd['D']
    sig = AF.local_depth_noise_scale(o['X'], o['Nc'], o['vc'])
    Kc = np.asarray(assets['Kt'], float).copy(); Kc[:2, :] /= 2.0
    rows = AF.boundary_soft_scores(o['labels'], o['info'], o['Dc'], o['X'],
                                   Kc, sig, o['Nc'], o['vc'])
    occ = np.array([r['occ_z'] for r in rows]); crease = np.array([r['crease_z'] for r in rows])
    pB = np.array([r['p_B'] for r in rows]); pC = np.array([r['p_C'] for r in rows])
    Bmask = np.zeros_like(o['Dc'], bool); Cmask = np.zeros_like(o['Dc'], bool)
    for r in rows:
        if (not np.isfinite(r['occ_z'])) or (not np.isfinite(r['crease_z'])): continue
        if r['occ_z'] > r['crease_z'] and r['p_B'] >= .5: Bmask[r['y'], r['x']] = True
        elif r['p_C'] >= .5: Cmask[r['y'], r['x']] = True
    # soft map image: max of B/C probabilities at coarse resolution
    occ_map = np.zeros_like(o['Dc']); cre_map = np.zeros_like(o['Dc'])
    for r in rows:
        occ_map[r['y'], r['x']] = max(occ_map[r['y'], r['x']], r['p_B'])
        cre_map[r['y'], r['x']] = max(cre_map[r['y'], r['x']], r['p_C'])
    summary['D3'][pid] = dict(n_boundary_pairs=len(rows),
        occ_z_med=float(np.median(occ)) if len(occ) else None,
        occ_z_p90=float(np.percentile(occ, 90)) if len(occ) else None,
        crease_z_med=float(np.median(crease)) if len(crease) else None,
        crease_z_p90=float(np.percentile(crease, 90)) if len(crease) else None,
        soft_B=int((Bmask).sum()), soft_C=int((Cmask).sum()),
        hard_edge_B=pd['edges']['info']['n_B'], hard_edge_C=pd['edges']['info']['n_C'])
    ax[ri, 0].imshow(D, cmap='gray'); ys, xs = np.nonzero(pd['edges']['edge_mask'])
    ax[ri, 0].scatter(xs, ys, s=.5, c='w'); ax[ri, 0].set_title(f'{pid}: hard key edges')
    ax[ri, 1].imshow(occ_map, cmap='magma', vmin=0, vmax=1); ax[ri, 1].set_title('soft B probability p_B')
    ax[ri, 2].imshow(cre_map, cmap='magma', vmin=0, vmax=1); ax[ri, 2].set_title('soft C probability p_C')
    for j in range(3): ax[ri, j].axis('off')
plt.tight_layout(); plt.savefig(OUTDIR / 'soft_edges_3pairs.png', dpi=130); plt.close(fig)

# ---------- D4: descriptor self-normalization diagnostic ----------
for pid, sc, tgt in PAIRS:
    pd = pair_data[pid]; assets = pd['assets']; row = pd['row']
    scene = row['scene']; src_id = row['src']; tgt_id = row['tgt']
    cfg = CF.CONFIGS['CP_REGION']
    src, _, _ = IS.build_image_cloud(assets, scene, src_id, cfg['image_cfg'])
    Dt_inf, vt = DP.load_dense_depth(ROOT / 'data/scannet' / scene / 'query' / f'{tgt_id}.dense.depth.png')
    tgtc, _, _ = CSR.build_target_cloud_region(assets, Dt_inf, cfg['target_cfg'])
    rng = np.random.RandomState(0)
    sel_s = PM._select_subset(len(src['P']), min(260, len(src['P'])), rng)
    sel_t = PM._select_subset(len(tgtc['P']), min(220, len(tgtc['P'])), rng)
    S = PM._subset_cloud(src, sel_s); T = PM._subset_cloud(tgtc, sel_t)
    Bb, Pb, Bf, Pf = PM._build_target_banks(T['P'], T['U'], T['NS'], T['KIND'],
        np.sort(rng.choice(len(T['P']), min(180, len(T['P'])), replace=False)),
        use_normals=True, use_context=True)
    psel_s = np.sort(rng.choice(len(S['P']), min(220, len(S['P'])), replace=False))
    qb, qm, qf, qfm = PM._source_queries(S['P'], S['U'], S['NS'], S['KIND'], psel_s,
        rng, 800, max_sides=2, use_normals=True, use_context=True)
    Wf = np.asarray([2.25, 1.0, 1.0, 1.0, 0.5, 0.5, 1.5, 1.5, 1.5, 1.0, 1.0], float)
    if len(Bf) and len(qf):
        tree = cKDTree(Bf * Wf)
        d, idx = tree.query(qf * Wf, k=min(6, len(Bf)))
        d0 = d[:, 0]; d1 = d[:, 1] if d.shape[1] > 1 else d[:, 0]
        ratio = d0 / np.maximum(d1, 1e-9)
        pt_thr = 0.85
        fixed_keep = d0 <= pt_thr
        # per-frame adaptive: ratio test + z-score of nearest-distance distribution
        z0 = (d0 - np.median(d0)) / max(np.median(np.abs(d0 - np.median(d0))) * 1.4826, 1e-9)
        adapt_keep = (ratio <= 0.85) | (z0 <= -1.0)
        summary['D4'][pid] = dict(n_queries=int(len(d0)), n_bank=int(len(Bf)),
            d0_med=float(np.median(d0)), d0_p90=float(np.percentile(d0, 90)),
            ratio_med=float(np.median(ratio)), ratio_p90=float(np.percentile(ratio, 90)),
            fixed_keep=int(fixed_keep.sum()), ratio_keep=int((ratio <= .85).sum()),
            adaptive_keep=int(adapt_keep.sum()), fixed_pct=round(100*fixed_keep.mean(), 1))
        if pid == PAIRS[0][0]:
            # save histograms for one pair
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].hist(d0, bins=40); ax[0].axvline(pt_thr, color='r', label='fixed 0.85'); ax[0].legend(); ax[0].set_title('nearest descriptor distance')
            ax[1].hist(ratio, bins=40); ax[1].axvline(.85, color='r', label='ratio 0.85'); ax[1].legend(); ax[1].set_title('first/second ratio')
            plt.tight_layout(); plt.savefig(OUTDIR / 'D4_descriptor_dist.png', dpi=130); plt.close(fig)

# ---------- D5: gate score self-normalization on sealed CP_REGION hypotheses ----------
sealed = json.load(open(ROOT / 'output/freereg_coarsepose/formal/dev24_CP_REGION.json'))
by_pair = {r['pair_id']: r for r in sealed['records']}
raw_pos, raw_neg, z_pos, z_neg, rank_pos, rank_neg = [], [], [], [], [], []
for row in MAN['pairs']:
    pid = row['pair_id']; rec = by_pair.get(pid)
    if not rec or not rec.get('hypotheses'): continue
    T_gt = np.linalg.inv(np.loadtxt(row['target_pose'])) @ np.loadtxt(row['source_pose'])
    hyps = rec['hypotheses']
    scores = np.array([float(h.get('gate_score', 0.0)) for h in hyps])
    med = float(np.median(scores)); mad = 1.4826 * float(np.median(np.abs(scores - med))) + 1e-9
    ranks = np.argsort(np.argsort(-scores)) + 1  # 1 = best
    for i, h in enumerate(hyps):
        T = np.asarray(h['T'], float)
        E = np.linalg.inv(T_gt) @ T
        rre = float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
        rte = float(np.linalg.norm(E[:3, 3]))
        ok = (rre < 20.0 and rte < 0.5)
        z = (float(scores[i]) - med) / mad
        rk = -float(ranks[i])
        (raw_pos if ok else raw_neg).append(float(scores[i]))
        (z_pos if ok else z_neg).append(z)
        (rank_pos if ok else rank_neg).append(rk)
summary['D5'] = dict(n_pos=len(raw_pos), n_neg=len(raw_neg),
    auc_raw_gate_score=auc_scores(raw_pos, raw_neg),
    auc_robust_z=auc_scores(z_pos, z_neg),
    auc_rank=auc_scores(rank_pos, rank_neg))

with open(OUTDIR / 'summary.json', 'w') as f: json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
