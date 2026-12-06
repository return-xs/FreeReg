"""Three-arm ranking ablation: plain trimming vs directed three-state cost.

Question: on a fixed pool of the ground-truth pose plus hard wrong poses with
similar render coverage, does treating the two residual tails differently
(occlusion weak, free-space violation strong) improve top-1 ranking over
ignoring both tails -- and does swapping the two directions remove the gain?

The pool is built without looking at any of the three scores. The scale is
fitted once per candidate and shared by all arms. Ground truth is used only to
build/evaluate the pool, never inside a scorer.

Outputs: output/occl_ablate/results.json, pairs.json, summary.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_geometry_fusion.pilot import select_pairs  # noqa: E402
from experiments.freereg_renderverify.render_score import load_cloud, project_render, zbuffer  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402

STAGE = 'output/freereg_da3/strict-full-3dmatch'
CANDS = 'output/matchanything/full_cand_3dmatch.json'
TAU = 0.15          # log-depth band for "surface support"
LAM_O = 0.10        # weak slope for the occlusion side
LAM_V = 1.00        # strong slope for the free-space side
LAM_S = 0.55        # symmetric slope (exploratory fourth arm)
GRID = 2
TILES = 4
MIN_PTS = 8
MIN_TILES = 4
RR = (20.0, 0.5)


def render(T, cloud, K, zs):
    z = zs[::GRID, ::GRID]
    Ks = np.array([[K[0, 0] / GRID, 0, K[0, 2] / GRID],
                   [0, K[1, 1] / GRID, K[1, 2] / GRID], [0, 0, 1.0]])
    u, zz = project_render(T, cloud, Ks)
    rend, _ = zbuffer(u, zz, Ks, z.shape)
    both = np.isfinite(rend) & (z > 0) & (rend > 0)
    return z, rend, both


def coverage(T, cloud, K, zs):
    _, _, both = render(T, cloud, K, zs)
    return float(both.mean())


def fitted_scale(z, rend, both, tau=TAU):
    if both.sum() < 50:
        return 1.0, both
    s = float(np.median(z[both] / rend[both]))
    mask = both
    for _ in range(5):
        e = np.abs(np.log(np.maximum(rend * s, 1e-9) / np.maximum(z, 1e-9)))
        mask = both & (e < tau)
        if mask.sum() < 50:
            break
        s = float(np.median(z[mask] / rend[mask]))
    return s, mask


def phi(e, arm):
    ae = np.abs(e)
    inside = ae <= TAU
    occ = e > TAU
    vio = e < -TAU
    out = ae.copy()
    if arm == 'plain':
        out[~inside] = TAU
    elif arm == 'forward':
        out[occ] = TAU + LAM_O * (e[occ] - TAU)
        out[vio] = TAU + LAM_V * (ae[vio] - TAU)
    elif arm == 'reverse':
        out[occ] = TAU + LAM_V * (e[occ] - TAU)
        out[vio] = TAU + LAM_O * (ae[vio] - TAU)
    elif arm == 'symmetric':
        out[occ] = TAU + LAM_S * (e[occ] - TAU)
        out[vio] = TAU + LAM_S * (ae[vio] - TAU)
    else:
        raise ValueError(arm)
    return out


def arm_score(T, cloud, K, zs, arm, scale=None):
    z, rend, both = render(T, cloud, K, zs)
    if both.sum() < 50:
        return 10.0, None
    s = fitted_scale(z, rend, both)[0] if scale is None else scale
    e = np.log(np.maximum(rend * s, 1e-9) / np.maximum(z, 1e-9))
    cost = phi(e, arm)
    H, W = z.shape
    th, tw = max(1, H // TILES), max(1, W // TILES)
    vals = []
    for iy in range(TILES):
        for ix in range(TILES):
            sl = both[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < MIN_PTS:
                continue
            c = cost[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw][sl]
            vals.append(float(np.median(c)))
    if len(vals) < MIN_TILES:
        return 10.0, s
    return float(np.mean(vals)), s


def scored_stats(T, cloud, K, zs):
    z, rend, both = render(T, cloud, K, zs)
    if both.sum() < 50:
        return dict(pixels=0, tiles=0)
    H, W = z.shape
    th, tw = max(1, H // TILES), max(1, W // TILES)
    pix = 0
    tiles = 0
    for iy in range(TILES):
        for ix in range(TILES):
            sl = both[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            if sl.sum() < MIN_PTS:
                continue
            tiles += 1
            pix += int(sl.sum())
    return dict(pixels=pix, tiles=tiles)


def measured_stats(T, cloud, K, zs_meas, tau=0.10):
    """Independent measured-depth evidence for one pose."""
    z, rend, both = render(T, cloud, K, zs_meas)
    if both.sum() < 50:
        return dict(valid=0, occ=0.0, viol=0.0, cov=float(both.mean()))
    zr, zd = rend[both], z[both]
    return dict(valid=int(both.sum()),
                occ=float(np.mean(zr > zd * (1 + tau))),
                viol=float(np.mean(zr < zd * (1 - tau))),
                cov=float(both.mean()))


def success(gt, T):
    rre, rte = compute_T_err(gt, T)
    return bool(rre < RR[0] and rte < RR[1]), float(rre), float(rte)


def perturb(gt, rng):
    axis = rng.normal(size=3)
    axis /= max(np.linalg.norm(axis), 1e-9)
    ang = np.deg2rad(rng.uniform(25, 60))
    R = Rot.from_rotvec(axis * ang).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R @ gt[:3, :3]
    v = rng.normal(size=3)
    T[:3, 3] = gt[:3, 3] + v / max(np.linalg.norm(v), 1e-9) * rng.uniform(0.4, 1.2)
    return T


def dedup_add(pool, T, rng_check, cov_gt, cov_fn, gt, cov_tol=0.2):
    ok, rre, rte = success(gt, T)
    if ok:
        return False
    c = cov_fn(T)
    if abs(c - cov_gt) > cov_tol * max(cov_gt, 1e-6):
        return False
    for X in pool[1:]:
        r0, t0 = compute_T_err(X, T)
        if r0 < 2.0 and t0 < 0.05:
            return False
    pool.append(T)
    return True


def build_pool(gt, cloud, K, zs, existing, cov_gt, rng):
    pool = [gt]
    for T in existing:
        if len(pool) >= 9:
            break
        dedup_add(pool, T, rng, cov_gt, lambda X: coverage(X, cloud, K, zs), gt)
    tries = 0
    while len(pool) < 9 and tries < 500:
        tries += 1
        T = perturb(gt, rng)
        dedup_add(pool, T, rng, cov_gt, lambda X: coverage(X, cloud, K, zs), gt)
    return pool, tries


def choose_pairs(occ_rows, pairs, n=50):
    high_by = {}
    low_by = {}
    for (scene, occ, cov), p in zip(occ_rows, pairs):
        assert scene == p.scene.name
        if occ > 0.30:
            high_by.setdefault(scene, []).append((occ, p))
        elif occ < 0.10:
            low_by.setdefault(scene, []).append((occ, p))
    caps = {'7-scenes-redkitchen': 25,
            'sun3d-home_md-home_md_scan9_2012_sep_30': 15,
            'sun3d-hotel_uc-scan3': 5,
            'sun3d-home_at-home_at_scan1_2013_jan_1': 3,
            'sun3d-hotel_umd-maryland_hotel1': 2}
    rng = np.random.default_rng(2026)
    high, low = [], []
    for scene, cap in caps.items():
        hs = sorted(high_by.get(scene, []), key=lambda x: -x[0])[:cap]
        for occ, p in hs:
            high.append((scene, occ, p))
        ls = low_by.get(scene, [])
        if len(ls) >= len(hs):
            idx = rng.choice(len(ls), len(hs), replace=False)
            for i in idx:
                low.append((scene, ls[i][0], ls[i][1]))
    return high, low


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='output/occl_ablate')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = gen_config(str(ROOT / 'config' / '3dmatch.yaml'))
    pairs = list(select_pairs(cfg, 'full'))
    occ_raw = np.load(ROOT / 'output/matchanything/3d_gt_occ_measured.npy', allow_pickle=True)
    occ_rows = [(str(r[0]), float(r[1]), float(r[2])) for r in occ_raw]
    assert len(occ_rows) == len(pairs)
    high, low = choose_pairs(occ_rows, pairs)
    selected = [('high', s, o, p) for s, o, p in high] + [('low', s, o, p) for s, o, p in low]
    if args.limit:
        selected = selected[:args.limit]
    print('selected', len(high), 'high +', len(low), 'low', flush=True)

    cand = json.loads((ROOT / CANDS).read_text())
    rows = []
    pool_skips = []
    rng = np.random.default_rng(7)
    for n, (group, scene, occ, p) in enumerate(selected):
        key = f'3dmatch|{p.scene.name}|{p.query}|{p.target}'
        q = torch.load(ROOT / STAGE / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                       map_location='cpu')
        t = torch.load(ROOT / STAGE / p.scene.name / 'feat' / (p.target + '.feat.pth'),
                       map_location='cpu')
        zs = np.load(q['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                           np.asarray(cfg.meta.dpt_intrinsic, np.float64), cfg.meta.dpt_scale)
        zs_meas = np.array(Image.open(p.path(p.query, '.depth.png'))).astype(np.float64) / cfg.meta.dpt_scale
        gt = benchmark.ground_truth(p, cfg)
        cov_gt = coverage(gt, cloud, K, zs)
        existing = []
        for c in cand.get(key, {}).get('candidates', []):
            T = np.asarray(c['T'], float)
            ok, _, _ = success(gt, T)
            if not ok:
                existing.append(T)
        pool, tries = build_pool(gt, cloud, K, zs, existing, cov_gt, rng)
        if len(pool) != 9:
            print('SKIP incomplete pool', key, len(pool), flush=True)
            pool_skips.append(dict(key=key, size=len(pool)))
            continue
        perm = rng.permutation(9)
        pool = [pool[i] for i in perm]
        gt_idx = int(np.where(perm == 0)[0][0])
        scores = {a: [] for a in ('plain', 'forward', 'reverse', 'symmetric')}
        scales = []
        for T in pool:
            z_, r_, b_ = render(T, cloud, K, zs)
            shared_s = fitted_scale(z_, r_, b_)[0] if b_.sum() >= 50 else 1.0
            for a in scores:
                sc, _ = arm_score(T, cloud, K, zs, a, scale=shared_s)
                scores[a].append(sc)
            scales.append(shared_s)
        picks = {}
        for a in scores:
            arr = np.asarray(scores[a])
            order = np.lexsort((np.arange(len(arr)), arr))
            picks[a] = int(order[0])
        rec = dict(key=key, scene=scene, group=group, occ_meas=occ, cov_gt=cov_gt,
                   pool_size=len(pool), perturb_tries=tries,
                   top1={a: int(picks[a] == gt_idx) for a in picks},
                   picks=picks, scores={a: [float(x) for x in scores[a]] for a in scores},
                   gt_index=gt_idx,
                   success_gt={a: int(picks[a] == gt_idx) for a in picks})
        # independent measured-depth check for rescued cases
        if picks['plain'] != gt_idx and picks['forward'] == gt_idx:
            rec['measured_gt'] = measured_stats(gt, cloud, K, zs_meas)
            rec['measured_wrong'] = measured_stats(pool[picks['plain']], cloud, K, zs_meas)
            rec['cov_wrong'] = coverage(pool[picks['plain']], cloud, K, zs)
            rec['scored_gt'] = scored_stats(gt, cloud, K, zs)
            rec['scored_wrong'] = scored_stats(pool[picks['plain']], cloud, K, zs)
        rows.append(rec)
        if (n + 1) % 10 == 0:
            print(n + 1, 'done', flush=True)

    def rate(rs, a):
        return float(np.mean([r['top1'][a] for r in rs])) if rs else float('nan')

    def boot(rs, a, b, reps=2000):
        by = {}
        for r in rs:
            by.setdefault(r['scene'], []).append(r)
        scenes = list(by)
        rng2 = np.random.default_rng(11)
        diffs = []
        for _ in range(reps):
            pick = rng2.choice(len(scenes), len(scenes), replace=True)
            rr = [x for i in pick for x in by[scenes[i]]]
            diffs.append(rate(rr, a) - rate(rr, b))
        d = np.asarray(diffs)
        return dict(point=float(rate(rs, a) - rate(rs, b)),
                    ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    boot_mean=float(d.mean()))

    summary = dict(n=len(rows), params=dict(tau=TAU, lam_o=LAM_O, lam_v=LAM_V, lam_s=LAM_S,
                                           rr=list(RR), grid=GRID, tiles=TILES),
                   overall={a: rate(rows, a) for a in ('plain', 'forward', 'reverse', 'symmetric')})
    for g in ('high', 'low'):
        grp = [r for r in rows if r['group'] == g]
        summary[g] = {a: rate(grp, a) for a in ('plain', 'forward', 'reverse', 'symmetric')}
        summary[g]['n'] = len(grp)
    summary['forward_minus_plain'] = boot(rows, 'forward', 'plain')
    summary['forward_minus_reverse'] = boot(rows, 'forward', 'reverse')
    summary['forward_minus_symmetric'] = boot(rows, 'forward', 'symmetric')
    summary['symmetric_minus_plain'] = boot(rows, 'symmetric', 'plain')
    summary['reverse_minus_plain'] = boot(rows, 'reverse', 'plain')
    # recover/lose on the pooled sample
    for a in ('forward', 'reverse', 'symmetric'):
        summary[f'{a}_vs_plain'] = dict(
            recover=int(sum(1 for r in rows if r['top1'][a] and not r['top1']['plain'])),
            lose=int(sum(1 for r in rows if r['top1']['plain'] and not r['top1'][a])))
    summary['pool'] = dict(median_size=float(np.median([r['pool_size'] for r in rows])),
                           min_size=int(min(r['pool_size'] for r in rows)),
                           median_tries=float(np.median([r['perturb_tries'] for r in rows])),
                           skips=pool_skips)
    summary['selection'] = dict(requested_per_group=50, high=len(high), low=len(low),
                                gap_high=50 - len(high), gap_low=50 - len(low))
    rescued = [r for r in rows if 'measured_wrong' in r]
    if rescued:
        summary['rescue_diag'] = dict(
            n=len(rescued),
            wrong_viol_gt=float(np.median([r['measured_wrong']['viol'] - r['measured_gt']['viol'] for r in rescued])),
            gt_scored_less=int(sum(1 for r in rescued
                                   if r['scored_gt']['pixels'] < 0.8 * r['scored_wrong']['pixels'])),
            pixel_ratio=[float(r['scored_gt']['pixels'] / max(r['scored_wrong']['pixels'], 1)) for r in rescued],
            wrong_viol_higher=int(sum(1 for r in rescued if r['measured_wrong']['viol'] > r['measured_gt']['viol'])))

    (outdir / 'results.json').write_text(json.dumps(summary, indent=1) + '\n')
    (outdir / 'pairs.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(json.dumps(summary, indent=1))
    print('wrote', outdir)


if __name__ == '__main__':
    main()
