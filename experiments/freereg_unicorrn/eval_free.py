"""Evaluate A / B / C / A+whitening on the frozen 48-pair set (Py3.8 FreeReg env).

A  : FreeReg variant single run (DA3 + strict + tau=0.3 + uniform weighted RANSAC
     20px/2000/seed0 + refine_stages(10,5) + pose_fix), the 3946/4660 ScanNet
     combination requested by the user.
B  : frozen UniCorrn 256-d descriptors, same backend.
C  : B + fixed equal-weight shared whitening.
Aw : A + the same whitening (control).

Scoring uses GT depth / intrinsics in a separate evaluation path; predicted
source xyz is never used for IR/IN/FMR. Empty matches score 0. Three solver
repeats are reported separately, not averaged into a fractional success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
import importlib.machinery
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_scale_prune.scale_prune import prune_edges  # noqa: E402
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose  # noqa: E402
from experiments.freereg_fuse2match.fuse import pose_matrix, weighted_ransac  # noqa: E402
from experiments.freereg_pnp_hier.solve import refine_stages  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402
from pipeline.gen_eval import pipeline_eval  # noqa: E402

if 'wandb' not in sys.modules:
    _w = types.ModuleType('wandb')
    for _n in ('init', 'log', 'finish', 'watch', 'config'):
        setattr(_w, _n, lambda *a, **k: None)
    _w.__spec__ = importlib.machinery.ModuleSpec('wandb', None)
    sys.modules['wandb'] = _w

from experiments.freereg_unicorrn.pipeline.gen_match import pipeline_match  # noqa: E402

RGB = ['rgb_df', 'rgb_gf']
DEPTH = ['dpt_df', 'dpt_gf']
STAGE = {
    '3dmatch': ROOT / 'output/freereg_da3/strict-full-3dmatch',
    'scannet': ROOT / 'output/freereg_da3/strict-full-scannet',
    'kitti': ROOT / 'output/freereg_da3/strict-full-kitti',
}


def l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def whiten_shared(s, t, eps=0.1):
    """Equal 50/50 mean and covariance; same transform for both sides."""
    if not np.isfinite(s).all() or not np.isfinite(t).all():
        raise ValueError('non-finite descriptor')
    if len(s) == 0 or len(t) == 0:
        raise ValueError('empty descriptor set')
    s, t = l2(s), l2(t)
    mu = 0.5 * s.mean(0, keepdims=True) + 0.5 * t.mean(0, keepdims=True)
    cs, ct = s - mu, t - mu
    cov = 0.5 * (cs.T @ cs) / max(len(cs), 1) + 0.5 * (ct.T @ ct) / max(len(ct), 1)
    d = cov.shape[0]
    cov = (1 - eps) * cov + eps * np.eye(d, dtype=cov.dtype) * np.trace(cov) / d
    vals, vecs = np.linalg.eigh(cov)
    if not np.isfinite(vals).all() or float(np.trace(cov)) <= 1e-12:
        raise ValueError('degenerate covariance')
    vals = np.clip(vals, 1e-6, None)
    w = (vecs / np.sqrt(vals)) @ vecs.T
    if not np.isfinite(w).all():
        raise ValueError('non-finite whitening transform')
    out_s, out_t = l2((s - mu) @ w), l2((t - mu) @ w)
    if not np.isfinite(out_s).all() or not np.isfinite(out_t).all():
        raise ValueError('non-finite whitened descriptors')
    return out_s, out_t


def mutual(cost):
    if cost.size == 0 or cost.shape[0] == 0 or cost.shape[1] == 0:
        return np.zeros((0, 2), np.int64)
    nn1 = cost.argmin(1)
    nn0 = cost.argmin(0)
    idx = np.arange(len(nn1))
    keep = nn0[nn1] == idx
    return np.stack([idx[keep], nn1[keep]], 1)


def solve(cfg, s_uv, s_xyz, t_xyz, edges, seed=0):
    """Return (T, kept_edges). Prune with metric xyz; PnP with pixels."""
    edges = np.asarray(edges, np.int64)
    if len(edges) < 6:
        return None, edges
    kept, _, _ = prune_edges(edges, s_xyz, t_xyz, tau=0.3, seed=2929)
    if len(kept) < 6:
        return None, kept
    uv = np.asarray(s_uv, np.float64)[kept[:, 0]]
    X = np.asarray(t_xyz, np.float64)[kept[:, 1]]
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    w = np.ones(len(uv), np.float64)
    raw, _ = weighted_ransac(uv, X, K, w, thresh=20.0, iters=2000, seed=seed)
    if raw is None:
        return None, kept
    rv, tv, _ = refine_stages(uv, X, K, raw[0], raw[1], stages=(10.0, 5.0))
    T = pose_matrix(rv, tv)
    if not valid_pose(T):
        return None, kept
    return T, kept


def gt_ir(cfg, scene, q, t, s, tt, smask, tmask, kept):
    """IR/IN on the final kept edges using GT depth files and intrinsics."""
    if len(kept) == 0:
        return 0.0, 0.0, 0
    uv = np.asarray(s['rgb_kpts_uv'])[smask][kept[:, 0]]
    tuv = np.asarray(tt['dpt_kpts_uv'])[tmask][kept[:, 1]]
    pair = benchmark.Pair(ROOT / cfg.meta.base / scene, q, t)
    gts, gtt = benchmark._metric_matches(pair, cfg, uv, tuv)
    if len(gts) == 0:
        return 0.0, 0.0, 0
    gt = benchmark.ground_truth(pair, cfg)
    thres = cfg.eval.ir.thres
    src = gts @ gt[:3, :3].T + gt[:3, 3]
    ird = np.linalg.norm(src - gtt, axis=1)
    return float(np.mean(ird < thres)), float(np.sum(ird < thres)), len(ird)


def load_cached(stage, scene, frame):
    p = stage / scene / 'feat' / f'{frame}.feat.pth'
    try:
        return torch.load(p, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(p, map_location='cpu')


def a_descriptors(cfg, s, t, smask, tmask):
    pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    sf, tf = pm.feature_pca_and_aggregate(s, t, s['q_id'], t['q_id'])
    sf = pm.feature_merge_on_kpts(sf, s, 'rgb')
    tf = pm.feature_merge_on_kpts(tf, t, 'dpt')
    return sf[smask].numpy(), tf[tmask].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=str(ROOT / 'experiments' / 'freereg_unicorrn/pairs_48_screened.json'))
    ap.add_argument('--desc', default=str(ROOT / 'output/freereg_unicorrn/desc'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_unicorrn/eval_48.json'))
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--limit', type=int, default=-1)
    args = ap.parse_args()

    enable_pose_fix()
    meta_path = Path(args.desc) / 'run_meta.json'
    if not meta_path.is_file():
        raise SystemExit('missing descriptor run_meta.json; re-run run_48.py')
    meta = json.loads(meta_path.read_text())
    h = hashlib.sha256()
    with open(args.pairs, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    if meta.get('pairs_sha256') != h.hexdigest():
        raise SystemExit('descriptor cache is not bound to the current pair list')
    pairs = json.loads(Path(args.pairs).read_text())
    if args.limit > 0:
        pairs = pairs[:args.limit]
    out = []
    for rec in pairs:
        ds, scene, q, t = rec['key'].split('|')
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = STAGE[ds]
        s = load_cached(stage, scene, q)
        tt = load_cached(stage, scene, t)
        gt = benchmark.ground_truth(benchmark.Pair(ROOT / cfg.meta.base / scene, q, t), cfg)
        s_xyz = np.asarray(s['rgb_kpts_xyz'], float)
        s_uv = np.asarray(s['rgb_kpts_uv'], float)
        t_xyz = np.asarray(tt['dpt_kpts_xyz'], float)
        pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
        smask = np.asarray(pm.match_mask('rgb', s))
        tmask = np.asarray(pm.match_mask('dpt', tt))

        npz = np.load(Path(args.desc) / ds / f'{scene}__{q}__{t}.npz', allow_pickle=True)
        b_s = np.asarray(npz['desc_s'], np.float32)[smask]
        b_t = np.asarray(npz['desc_t'], np.float32)[tmask]
        a_s, a_t = a_descriptors(cfg, s, tt, smask, tmask)
        arms = {
            'A': (l2(a_s), l2(a_t)),
            'B': (l2(b_s), l2(b_t)),
            'C': whiten_shared(b_s, b_t),
            'Aw': whiten_shared(a_s, a_t),
        }
        rec_out = dict(key=rec['key'], ds=ds, label=rec['label'], arms={})
        for name, (x, y) in arms.items():
            tx = torch.from_numpy(np.ascontiguousarray(x, np.float32)).cuda()
            ty = torch.from_numpy(np.ascontiguousarray(y, np.float32)).cuda()
            cost = torch.cdist(tx, ty).cpu().numpy()
            edges = mutual(cost)
            reps = []
            for rep in range(args.reps):
                T, kept = solve(cfg, s_uv[smask], s_xyz[smask], t_xyz[tmask], edges, seed=rep)
                ir, inn, nvalid = gt_ir(cfg, scene, q, t, s, tt, smask, tmask, kept)
                if T is None:
                    reps.append(dict(ok=0, solved=0, ir=ir, inl=inn, nvalid=nvalid,
                                     n_kept=int(len(kept)), rre=None, rte=None))
                    continue
                rre, rte = compute_T_err(gt, T)
                reps.append(dict(ok=int(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres),
                                 solved=1, ir=ir, inl=inn, nvalid=nvalid,
                                 n_kept=int(len(kept)), rre=float(rre), rte=float(rte)))
            rec_out['arms'][name] = dict(
                edges=int(len(edges)), reps=reps,
                fmr=float(np.mean([r['ir'] > 0.05 for r in reps])))
        out.append(rec_out)
        print(rec['key'], {k: [r['ok'] for r in v['reps']] for k, v in rec_out['arms'].items()},
              flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    # aggregate: per-repeat success, no fractional averaging
    summary = {}
    for ds in ['3dmatch', 'scannet', 'kitti']:
        rows = [r for r in out if r['ds'] == ds]
        summary[ds] = {}
        print('==', ds, len(rows))
        for arm in ['A', 'B', 'C', 'Aw']:
            per_rep = [sum(r['arms'][arm]['reps'][k]['ok'] for r in rows) for k in range(args.reps)]
            ir = float(np.mean([np.mean([x['ir'] for x in r['arms'][arm]['reps']]) for r in rows]))
            inn = float(np.mean([np.mean([x['inl'] for x in r['arms'][arm]['reps']]) for r in rows]))
            fmr = float(np.mean([r['arms'][arm]['fmr'] for r in rows]))
            solved = [sum(r['arms'][arm]['reps'][k]['solved'] for r in rows) for k in range(args.reps)]
            summary[ds][arm] = dict(per_rep_ok=per_rep, per_rep_solved=solved,
                                    n=len(rows), ir=ir, inl=inn, fmr=fmr)
            print(f'  {arm}: RR/rep {per_rep} solved/rep {solved} '
                  f'IR {ir:.3f} IN {inn:.1f} FMR {fmr:.3f}')
    Path(args.out).with_suffix('.summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
