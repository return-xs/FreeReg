"""Decisive diagnostic: are the true correspondences lost by mutual NN usable?

For each pool-missing pair, on the same masked keypoint set and the same
descriptors as the pipeline, track every true edge through:
  source-NN -> mutual NN -> tau=0.3 prune -> solver input.
Then re-insert lost true edges (ideally) and run the SAME solver with the SAME
budget, to see whether the candidate pool can recover a correct pose.

Edge sets:
  A  kept MNN edges (baseline)
  B  all mutual true edges (kept + pruned-back)
  C  kept + true source-NN edges (including non-mutual)
  D  all true edges (one nearest true target per source; oracle)
  E  all MNN edges before prune

Ground truth is used for diagnosis only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from freereg_anchor import benchmark  # noqa: E402
from freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs  # noqa: E402
from freereg_scale_prune.scale_prune import prune_edges  # noqa: E402
from tools.pose import ransacor  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402

import types  # noqa: E402
import importlib.machinery  # noqa: E402
if 'wandb' not in sys.modules:
    _w = types.ModuleType('wandb')
    for _n in ('init', 'log', 'finish', 'watch', 'config'):
        setattr(_w, _n, lambda *a, **k: None)
    _w.__spec__ = importlib.machinery.ModuleSpec('wandb', None)
    sys.modules['wandb'] = _w

from pipeline.gen_match import pipeline_match  # noqa: E402

STAGE = {'3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'scannet': 'output/freereg_da3/strict-full-scannet'}
ROWS = ['output/matchanything/three_expert_rows_disp.json',
        'output/matchanything/three_expert_rows_3d_disp.json']
THRES = {'3dmatch': 0.3, 'scannet': 0.3}


def backproject(uv, z, K):
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                     (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def cdist_topk(sf, tf, k):
    out_d, out_i = [], []
    for i in range(0, len(sf), 256):
        d = torch.cdist(sf[i:i + 256], tf, p=2)
        val, idx = torch.topk(d, min(k, d.shape[1]), dim=1, largest=False)
        out_d.append(val.numpy())
        out_i.append(idx.numpy())
    return np.concatenate(out_d), np.concatenate(out_i)


def target_nn(sf, tf):
    """For each target, index of the nearest source (chunked over targets)."""
    out = np.empty(len(tf), dtype=np.int64)
    for j in range(0, len(tf), 512):
        d = torch.cdist(sf, tf[j:j + 512], p=2)
        out[j:j + 512] = d.argmin(dim=0).numpy()
    return out


def solve(cfg, s_xyz, t_xyz, edges, seed=None):
    edges = np.asarray(edges, dtype=np.int64)
    if len(edges) < 5:
        return dict(n=len(edges), valid=False, rr=False)
    try:
        if seed is not None:
            import open3d as o3d
            o3d.utility.random.seed(int(seed))
            np.random.seed(int(seed))
        _, T = ransacor(cfg.reg.ransac.zoe_ird,
                        iters=cfg.reg.ransac.iters).run(
            np.asarray(s_xyz, float), np.asarray(t_xyz, float), edges, scaling=True)
    except Exception as e:
        return dict(n=len(edges), valid=False, rr=False, err=repr(e)[:80])
    return dict(n=len(edges), valid=True, T=T)


def solve_closed(cfg, s_xyz, t_xyz, edges, seed=None):
    """Run the actual post-processing: tau=0.3 prune -> scale -> solver."""
    edges = np.asarray(edges, dtype=np.int64)
    if len(edges) < 5:
        return dict(n=len(edges), valid=False, rr=False, n_before=len(edges), n_after=len(edges))
    kept, scale, stats = prune_edges(edges, s_xyz, t_xyz, tau=0.3, seed=2929)
    s2, t2 = np.asarray(s_xyz, float), np.asarray(t_xyz, float)
    if scale != 1.0:
        s2 = s2 * scale
    r = solve(cfg, s2, t2, kept, seed)
    r.update(n_before=int(len(edges)), n_after=int(len(kept)),
             prune_scale=float(scale), prune_fallback=stats.get('fallback'))
    return r


def ot_edges(sf_m, tf_m, g_src, g_tgt, k=16, eps=0.05, lam=0.5, mass=0.5, iters=50):
    """Sparse partial OT with a dustbin column; returns global-index edges."""
    C = torch.cdist(sf_m, tf_m, p=2).pow(2)
    val, idx = torch.topk(C, min(k, C.shape[1]), dim=1, largest=False)
    C = val.numpy().astype(np.float64)
    idx = idx.numpy()
    scale = float(np.median(C)) + 1e-12
    K = np.exp(-C / scale / eps)
    Kd = float(np.exp(-lam / eps))
    Ns, Nt = len(sf_m), len(tf_m)
    a = np.ones(Ns) / Ns
    b = np.full(Nt, mass / Nt)
    bd = 1.0 - mass
    u = np.ones(Ns); v = np.ones(Nt); vd = 1.0
    for _ in range(iters):
        Kv = (K * v[idx]).sum(1) + Kd * vd
        u = a / np.maximum(Kv, 1e-12)
        col = np.zeros(Nt)
        np.add.at(col, idx.ravel(), (u[:, None] * K).ravel())
        v = b / np.maximum(col, 1e-12)
        vd = bd / max(float((u * Kd).sum()), 1e-12)
    P = u[:, None] * K * v[idx]
    dust = u * Kd * vd
    rowmax = P.max(1)
    sel = (P >= np.maximum(1e-6, 0.5 * rowmax[:, None])) & (P > dust[:, None])
    edges = []
    for i in range(Ns):
        js = np.nonzero(sel[i])[0]
        if len(js) == 0:
            continue
        js = js[np.argsort(-P[i, js])[:2]]
        for j in js:
            edges.append((int(g_src[i]), int(g_tgt[idx[i, j]])))
    return np.asarray(edges, dtype=np.int64) if edges else np.zeros((0, 2), np.int64)


def ratio_edges(sf_m, tf_m, g_src, g_tgt, thr=0.9, k=2):
    """B arm: source top-k + ratio test, no GT."""
    C = torch.cdist(sf_m, tf_m, p=2)
    val, idx = torch.topk(C, min(k, C.shape[1]), dim=1, largest=False)
    val, idx = val.numpy(), idx.numpy()
    edges = []
    for i in range(len(sf_m)):
        if val[i, 0] <= thr * val[i, 1] if val.shape[1] > 1 else True:
            edges.append((int(g_src[i]), int(g_tgt[idx[i, 0]])))
    return np.asarray(edges, dtype=np.int64) if edges else np.zeros((0, 2), np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--per-dataset', type=int, default=6)
    ap.add_argument('--seed', type=int, default=-1, help='-1 = no explicit seed')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    rows = []
    for f in ROWS:
        rows += json.loads((ROOT / f).read_text())
    out = []
    for ds in args.datasets.split(','):
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        pairs = {f'{ds}|{p.scene.name}|{p.query}|{p.target}': p for p in select_pairs(cfg, 'full')}
        fails = [r for r in rows if r['ds'] == ds and not any(r['ok'])]
        rng = np.random.default_rng(0)
        take = fails if len(fails) <= args.per_dataset else \
            [fails[i] for i in rng.choice(len(fails), args.per_dataset, replace=False)]
        print(ds, 'pool-missing', len(fails), 'sampled', len(take), flush=True)
        for r in take:
            key = r['key']
            if key not in pairs:
                continue
            p = pairs[key]
            stage = ROOT / STAGE[ds]
            s = torch.load(feature_path(stage, None, p, p.query), map_location='cpu')
            t = torch.load(feature_path(stage, None, p, p.target), map_location='cpu')
            for item, frame in ((s, p.query), (t, p.target)):
                item['to_fn'] = str(feature_path(stage, None, p, frame))
            pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
            sf, tf = pm.feature_pca_and_aggregate(s, t, p.query, p.target)
            sf = pm.feature_merge_on_kpts(sf, s, 'rgb')
            tf = pm.feature_merge_on_kpts(tf, t, 'dpt')
            smask = pm.match_mask('rgb', s)
            tmask = pm.match_mask('dpt', t)
            sf_m, tf_m = sf[smask].float().cpu(), tf[tmask].float().cpu()

            topd, topi = cdist_topk(sf_m, tf_m, 64)
            src_nn = topi[:, 0]
            tgt_nn = target_nn(sf_m, tf_m)
            mutual = tgt_nn[src_nn] == np.arange(len(sf_m))

            s_xyz = np.asarray(s['rgb_kpts_xyz'], float)[smask]
            t_xyz = np.asarray(t['dpt_kpts_xyz'], float)[tmask]
            gt = benchmark.ground_truth(p, cfg)
            s_xyz_t = s_xyz @ gt[:3, :3].T + gt[:3, 3]
            tree = cKDTree(t_xyz)
            dist, j_gt = tree.query(s_xyz_t, k=1)
            true_src = dist < THRES[ds]

            # global-index edges into the full arrays
            g_src = np.asarray(smask)[np.arange(len(sf_m))]
            g_tgt = np.asarray(tmask)
            mnn = np.stack([g_src, g_tgt[src_nn]], 1)
            mnn = mnn[tgt_nn[src_nn] == np.arange(len(sf_m))]
            # true label for an edge (full source idx, full target idx)
            def is_true(e):
                a = np.asarray(s['rgb_kpts_xyz'], float)[e[:, 0]]
                b = np.asarray(t['dpt_kpts_xyz'], float)[e[:, 1]]
                a = a @ gt[:3, :3].T + gt[:3, 3]
                return np.linalg.norm(a - b, axis=1) < THRES[ds]

            kept, _, _ = prune_edges(mnn, np.asarray(s['rgb_kpts_xyz'], float),
                                     np.asarray(t['dpt_kpts_xyz'], float), tau=0.3, seed=2929)
            true_mnn = mnn[is_true(mnn)]
            # B: all mutual true edges
            B = true_mnn
            # C: kept + true source-NN edges (mutual or not)
            snn = np.stack([g_src, g_tgt[src_nn]], 1)
            snn = snn[is_true(snn)]
            C = np.unique(np.vstack([kept, snn]), axis=0)
            # D: all true edges (one nearest true target per source)
            ti = np.nonzero(true_src)[0]
            D = np.stack([g_src[ti], g_tgt[j_gt[ti]]], 1)
            # E: all MNN before prune
            E = mnn
            # BP: kept (true+false) + pruned true mutual -> add true, keep false
            BP = np.unique(np.vstack([kept, true_mnn]), axis=0)
            # BF: only the true edges among kept -> remove false, no add
            BF = kept[is_true(kept)]
            rec = dict(key=key, ds=ds, true_src=int(true_src.sum()),
                       mnn=int(len(mnn)), mnn_true=int(len(true_mnn)),
                       kept=int(len(kept)), kept_true=int(is_true(kept).sum()),
                       mutual_true=int(len(true_mnn)),
                       arms={})
            bro = ratio_edges(sf_m, tf_m, g_src, g_tgt)
            ot = ot_edges(sf_m, tf_m, g_src, g_tgt)
            closed = {'AC': mnn, 'BC': B, 'CC': C, 'BPC': BP, 'BFC': BF}
            for name, edges in (('A', kept), ('B', B), ('C', C), ('D', D), ('E', E),
                                ('BR', bro), ('OT', ot), ('BP', BP), ('BF', BF)):
                r2 = solve(cfg, np.asarray(s['rgb_kpts_xyz'], float),
                           np.asarray(t['dpt_kpts_xyz'], float), edges,
                           None if args.seed < 0 else args.seed)
                ok = False
                if r2.get('valid') and r2.get('T') is not None:
                    try:
                        rre, rte = compute_T_err(gt, r2['T'])
                        ok = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
                        r2.update(rre=float(rre), rte=float(rte))
                    except Exception as e:
                        r2['err'] = repr(e)[:80]
                r2['ok'] = bool(ok)
                r2.pop('T', None)
                rec['arms'][name] = r2
            for name, edges in closed.items():
                r2 = solve_closed(cfg, np.asarray(s['rgb_kpts_xyz'], float),
                                  np.asarray(t['dpt_kpts_xyz'], float), edges,
                                  None if args.seed < 0 else args.seed)
                ok = False
                if r2.get('valid') and r2.get('T') is not None:
                    try:
                        rre, rte = compute_T_err(gt, r2['T'])
                        ok = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
                        r2.update(rre=float(rre), rte=float(rte))
                    except Exception as e:
                        r2['err'] = repr(e)[:80]
                r2['ok'] = bool(ok)
                r2.pop('T', None)
                rec['arms'][name] = r2
            out.append(rec)
            print(key, 'true', rec['true_src'], 'mnnT', rec['mnn_true'],
                  'keptT', rec['kept_true'],
                  'ok', {k: int(v['ok']) for k, v in rec['arms'].items()}, flush=True)

    def agg(S):
        return dict(pairs=len(S),
                    true_src=sum(x['true_src'] for x in S),
                    mnn_true=sum(x['mnn_true'] for x in S),
                    kept_true=sum(x['kept_true'] for x in S),
                    ok={k: sum(x['arms'][k]['ok'] for x in S) for k in ('A', 'B', 'C', 'D', 'E', 'BR', 'OT', 'BP', 'BF', 'AC', 'BC', 'CC', 'BPC', 'BFC')})
    payload = dict(gate=dict(r_thres=None), per_dataset={ds: agg([x for x in out if x['ds'] == ds])
                                                         for ds in sorted(set(x['ds'] for x in out))},
                   total=agg(out), rows=out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(dict(total=payload['total'], per_dataset=payload['per_dataset']), indent=1))


if __name__ == '__main__':
    main()
