"""Structure-aware edge selection pilot (corrected per GPT code review).

Protocol: 24 pool-missing pairs; same candidate set / pre-prune budget / post-prune
edge count / tau=0.3 prune / source-only scale / same RANSAC solver.

Arms:
  B  no-structure one-to-one by descriptor cost
  C  structure: fixed source-neighbour connection table + 3D distance affinity
  S  shuffled: same connection table, target geometry permuted within valid targets
  D  affinity-graph degree
  R  random
  A  current mutual-NN reference

GT is used only for scoring. Three independent unseeded repetitions are reported
per repetition (Open3D RANSAC has no reliable seed hook).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, select_pairs  # noqa: E402
from experiments.freereg_scale_prune.scale_prune import prune_edges  # noqa: E402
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

from experiments.freereg_structmatch.pipeline.gen_match import pipeline_match  # noqa: E402

STAGE = {'3dmatch': 'output/freereg_da3/strict-full-3dmatch',
         'scannet': 'output/freereg_da3/strict-full-scannet'}
ROWS = ['output/matchanything/three_expert_rows_disp.json',
        'output/matchanything/three_expert_rows_3d_disp.json']


def edge_sorted(edges):
    e = np.asarray(edges, dtype=np.int64)
    if len(e) == 0:
        return e.reshape(0, 2)
    return e[np.lexsort((e[:, 1], e[:, 0]))]


def prune_once(edges, s_xyz, t_xyz):
    edges = edge_sorted(edges)
    if len(edges) < 5:
        return edges, 1.0, 'too_few'
    kept, scale, stats = prune_edges(edges, s_xyz, t_xyz, tau=0.3, seed=2929)
    return edge_sorted(kept), float(scale), stats.get('fallback')


def solve_kept(cfg, s_xyz, t_xyz, kept, scale):
    kept = edge_sorted(kept)
    if len(kept) < 5:
        return dict(n=int(len(kept)), valid=False, ok=False, scale=float(scale))
    s2 = np.asarray(s_xyz, float) * (scale if scale != 1.0 else 1.0)
    try:
        _, T = ransacor(cfg.reg.ransac.zoe_ird, iters=cfg.reg.ransac.iters).run(
            s2, np.asarray(t_xyz, float), kept, scaling=True)
    except Exception as e:
        return dict(n=int(len(kept)), valid=False, ok=False, err=repr(e)[:80],
                    scale=float(scale))
    return dict(n=int(len(kept)), valid=True, ok=False, scale=float(scale), T=T)


def one_to_one(score, edges, budget):
    edges = np.asarray(edges, dtype=np.int64)
    if budget <= 0 or len(edges) == 0:
        return np.zeros((0, 2), np.int64)
    order = np.lexsort((edges[:, 1], edges[:, 0], -np.asarray(score, float)))
    used_s, used_t, out = set(), set(), []
    for e in order:
        i, j = int(edges[e][0]), int(edges[e][1])
        if i in used_s or j in used_t:
            continue
        used_s.add(i); used_t.add(j); out.append(e)
        if len(out) >= budget:
            break
    return edges[np.asarray(out, np.int64)]


def trim_by_score(edges, score_map, m):
    edges = np.asarray(edges, dtype=np.int64)
    if m <= 0 or len(edges) <= m:
        return edges
    order = sorted(range(len(edges)),
                   key=lambda t: (-score_map.get((int(edges[t, 0]), int(edges[t, 1])), -1e9),
                                  int(edges[t, 0]), int(edges[t, 1])))
    return edges[np.asarray(order[:m], np.int64)]


def build_edges(top_idx, top_cost, g_src, g_tgt):
    E, C = [], []
    for i in range(top_idx.shape[0]):
        for k in range(top_idx.shape[1]):
            E.append((int(g_src[i]), int(g_tgt[top_idx[i, k]])))
            C.append(float(top_cost[i, k]))
    return np.asarray(E, np.int64), np.asarray(C, np.float64)


def fixed_connections(E, s_xyz, radius=0.6, neigh=4):
    """Undirected connection table over candidate edges; no shared target."""
    src = E[:, 0]
    uniq, inv = np.unique(src, return_inverse=True)
    tree = cKDTree(s_xyz[uniq])
    by_src = {}
    for e, u in enumerate(inv):
        by_src.setdefault(int(u), []).append(e)
    pair_map = {}
    for u in range(len(uniq)):
        eu = by_src.get(u, [])
        if not eu:
            continue
        cand = tree.query_ball_point(s_xyz[uniq[u]], r=radius)
        cand = [v for v in cand if v != u]
        if len(cand) > neigh:
            d = np.linalg.norm(s_xyz[uniq[cand]] - s_xyz[uniq[u]], axis=1)
            cand = [cand[i] for i in np.argsort(d)[:neigh]]
        for v in cand:
            ev = by_src.get(int(v), [])
            if not ev:
                continue
            du = float(np.linalg.norm(s_xyz[uniq[u]] - s_xyz[uniq[v]]))
            for e1 in eu:
                for e2 in ev:
                    if e1 == e2 or E[e1, 1] == E[e2, 1]:
                        continue
                    key = (min(e1, e2), max(e1, e2))
                    if key not in pair_map:
                        pair_map[key] = du
    rows, cols, ds = [], [], []
    for (a, b), d in pair_map.items():
        rows += [a, b]; cols += [b, a]; ds += [d, d]
    return (np.asarray(rows, np.int64), np.asarray(cols, np.int64),
            np.asarray(ds, np.float64))


def affinity_scores(E, conn, t_xyz, scale, sigma):
    rows, cols, ds = conn
    if len(rows) == 0:
        return None, None
    j1 = E[rows, 1]
    j2 = E[cols, 1]
    dt = np.linalg.norm(t_xyz[j1] - t_xyz[j2], axis=1)
    c = np.exp(-((ds - dt / max(scale, 1e-6)) / max(sigma, 1e-6)) ** 2)
    W = coo_matrix((c, (rows, cols)), shape=(len(E), len(E))).tocsr()
    return W, np.asarray(W.sum(1)).ravel()


def spectral(W, cost, unary=0.1, iters=500, tol=1e-6):
    from scipy.sparse.linalg import eigsh
    n = W.shape[0]
    if W is None or n < 2 or W.nnz == 0:
        return None, False
    try:
        vals, vecs = eigsh(W, k=1, which='LA', maxiter=iters, tol=tol)
        v = np.asarray(vecs[:, 0], float)
    except Exception:
        return None, False
    if not np.all(np.isfinite(v)):
        return None, False
    if v.sum() < 0:
        v = -v
    u = -np.asarray(cost, float)
    u = np.exp((u - u.max()) / max(np.std(u), 1e-6))
    u = u / (np.linalg.norm(u) + 1e-12)
    score = (1.0 - unary) * (v / (np.linalg.norm(v) + 1e-12)) + unary * u
    return score / (np.linalg.norm(score) + 1e-12), True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--per-dataset', type=int, default=12)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--budget', type=int, default=2000)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--sigma', type=float, default=0.2)
    ap.add_argument('--radius', type=float, default=0.6)
    ap.add_argument('--neigh', type=int, default=4)
    ap.add_argument('--unary', type=float, default=0.1)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.budget <= 0 or args.reps <= 0 or args.k <= 1:
        raise SystemExit('budget/reps must be positive and k>1')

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
            t0 = time.time()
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
            if len(smask) < 5 or len(tmask) < 5:
                continue
            sf_m, tf_m = sf[smask].float().cpu(), tf[tmask].float().cpu()
            g_src = np.asarray(smask)[np.arange(len(sf_m))]
            g_tgt = np.asarray(tmask)

            s_xyz = np.asarray(s['rgb_kpts_xyz'], float)
            t_xyz = np.asarray(t['dpt_kpts_xyz'], float)
            gt = benchmark.ground_truth(p, cfg)

            C = torch.cdist(sf_m, tf_m, p=2)
            top_cost, top_idx = torch.topk(C, min(args.k, C.shape[1]), dim=1, largest=False)
            top_cost, top_idx = top_cost.numpy(), top_idx.numpy()
            E, cost = build_edges(top_idx, top_cost, g_src, g_tgt)
            if len(E) == 0:
                continue

            nn1 = top_idx[:, 0]
            tgt = np.empty(len(tf_m), dtype=np.int64)
            for j0 in range(0, len(tf_m), 512):
                d = torch.cdist(sf_m, tf_m[j0:j0 + 512], p=2)
                tgt[j0:j0 + 512] = d.argmin(dim=0).numpy()
            mnn = np.stack([g_src, g_tgt[nn1]], 1)
            mnn = mnn[tgt[nn1] == np.arange(len(nn1))]
            _, scale, _ = prune_once(mnn, s_xyz, t_xyz)
            if not np.isfinite(scale) or scale <= 0:
                scale = 1.0

            conn = fixed_connections(E, s_xyz, args.radius, args.neigh)
            W, deg = affinity_scores(E, conn, t_xyz, scale, args.sigma)
            tgeo_shuf = t_xyz.copy()
            perm = rng.permutation(len(g_tgt))
            tgeo_shuf[g_tgt] = t_xyz[g_tgt[perm]]
            Ws, _ = affinity_scores(E, conn, tgeo_shuf, scale, args.sigma)
            v, conv = spectral(W, cost, args.unary)
            vs, convs = spectral(Ws, cost, args.unary)
            fallback = None
            if v is None or not np.all(np.isfinite(v)):
                v = -cost
                fallback = 'graph_spectral'
            if vs is None or not np.all(np.isfinite(vs)):
                vs = -cost
                fallback = 'graph_spectral'
            s_cost = -cost
            s_rand = rng.random(len(E))
            s_deg = deg if deg is not None else np.zeros(len(E))

            B = one_to_one(s_cost, E, args.budget)
            C_ = one_to_one(v, E, args.budget)
            S_ = one_to_one(vs, E, args.budget)
            D_ = one_to_one(s_deg, E, args.budget)
            R_ = one_to_one(s_rand, E, args.budget)
            m_pre = min(len(B), len(C_), len(S_))
            if m_pre < 5:
                out.append(dict(key=key, ds=ds, n_edges=int(len(E)), m_pre=int(m_pre),
                                skip='too_few_selected', fallback=fallback))
                continue
            score_maps = {}
            for name, sc in (('B', s_cost), ('C', v), ('S', vs)):
                d = {}
                for e, (i, j) in enumerate(E):
                    d[(int(i), int(j))] = float(sc[e])
                score_maps[name] = d
            maps = {'B': score_maps['B'], 'C': score_maps['C'], 'S': score_maps['S'],
                    'D': {(int(i), int(j)): float(s_deg[e]) for e, (i, j) in enumerate(E)},
                    'R': {(int(i), int(j)): float(s_rand[e]) for e, (i, j) in enumerate(E)}}
            arms = {
                'A': mnn,
                'B': trim_by_score(B, maps['B'], m_pre),
                'C': trim_by_score(C_, maps['C'], m_pre),
                'S': trim_by_score(S_, maps['S'], m_pre),
                'D': trim_by_score(D_, maps['D'], m_pre),
                'R': trim_by_score(R_, maps['R'], m_pre),
            }
            kept, scales, pfb = {}, {}, {}
            for name in ('B', 'C', 'S'):
                kept[name], scales[name], pfb[name] = prune_once(arms[name], s_xyz, t_xyz)
            m_post = min(len(kept['B']), len(kept['C']), len(kept['S']))
            if m_post < 5:
                out.append(dict(key=key, ds=ds, n_edges=int(len(E)), m_pre=int(m_pre),
                                m_post=int(m_post), skip='too_few_post', fallback=fallback,
                                pfb=pfb))
                continue
            for name in ('B', 'C', 'S'):
                kept[name] = trim_by_score(kept[name], score_maps[name], m_post)
            for name in ('D', 'R'):
                kp, sc, _ = prune_once(arms[name], s_xyz, t_xyz)
                kept[name], scales[name] = trim_by_score(kp, maps[name], m_post), sc
            rec = dict(key=key, ds=ds, n_edges=int(len(E)), m_pre=int(m_pre),
                       m_post=int(m_post), scale=float(scale), fallback=fallback,
                       conv=bool(conv), conv_shuf=bool(convs), pfb=pfb,
                       cand_true=int(np.sum(np.linalg.norm(
                           (s_xyz[E[:, 0]] @ gt[:3, :3].T + gt[:3, 3]) - t_xyz[E[:, 1]], axis=1) < 0.3)),
                       arms={})
            for name in ('B', 'C', 'S'):
                reps = []
                for _ in range(args.reps):
                    r2 = solve_kept(cfg, s_xyz, t_xyz, kept[name], scales[name])
                    if r2.get('valid') and r2.get('T') is not None:
                        try:
                            rre, rte = compute_T_err(gt, r2['T'])
                            r2['ok'] = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
                            r2['rre'], r2['rte'] = float(rre), float(rte)
                        except Exception:
                            r2['ok'] = False
                    r2.pop('T', None)
                    reps.append(r2)
                rec['arms'][name] = dict(ok_reps=[int(x['ok']) for x in reps],
                                         n=[x.get('n') for x in reps])
            for name in ('A', 'D', 'R'):
                reps = []
                for _ in range(args.reps):
                    if name == 'A':
                        kp, sc, _ = prune_once(arms[name], s_xyz, t_xyz)
                    else:
                        kp, sc = kept[name], scales[name]
                    r2 = solve_kept(cfg, s_xyz, t_xyz, kp, sc)
                    if r2.get('valid') and r2.get('T') is not None:
                        try:
                            rre, rte = compute_T_err(gt, r2['T'])
                            r2['ok'] = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
                            r2['rre'], r2['rte'] = float(rre), float(rte)
                        except Exception:
                            r2['ok'] = False
                    r2.pop('T', None)
                    reps.append(r2)
                rec['arms'][name] = dict(ok_reps=[int(x['ok']) for x in reps],
                                         n=[x.get('n') for x in reps])
            rec['seconds'] = round(time.time() - t0, 2)
            out.append(rec)
            print(key, 'E', len(E), 'm', m_pre, m_post,
                  {k: v['ok_reps'] for k, v in rec['arms'].items()}, flush=True)

    def agg(S):
        names = ['A', 'B', 'C', 'S', 'D', 'R']
        return dict(pairs=len(S),
                    ok_reps={n: [sum(x['arms'][n]['ok_reps'][r] for x in S) for r in range(args.reps)]
                             for n in names},
                    recover={f'{a}-{b}': [sum(1 for x in S if x['arms'][a]['ok_reps'][r] and
                                          not x['arms'][b]['ok_reps'][r])
                                      for r in range(args.reps)] for a, b in
                             (('C', 'B'), ('S', 'B'), ('C', 'S'))},
                    lose={f'{a}-{b}': [sum(1 for x in S if x['arms'][b]['ok_reps'][r] and
                                         not x['arms'][a]['ok_reps'][r])
                                   for r in range(args.reps)] for a, b in
                          (('C', 'B'), ('S', 'B'), ('C', 'S'))})
    payload = dict(params=dict(k=args.k, budget=args.budget, reps=args.reps,
                               sigma=args.sigma, radius=args.radius, neigh=args.neigh,
                               unary=args.unary),
                   per_dataset={ds: agg([x for x in out if x.get('ds') == ds and 'arms' in x])
                                for ds in sorted(set(x.get('ds') for x in out))},
                   total=agg([x for x in out if 'arms' in x]), rows=out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(dict(total=payload['total'], per_dataset=payload['per_dataset']), indent=1))


if __name__ == '__main__':
    main()
