"""Run D4-independent fixed source-view structure-field global proposal.

No training, no GT inference, no hard-threshold classification, no RoMa, no
FreeReg branch/cache in the proposal.  GT is not read here; evaluation is in
evaluate_global_proposal.py.

Modes:
  full (primary) / edge / depth / normal / no_support / support_only ablations.
Controls:
  source_shuffle : spatially permute all fixed source fields with one permutation.
  weight_perm    : permute target edge weights across structural points
                   (preserves histogram/support; depth/normal geometry remains).
  random         : evaluate the same B uniform poses as pseudo-runs and apply the
                   same quota-per-run compression to 13 candidates.
Trajectory: optional NPZ per pair with all evaluated DE poses/scores.
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K
from experiments.freereg_swapview.fixed_field_proposal import (
    build_fixed_source_data, make_objective_from_data, solve_global_fixed_field,
    random_rotvecs, FixedSourceViewObjective, TRANS_BOUND,
    FRONT_EPS, TAU_LOG_DEPTH, CONF_RATIO, SIGMA, STRIDE, RADIUS,
)
ALG_VERSION = 'fixed_field_global_v2_20261219'


def _pair_seed(pid):
    return int(str(pid).split('_')[-1][-8:], 16) % 100000


def _shuffle_source(data, seed):
    rng = np.random.RandomState(int(seed))
    E = data['E_s']; N = data['N_s']; Dc = data['D_s_coarse']; vc = data['vc_s']
    nH, nW = E.shape
    perm = rng.permutation(nH * nW)
    return dict(
        E_s=E.reshape(-1)[perm].reshape(nH, nW),
        N_s=N.reshape(-1, N.shape[-1])[perm].reshape(nH, nW, N.shape[-1]),
        D_s_coarse=Dc.reshape(-1)[perm].reshape(nH, nW),
        vc_s=vc.reshape(-1)[perm].reshape(nH, nW),
    )


def _quota_compress(run_lists, n_cand):
    """run_lists: list of lists of (score, payload) per pseudo/DE run.
    Retain one best per run, then round-robin second/third best by run best score."""
    orders = [sorted(range(len(r)), key=lambda i: -r[i][0]) for r in run_lists]
    run_best = [r[o[0]][0] if len(o) else -1e30 for r, o in zip(run_lists, orders)]
    run_order = sorted(range(len(run_lists)), key=lambda i: -run_best[i])
    taken = [set() for _ in run_lists]
    picked = []
    for ri in range(len(run_lists)):
        if len(orders[ri]):
            j = orders[ri][0]; picked.append((ri, j)); taken[ri].add(j)
    cursor = [1] * len(run_lists)
    while len(picked) < n_cand:
        added = False
        for ri in run_order:
            if len(picked) >= n_cand:
                break
            while cursor[ri] < len(orders[ri]) and orders[ri][cursor[ri]] in taken[ri]:
                cursor[ri] += 1
            if cursor[ri] < len(orders[ri]):
                j = orders[ri][cursor[ri]]
                picked.append((ri, j)); taken[ri].add(j); added = True
        if not added:
            break
    return picked


def _random_control(obj, n_runs, per_run, n_cand, seed, record=False):
    """B uniform random poses split into n_runs pseudo-runs, same compression."""
    rng = np.random.RandomState(int(seed) + 991)
    run_lists = []
    traj = []
    n_eval = 0
    for ri in range(n_runs):
        X = np.empty((per_run, 6), np.float64)
        X[:, :3] = random_rotvecs(rng, per_run)
        X[:, 3:6] = rng.uniform(-TRANS_BOUND, TRANS_BOUND, (per_run, 3))
        S = np.empty(per_run, np.float64)
        for st in range(0, per_run, 500):
            S[st:st + 500] = obj.score_x_batch(X[st:st + 500])
        n_eval += per_run
        run_lists.append([(float(S[i]), X[i]) for i in range(per_run)])
        if record:
            traj.append(dict(seed=ri, x=X.astype(np.float32), s=S.astype(np.float32)))
    picked = _quota_compress(run_lists, n_cand)
    pool = []
    for k, (ri, j) in enumerate(picked):
        sc, X = run_lists[ri][j]
        T = obj.x_to_T(X[None])[0]
        pool.append(dict(T=T.tolist(), score=float(sc), seed=int(ri),
                         origin='random_quota', run_rank=int(j),
                         provenance=dict(pseudo_run=int(ri), index=int(j))))
    pool.sort(key=lambda z: (-z['score'], z['seed'], z['run_rank']))
    for i, c in enumerate(pool):
        c['rank'] = i
    return pool, n_eval, traj


def run_one(args):
    pid, row, opt = args
    t0 = time.time()
    try:
        ds = opt['dataset']; K = get_K(ds, row); pp = paths(ds, row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        obj, data = build_fixed_source_data(Ds, Q, K, K, H, W,
                                            stride=opt['stride'], radius=opt['radius'],
                                            sigma=opt['sigma'], conf_ratio=3.5)
        pseed = _pair_seed(pid)
        control = opt['control']
        planned_eval = len(opt['seeds']) * (opt['maxiter'] + 1) * opt['pop']
        base_meta = dict(dataset=ds, mode=opt['mode'], control=control,
                         seeds=list(opt['seeds']), pop=opt['pop'],
                         maxiter=opt['maxiter'], n_cand=opt['n_cand'],
                         stride=opt['stride'], radius=opt['radius'],
                         sigma=opt['sigma'], conf_ratio=CONF_RATIO,
                         front_eps=FRONT_EPS, tau_log_depth=TAU_LOG_DEPTH,
                         use_facing=True, trans_bound=TRANS_BOUND,
                         algorithm_version=ALG_VERSION,
                         planned_eval=planned_eval,
                         data_meta=data['meta'])
        if control == 'random':
            if control and opt['mode'] != 'full':
                pass
            obj = make_objective_from_data(data, K, H, W, stride=opt['stride'],
                                           sigma=opt['sigma'], mode=opt['mode'])
            pool, nev, rtraj = _random_control(obj, len(opt['seeds']),
                                               (opt['maxiter'] + 1) * opt['pop'],
                                               opt['n_cand'], opt['random_seed'] + pseed,
                                               record=bool(opt.get('trajectory')))
            traj_path = None
            if opt.get('trajectory') and opt.get('trajectory_dir'):
                tdir = ROOT / opt['trajectory_dir'] / f"{opt['tag']}"
                tdir.mkdir(parents=True, exist_ok=True)
                save = {}
                for rr in rtraj:
                    save[f"x_seed{rr['seed']}"] = rr['x']; save[f"s_seed{rr['seed']}"] = rr['s']
                traj_path = str(tdir / f"{pid}.npz"); np.savez_compressed(traj_path, **save)
            meta = dict(base_meta, strategy='random', trajectory=traj_path,
                        bookkeeping='uniform random pseudo-runs + same quota compression')
            return dict(pair_id=pid, scene=row['scene'], error=None,
                        candidates=pool, runs=[],
                        n_eval_search=int(nev), n_eval_total=int(nev),
                        meta=meta, sec=time.time() - t0)
        w_t = data['w_t']; src_fields = None
        if control == 'weight_perm':
            rng = np.random.RandomState(pseed + 17)
            w_t = w_t[rng.permutation(len(w_t))]
        elif control == 'source_shuffle':
            src_fields = _shuffle_source(data, pseed + 23)
        elif control not in ('none', ''):
            raise ValueError('unknown control ' + str(control))
        obj = make_objective_from_data(data, K, H, W, stride=opt['stride'],
                                       sigma=opt['sigma'], mode=opt['mode'],
                                       source_fields=src_fields, w_t=w_t)
        res = solve_global_fixed_field(obj, seeds=tuple(opt['seeds']),
                                       pop=opt['pop'], maxiter=opt['maxiter'],
                                       trans_bound=TRANS_BOUND, n_cand=opt['n_cand'],
                                       strategy=opt['strategy'],
                                       record_trajectory=opt.get('trajectory', False))
        traj_path = None
        if opt.get('trajectory') and opt.get('trajectory_dir'):
            tdir = ROOT / opt['trajectory_dir'] / f"{opt['tag']}"
            tdir.mkdir(parents=True, exist_ok=True)
            save = {}
            for rr in res['trajectory']:
                save[f"x_seed{rr['seed']}"] = rr['x']
                save[f"s_seed{rr['seed']}"] = rr['s']
            traj_path = str(tdir / f"{pid}.npz")
            np.savez_compressed(traj_path, **save)
        res.pop('trajectory', None)
        return dict(pair_id=pid, scene=row['scene'], error=None,
                    candidates=res['candidates'], runs=res['runs'],
                    n_eval_search=res['n_eval_search'],
                    n_eval_total=res['n_eval_total'],
                    meta=dict(base_meta, strategy=opt['strategy'],
                              trajectory=traj_path,
                              bookkeeping='quota-per-run retention; no distance-threshold dedup'),
                    sec=time.time() - t0)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    candidates=[], runs=[], n_eval_search=0, n_eval_total=0,
                    meta=dict(dataset=opt['dataset'], mode=opt['mode'],
                              control=opt['control'], seeds=list(opt['seeds'])),
                    sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', default='output/freereg_swapview/independent_pairs.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--seeds', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--pop', type=int, default=60)
    ap.add_argument('--maxiter', type=int, default=23)
    ap.add_argument('--n_cand', type=int, default=13)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--radius', type=int, default=2)
    ap.add_argument('--sigma', type=float, default=2.0)
    ap.add_argument('--mode', default='full',
                    choices=['full', 'edge', 'depth', 'normal', 'no_support', 'support_only'])
    ap.add_argument('--control', default='none',
                    choices=['none', 'source_shuffle', 'weight_perm', 'random'])
    ap.add_argument('--strategy', default='best1bin',
                    choices=['best1bin', 'rand1bin', 'currenttobest1bin'])
    ap.add_argument('--random-seed', type=int, default=123)
    ap.add_argument('--trajectory', type=int, default=0)
    ap.add_argument('--trajectory-dir', default='output/freereg_swapview/trajectories')
    ap.add_argument('--tag', default='global')
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    seeds = tuple(int(x) for x in a.seeds.split(',') if x.strip())
    opt = dict(dataset=a.dataset, seeds=seeds, pop=a.pop, maxiter=a.maxiter,
               n_cand=a.n_cand, stride=a.stride, radius=a.radius, sigma=a.sigma,
               mode=a.mode, control=a.control, strategy=a.strategy,
               random_seed=a.random_seed, trajectory=bool(a.trajectory),
               trajectory_dir=a.trajectory_dir, tag=a.tag)
    tasks = [(pid, man[pid], opt) for pid in ids if pid in man]
    rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, max(len(tasks), 1))) as pool:
        for rec in pool.imap_unordered(run_one, tasks):
            rows.append(rec)
            if len(rows) % 4 == 0 or len(rows) == len(tasks):
                nerr = sum(r.get('error') is not None for r in rows)
                print(len(rows), '/', len(tasks), 'err', nerr,
                      'last', rec['pair_id'], 'sec', round(rec.get('sec', 0), 2), flush=True)
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(dataset=a.dataset, n=len(rows),
                             seeds=list(seeds), pop=a.pop, maxiter=a.maxiter,
                             n_cand=a.n_cand, stride=a.stride, radius=a.radius,
                             sigma=a.sigma, mode=a.mode, control=a.control,
                             strategy=a.strategy,
                             planned_eval_per_pair=len(seeds) * (a.maxiter + 1) * a.pop,
                             note='D4/D5-independent fixed-field global proposal; no GT read'),
                   rows=rows), open(outp, 'w'), indent=1)
    print('saved', outp)


if __name__ == '__main__':
    main()
