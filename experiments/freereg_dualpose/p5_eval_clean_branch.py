"""Clean single-branch fold ablation (CPU only, reuses saved P5 correspondences).

The P5 fit/verification folds were produced from the union B+C correspondence
graph, so the earlier A+C / B-only ablations were conditional on those folds.
Here, for each branch separately (C for A+C, B for A+B/B-only):
- construct connected components using ONLY that branch's valid correspondences
  over (source query grid id, original target point ID);
- deterministically shuffle and balance whole components into fit / verification;
- solve top3 pose candidates from that branch's fit correspondences;
- score those candidates and A0 with the same continuous pose_energy on that
  branch's own verification correspondences; select min energy.
GT only for offline v2 evaluation. No GPU forward, no new RoMa forward.
"""
from __future__ import annotations
import hashlib, json, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_dualpose.p5_common import (
    get_pairs90, get_K, paths, robust_pose_solver_multi, pose_energy,
    eval_pose_est, valid_T, OUT, PRED,
)


def split_single(c, pair_id, tag):
    qids = c['qid'][c['valid']]; tids = c['tid'][c['valid']]
    idxs = np.nonzero(c['valid'])[0]
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for q, t in zip(qids, tids):
        union(('q', int(q)), ('t', int(t)))
    comps = {}
    for li, (q, t) in enumerate(zip(qids, tids)):
        comps.setdefault(find(('q', int(q))), []).append(int(li))
    roots = sorted(comps.keys(), key=lambda r: repr(r))
    seed = int(hashlib.md5((pair_id + tag).encode()).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed); rng.shuffle(roots)
    load = [0, 0]; fold_of_root = {}
    for r in roots:
        f = 0 if load[0] <= load[1] else 1
        fold_of_root[r] = f; load[f] += len(comps[r])
    fold_valid = np.full(len(qids), -1, np.int8)
    for r, items in comps.items():
        for li in items:
            fold_valid[li] = fold_of_root[r]
    fold = np.full(len(c['valid']), -1, np.int8)
    fold[idxs] = fold_valid
    return fold, dict(n_valid=int(len(idxs)), fit_n=int((fold == 0).sum()),
                      ver_n=int((fold == 1).sum()),
                      max_comp=max((len(v) for v in comps.values()), default=0))


def one(args):
    ds, pid, pair, cand_rec, A_pred, branch = args
    torch.set_num_threads(1)
    try:
        pp = paths(ds, pair); K = get_K(ds, pair)
        pcd = np.load(pp['target_cloud']).astype(np.float64)
        z = np.load(Path(OUT) / 'p5_corr' / f'{ds}__{pid}.npz')
        arr = {k: z[k] for k in z.files}
        c = {k: arr[f'{k}_{branch}'] for k in ('qid', 'u0', 'u1', 'wcert', 'tid', 'valid', 'sel')}
        fold, fstats = split_single(c, pid, branch)
        fit = fold == 0; ver = fold == 1
        u_fit = c['u0'][fit].astype(np.float64); X_fit = pcd[c['tid'][fit]].astype(np.float64)
        w_fit = np.ones(len(u_fit), np.float64) / max(len(u_fit), 1)
        u_ver = c['u0'][ver].astype(np.float64); X_ver = pcd[c['tid'][ver]].astype(np.float64)
        w_ver = np.ones(len(u_ver), np.float64) / max(len(u_ver), 1)
        T_A = np.asarray(A_pred['T'], float)
        T_A_est = np.linalg.inv(T_A) if valid_T(T_A) else None
        metA = eval_pose_est(T_A_est, pair, pcd)
        cands = [dict(branch='A', rank=0, T_est=T_A_est, metrics=metA)]
        top = robust_pose_solver_multi(u_fit, X_fit, w_fit, K, top_out=3, seed=0) if len(u_fit) >= 4 else []
        for rank, (sl, T) in enumerate(top):
            met = eval_pose_est(T, pair, pcd)
            cands.append(dict(branch=branch, rank=rank, T_est=T, solver_loss=float(sl), metrics=met))
        for cand in cands:
            cand['verify_energy'] = (pose_energy(cand['T_est'], u_ver, X_ver, w_ver, K)
                                     if cand['T_est'] is not None and len(u_ver) else None)
        return dict(ds=ds, pair_id=pid, scene=pair['scene'], block=pair['block'], branch=branch,
                    error=None, fstats=fstats,
                    u_fit=len(u_fit), u_ver=len(u_ver),
                    candidates=[dict(branch=c['branch'], rank=c['rank'],
                                     T_est=(c['T_est'].tolist() if c['T_est'] is not None else None),
                                     verify_energy=c['verify_energy'], metrics=c['metrics'])
                                for c in cands])
    except Exception:
        return dict(ds=ds, pair_id=pid, error=traceback.format_exc(), candidates=[])


def select(rows, branches, ranks):
    out = []
    for r in rows:
        if r.get('error'):
            continue
        pool = [c for c in r['candidates'] if c['branch'] in branches and c['rank'] in ranks
                and c.get('verify_energy') is not None and np.isfinite(c['verify_energy'])]
        if not pool:
            continue
        b = min(pool, key=lambda c: (c['verify_energy'], {'A': 0, 'B': 1, 'C': 2}[c['branch']], c['rank']))
        out.append(dict(ds=r['ds'], scene=r['scene'], block=r['block'], pair_id=r['pair_id'],
                        selected=b['branch'], rank=b['rank'], metrics=b['metrics']))
    return out


def summarize(rows):
    out = {}
    for ds in ('7scenes', 'scannet'):
        sub = [r for r in rows if r['ds'] == ds]
        scenes = sorted({r['scene'] for r in sub})
        def mac(fn):
            vv = []
            for sc in scenes:
                q = [fn(r) for r in sub if r['scene'] == sc and fn(r) is not None]
                if q:
                    vv.append(float(np.mean(q)))
            return float(np.mean(vv)) if vv else None
        out[ds] = dict(n=len(sub), RR=mac(lambda r: r['metrics']['RR']),
                       bad=mac(lambda r: float(r['metrics']['bad_pose'])),
                       bad_total=int(sum(bool(r['metrics']['bad_pose']) for r in sub)),
                       RRE=mac(lambda r: r['metrics']['RRE'] if r['metrics'].get('pose_valid') and r['metrics'].get('RRE') is not None else None),
                       RTE=mac(lambda r: r['metrics']['RTE'] if r['metrics'].get('pose_valid') and r['metrics'].get('RTE') is not None else None),
                       B0=mac(lambda r: r['metrics']['RR'] if r['block'] == 'B0' else None),
                       B1=mac(lambda r: r['metrics']['RR'] if r['block'] == 'B1' else None),
                       selected={k: sum(1 for r in sub if r['selected'] == k) for k in ('A', 'B', 'C')})
    return out


def main():
    pairs = {(p['dataset'], p['pair_id']): p for p in get_pairs90()}
    cand_rows = {(r['dataset'], r['pair_id']): r for r in json.load(open(OUT / 'p5_candidates.json'))['rows']}
    preds = {ds: {r['pair_id']: r for r in json.load(open(PRED[ds]))['records']} for ds in ('7scenes', 'scannet')}
    tasks = []
    for (ds, pid), pair in pairs.items():
        tasks.append((ds, pid, pair, cand_rows[(ds, pid)], preds[ds][pid], 'C'))
        tasks.append((ds, pid, pair, cand_rows[(ds, pid)], preds[ds][pid], 'B'))
    t0 = time.time()
    with mp.Pool(12) as pool:
        res = pool.map(one, tasks)
    errs = sum(1 for r in res if r.get('error'))
    print('solved', len(res), 'errs', errs, 'wall', round(time.time() - t0, 1))

    Crows = [r for r in res if r.get('branch') == 'C' and not r.get('error')]
    Brows = [r for r in res if r.get('branch') == 'B' and not r.get('error')]
    arch = {
        'AC_clean_top3': select(Crows, {'A', 'C'}, {0, 1, 2}),
        'AC_clean_top1': select(Crows, {'A', 'C'}, {0}),
        'C_clean_top1': select(Crows, {'C'}, {0}),
        'AB_clean_top3': select(Brows, {'A', 'B'}, {0, 1, 2}),
        'B_clean_top3': select(Brows, {'B'}, {0, 1, 2}),
        'B_clean_top1': select(Brows, {'B'}, {0}),
    }
    # oracle over A + branch top3 within clean candidates
    for name, rows, brs, ranks in (('oracle_AC_clean_top3', Crows, {'A', 'C'}, {0, 1, 2}),
                                   ('oracle_AB_clean_top3', Brows, {'A', 'B'}, {0, 1, 2})):
        out = []
        for r in rows:
            pool = [c for c in r['candidates'] if c['branch'] in brs and c['rank'] in ranks]
            good = [c for c in pool if c['metrics']['RR'] == 1]
            pick = good[0] if good else (pool[0] if pool else None)
            if pick:
                out.append(dict(ds=r['ds'], scene=r['scene'], block=r['block'], pair_id=r['pair_id'],
                                selected=pick['branch'], rank=pick['rank'], metrics=pick['metrics']))
        arch[name] = out
    summary = {k: summarize(v) for k, v in arch.items()}
    for k, s in summary.items():
        print(k, '7S', {x: (round(y, 4) if isinstance(y, float) else y) for x, y in s['7scenes'].items()})
        print(k, 'SN', {x: (round(y, 4) if isinstance(y, float) else y) for x, y in s['scannet'].items()})
    json.dump(dict(rows=res, arch=arch, summary=summary, wall_s=time.time() - t0),
              open(OUT / 'p5_clean_branch.json', 'w'), indent=1)
    print('saved', OUT / 'p5_clean_branch.json')


if __name__ == '__main__':
    main()
