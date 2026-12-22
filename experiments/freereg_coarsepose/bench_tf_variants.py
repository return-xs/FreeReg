"""Benchmark TF_GLOBAL variants on a fixed manifest subset (no GT in solver)."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, time, multiprocessing as mp, sys, traceback
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose import continuous_global as CG
from experiments.freereg_coarsepose import mixture_global as MG
from experiments.freereg_coarsepose import anchor_global as AG
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair


def run_one(args):
    row, cfg = args
    base = ROOT / cfg['base']
    t0 = time.time()
    pid = row['pair_id']
    try:
        z = np.load(base / 'structural_cache/src' / row['image_file'].replace('.png', '.npz'))
        P, NP, wP = z['P'], z['NP'], z['wP']
        trP = z['tr'] if 'tr' in z.files else None
        tgt_dir = cfg.get('target_dir', 'structural_cache/tgt_conf_adap_v2')
        z = np.load(base / tgt_dir / row['cloud_file'].replace('.npy', '.npz'))
        Q, NQ, wQ = z['P'], z['NP'], z['wP']
        trQ = z['tr'] if 'tr' in z.files else None
        solver = cfg.get('solver', 'base')
        if solver == 'anchor_select':
            T, sc, _ = AG.solve_anchor_select(P, NP, wP, Q, NQ, wQ,
                                              trP=trP, trQ=trQ, **cfg.get('solve', {}))
        elif solver == 'anchor':
            T, sc, _ = AG.solve_anchor(P, NP, wP, Q, NQ, wQ,
                                       trP=trP, trQ=trQ, **cfg.get('solve', {}))
        elif solver in ('mix', 'accept'):
            kw2 = dict(cfg.get('solve', {}))
            kw2.setdefault('scoring', 'old' if solver == 'accept' else 'mix')
            T, sc, _ = MG.solve_mixture(P, NP, wP, Q, NQ, wQ,
                                        trP=trP, trQ=trQ, **kw2)
        else:
            T, sc, _ = CG.solve_continuous(P, NP, wP, Q, NQ, wQ, **cfg.get('solve', {}))
        return dict(pair_id=pid, scene=row['scene'], T=np.asarray(T).tolist(),
                    score=float(sc), time_s=float(time.time() - t0), error=None)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), T=None,
                    error=traceback.format_exc(), time_s=float(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--ids', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--target_dir', default='structural_cache/tgt_conf_adap_v2')
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=32)
    ap.add_argument('--solve-json', default='{}')
    ap.add_argument('--solver', choices=['base', 'mix', 'accept', 'anchor', 'anchor_select'], default='base')
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--stage2_top', type=int, default=None)
    a = ap.parse_args()
    man = json.load(open(ROOT / a.manifest))
    by = {p['pair_id']: p for p in man['pairs']}
    if a.ids.endswith('.json'):
        ids = json.load(open(ROOT / a.ids))['pairs']
    else:
        ids = [x.strip() for x in open(ROOT / a.ids) if x.strip()]
    if not ids:
        raise ValueError('empty ids')
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate ids in --ids')
    missing = [i for i in ids if i not in by]
    if missing:
        raise ValueError(f'ids not in manifest: {missing[:5]} (n={len(missing)})')
    solve = json.loads(a.solve_json)
    # explicit CLI overrides JSON; otherwise preserve JSON values or defaults
    if a.seeds is not None:
        solve['seeds'] = tuple(int(x) for x in a.seeds.split(','))
    elif 'seeds' in solve:
        solve['seeds'] = tuple(int(x) for x in solve['seeds'])
    else:
        solve['seeds'] = (0, 1)
    if a.stage2_top is not None:
        solve['stage2_top'] = int(a.stage2_top)
    elif 'stage2_top' not in solve:
        solve['stage2_top'] = 4
    cfg = dict(base=a.base, target_dir=a.target_dir, solver=a.solver,
               manifest=a.manifest, solve=solve)
    jobs = [(by[i], cfg) for i in ids]
    recs = {}; t0 = time.time()
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            recs[r['pair_id']] = r
            if len(recs) % 20 == 0 or r.get('error'):
                print(len(recs), '/', len(jobs), r['pair_id'],
                      'err', r.get('error') is not None,
                      't', round(r['time_s'], 2), flush=True)
    out = dict(n=len(ids), config=cfg, complete=len(recs) == len(ids),
               rows=[recs[i] for i in ids if i in recs], wall_s=time.time() - t0)
    json.dump(out, open(ROOT / a.out, 'w'))
    # unified direct-pose evaluation: every requested id enters with failure=RR0
    srows = []
    for pid in ids:
        p = by[pid]; r = recs.get(pid)
        Tgt = np.linalg.inv(np.asarray(p['source_pose'], float)) @ np.asarray(p['target_pose'], float)
        pcd = np.load(p['target_cloud']).astype(np.float64)
        res = eval_ours_pair(None if (r is None or r.get('T') is None) else r.get('T'), Tgt, pcd)
        srows.append(dict(pair_id=pid, scene=p['scene'], rr=int(res['RR']),
                          pose_valid=bool(res['pose_valid']),
                          rre=res.get('RRE'), rte=res.get('RTE'),
                          bad_pose=bool(res['bad_pose']),
                          error=None if r is None else r.get('error')))
    scenes = sorted({x['scene'] for x in srows})
    def macro_all(key):
        return float(np.mean([np.mean([x[key] for x in srows if x['scene'] == s])
                              for s in scenes]))
    def macro_valid(key):
        vals = []
        for s in scenes:
            vv = [x[key] for x in srows if x['scene'] == s and x['pose_valid']]
            if vv:
                vals.append(np.mean(vv))
        return float(np.mean(vals)) if vals else None
    ts = [x['time_s'] for x in recs.values()]
    summary = dict(n=len(srows), complete=len(recs) == len(ids),
                   macro_RR=macro_all('rr'),
                   macro_RRE=macro_valid('rre'),
                   macro_RTE=macro_valid('rte'),
                   macro_bad_pose_rate=macro_all('bad_pose'),
                   bad_pose_total=int(sum(x['bad_pose'] for x in srows)),
                   n_pose_valid=int(sum(x['pose_valid'] for x in srows)),
                   n_error=int(sum(x['error'] is not None for x in recs.values())),
                   mean_time_s=float(np.mean(ts)) if ts else None,
                   wall_s=time.time() - t0, config=cfg)
    out_path = ROOT / a.out
    summary_path = out_path.with_name(out_path.stem + '_summary.json')
    if summary_path.resolve() == out_path.resolve():
        summary_path = out_path.with_name(out_path.stem + '_summary_metrics.json')
    json.dump(summary, open(summary_path, 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
