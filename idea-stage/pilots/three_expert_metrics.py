"""Six benchmark metrics for the frozen three-expert selections.

Reads the candidate/row/pick artifacts produced by
`three_expert_dump.py` -> `three_expert_apply.py`, rebuilds the correspondence
set each pick was solved on, and reports IR, IN, FMR, RR, RRE and RTE with the
official benchmark formulas (same helpers as `freereg_renderverify/metrics.py`).

Pairs without a usable candidate count as failures (IR/IN = 0).
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from config import gen_config
from freereg_anchor import benchmark
from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from freereg_geometry_fusion.pilot import select_pairs
from freereg_renderverify.metrics import (_pair_depths, _in_bounds, ir_of,
                                          method_edges)
from freereg_roma_fuse.pipeline import CONFIG as TUNED
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--picks', required=True, help='prefix used by three_expert_apply')
    ap.add_argument('--datasets', default='kitti_odom')
    ap.add_argument('--methods', default='fusion,plain,norm,sparse')
    ap.add_argument('--cache-roma', required=True)
    ap.add_argument('--cache-eloftr', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    enable_pose_fix()
    datasets = args.datasets.split(',')
    methods = args.methods.split(',')
    cand = json.loads(Path(args.candidates).read_text())
    pick_dir = Path(args.picks).parent / (Path(args.picks).name + '_picks')
    picks = {m: json.loads((pick_dir / f'picks_{m}.json').read_text()) for m in methods}
    caches = {}
    for name, path in (('roma', args.cache_roma), ('eloftr', args.cache_eloftr)):
        with open(path, 'rb') as f:
            caches[name] = pickle.load(f)
    rows = {m: [] for m in methods}
    keys_all = []
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        by_pair = {n: {(ds, tuple(r['pair'])): r for r in caches[n][ds]} for n in caches}
        for p in select_pairs(cfg, 'full'):
            key = f'{ds}|{p.scene.name}|{p.query}|{p.target}'
            keys_all.append(key)
            rec = cand.get(key)
            gt = benchmark.ground_truth(p, cfg)
            qa = ta = None
            for m in methods:
                src = picks[m].get(key)
                hit = None
                if rec and rec['candidates'] and src:
                    hit = next((c for c in rec['candidates']
                                if c['arm'] == src['arm'] and int(c['seed']) == int(src['seed'])), None)
                if hit is None:
                    rows[m].append(dict(ds=ds, ir=0.0, inl=0, fmr=False, rr=False,
                                        rre=None, rte=None, missing=True))
                    continue
                T = np.asarray(hit['T'], np.float64)
                if not valid_pose(T):
                    rows[m].append(dict(ds=ds, ir=0.0, inl=0, fmr=False, rr=False,
                                        rre=None, rte=None, missing=True))
                    continue
                rre, rte = compute_T_err(gt, T)
                ok = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
                if qa is None:
                    qa, ta = _pair_depths(p, cfg)
                rr_cache = {n: by_pair[n][(ds, (p.scene.name, p.query, p.target))]
                            for n in by_pair}
                uv, tuv = method_edges(hit.get('src', hit['arm']), hit['arm'], cfg, p,
                                       rr_cache['roma'], rr_cache, TUNED, None)
                if len(uv) == 0:
                    ir, inl = 0.0, 0
                else:
                    uv = np.round(np.asarray(uv)).astype(int)
                    tuv = np.round(np.asarray(tuv)).astype(int)
                    w, h = cfg.meta.rgb_size
                    dw, dh = cfg.meta.dpt_size
                    keep = _in_bounds(uv, w, h) & _in_bounds(tuv, dw, dh)
                    uv, tuv = uv[keep], tuv[keep]
                    ir, inl = ir_of(uv, tuv, qa, ta, gt, cfg) if len(uv) else (0.0, 0)
                rows[m].append(dict(ds=ds, ir=float(ir), inl=int(inl), fmr=bool(ir > 0.05),
                                    rr=ok, rre=float(rre), rte=float(rte), missing=False))
        print(ds, 'pairs', sum(1 for r in rows[methods[0]] if r['ds'] == ds), flush=True)
    out = {}
    for m in methods:
        out[m] = {}
        for ds in datasets + ['all']:
            sub = [r for r in rows[m] if ds == 'all' or r['ds'] == ds]
            succ = [r for r in sub if r['rr']]
            out[m][ds] = dict(
                n=len(sub), IR=float(np.mean([r['ir'] for r in sub])),
                IN=float(np.mean([r['inl'] for r in sub])),
                FMR=float(np.mean([r['fmr'] for r in sub])),
                RR=int(len(succ)), RR_rate=float(len(succ) / max(1, len(sub))),
                RRE=float(np.mean([r['rre'] for r in succ])) if succ else None,
                RTE=float(np.mean([r['rte'] for r in succ])) if succ else None)
        print(m, {ds: out[m][ds] for ds in datasets}, flush=True)
    common = {}
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            both = [(a, b) for a, b in zip(rows[m1], rows[m2]) if a['rr'] and b['rr']]
            if not both:
                continue
            common[f'{m1}_vs_{m2}'] = dict(
                n=len(both),
                RRE_1=float(np.mean([a['rre'] for a, _ in both])),
                RTE_1=float(np.mean([a['rte'] for a, _ in both])),
                RRE_2=float(np.mean([b['rre'] for _, b in both])),
                RTE_2=float(np.mean([b['rte'] for _, b in both])))
    Path(args.out).write_text(json.dumps(dict(methods=out, common_success=common), indent=1) + '\n')


if __name__ == '__main__':
    main()
