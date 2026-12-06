"""IR / IN / FMR / RR / RRE / RTE for the dynamic selection and fixed baselines.

Reads the picks written by `freereg_dynamic/select.py` (arm/src/seed per method),
resolves each pick to its correspondence set, and uses the same official metric
implementation as `freereg_renderverify/metrics.py`.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_geometry_fusion.pilot import select_pairs
from experiments.freereg_renderverify import pairset
from experiments.freereg_renderverify.metrics import _pair_depths, ir_of, method_edges
from experiments.freereg_roma_fuse.pipeline import CONFIG as TUNED
from utils.r_eval import compute_T_err

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='full')
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--picks-dir', required=True)
    ap.add_argument('--methods', default='router,render,sparse,combo')
    ap.add_argument('--datasets', default='scannet,kitti')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    methods = args.methods.split(',')
    dss = args.datasets.split(',')
    cand = json.loads(Path(args.candidates).read_text())
    picks = {m: json.loads((Path(args.picks_dir) / f'picks_{m}.json').read_text())
             for m in methods}
    caches = {}
    for tag in ('roma', 'eloftr'):
        with open(ROOT / f'output/matchanything/strict_full_cache_{tag}.pkl', 'rb') as f:
            caches[tag] = pickle.load(f)
    by_pair = {tag: {(ds, tuple(r['pair'])): r for ds, rows in caches[tag].items()
                     for r in rows} for tag in caches}
    pairs = {}
    for ds in dss:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        for p in select_pairs(cfg, args.split):
            pairs[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = (p, cfg)
    keys = pairset.keys(pairset.load(), dss)
    out = {}
    for m in methods:
        rows = []
        for key in keys:
            ds, scene, q, t = key.split('|')
            p, cfg = pairs[key]
            pick = picks[m].get(key)
            rec = cand.get(key, {'candidates': []})
            hit = []
            if pick is not None:
                hit = [c for c in rec['candidates']
                       if c['arm'] == pick['arm'] and c['seed'] == pick['seed']]
            if not hit:
                rows.append(dict(ds=ds, ir=0.0, inl=0, fmr=False, rr=False,
                                 rre=None, rte=None))
                continue
            T = np.asarray(hit[0]['T'], np.float64)
            rec_r = by_pair['roma'][(ds, (scene, q, t))]
            cache_r = {'roma': by_pair['roma'][(ds, (scene, q, t))],
                       'eloftr': by_pair['eloftr'][(ds, (scene, q, t))]}
            uv, tuv = method_edges(pick['src'], pick['arm'], cfg, p, rec_r,
                                   cache_r, TUNED, None)
            uv = np.round(uv).astype(int)
            tuv = np.round(tuv).astype(int)
            w, h = cfg.meta.rgb_size
            dw, dh = cfg.meta.dpt_size
            ok = ((uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                  & (tuv[:, 0] >= 0) & (tuv[:, 0] < dw) & (tuv[:, 1] >= 0) & (tuv[:, 1] < dh))
            uv, tuv = uv[ok], tuv[ok]
            qa, ta = _pair_depths(p, cfg)
            gt = benchmark.ground_truth(p, cfg)
            ir, inl = ir_of(uv, tuv, qa, ta, gt, cfg)
            rre, rte = compute_T_err(gt, T)
            rr = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
            rows.append(dict(ds=ds, ir=float(ir), inl=int(inl), fmr=bool(ir > 0.05),
                             rr=rr, rre=float(rre), rte=float(rte)))
        for ds in dss + ['all']:
            sub = [r for r in rows if ds == 'all' or r['ds'] == ds]
            ok = [r for r in sub if r['rr']]
            out.setdefault(m, {})[ds] = dict(
                n=len(sub), ir=float(np.mean([r['ir'] for r in sub])),
                inl=float(np.mean([r['inl'] for r in sub])),
                fmr=float(np.mean([r['fmr'] for r in sub])),
                rr=len(ok), rr_rate=float(len(ok)) / max(len(sub), 1),
                rre=float(np.mean([r['rre'] for r in ok])) if ok else None,
                rte=float(np.mean([r['rte'] for r in ok])) if ok else None)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    for ds in dss:
        print('==', ds)
        for m in methods:
            v = out[m][ds]
            print('%-8s IR %.3f IN %6.1f FMR %.1f%% RR %.1f%% (%d/%d) RRE %s RTE %s' % (
                m, v['ir'], v['inl'], 100 * v['fmr'], 100 * v['rr_rate'], v['rr'], v['n'],
                '%.2f°' % v['rre'] if v['rre'] is not None else '—',
                '%.3f m' % v['rte'] if v['rte'] is not None else '—'))


if __name__ == '__main__':
    main()
