"""Six benchmark metrics for the dynamic-weight picks.

Reads the picks saved by `dynamic_weight_pilot2.py` (candidate indices per
pair), maps each index back to its candidate arm/seed, rebuilds the
correspondence set the candidate was solved on, and computes IR / IN / FMR /
RR / RRE / RTE with the official formulas.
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
PRESETS = {
    'dev': dict(rows='output/matchanything/three_expert_rows_disp.json',
                cand='output/matchanything/full_cand.json',
                roma='output/matchanything/strict_full_cache_roma.pkl',
                elo='output/matchanything/strict_full_cache_eloftr.pkl',
                datasets=['scannet', 'kitti'], source='dev'),
    'odom': dict(rows='output/matchanything/three_expert_rows_kitti_odom2_disp.json',
                 cand='output/matchanything/full_cand_kitti_odom2.json',
                 roma='output/matchanything/full_cache_roma_kitti_odom2.pkl',
                 elo='output/matchanything/full_cache_eloftr_kitti_odom2.pkl',
                 datasets=['kitti_odom00', 'kitti_odom05', 'kitti_odom07'],
                 source='frozen'),
    '3d': dict(rows='output/matchanything/three_expert_rows_3d_disp.json',
               cand='output/matchanything/full_cand_3dmatch.json',
               roma='output/matchanything/full_cache_roma_3dmatch.pkl',
               elo='output/matchanything/full_cache_eloftr_3dmatch.pkl',
               datasets=['3dmatch'], source='frozen'),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group', choices=list(PRESETS), required=True)
    ap.add_argument('--picks', default='output/matchanything/dynamic_weight2_all.json')
    ap.add_argument('--methods', default='fixed,hybrid,cand_invvar,margin_conf,calib')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    enable_pose_fix()
    pre = PRESETS[args.group]
    rows = json.load(open(ROOT / pre['rows']))
    rows = [r for r in rows if r['ds'] in pre['datasets']]
    cand = json.loads((ROOT / pre['cand']).read_text())
    doc = json.load(open(ROOT / args.picks))
    if pre['source'] == 'dev':
        picks = {m: doc['dev'][m]['picks_idx'] for m in args.methods.split(',')}
    else:
        stem = Path(pre['rows']).stem
        picks = {m: doc['frozen'][stem]['picks_idx'][m] for m in args.methods.split(',')}
    methods = list(picks)
    caches = {}
    for name, path in (('roma', pre['roma']), ('eloftr', pre['elo'])):
        with open(ROOT / path, 'rb') as f:
            caches[name] = pickle.load(f)
    cache_idx = {n: {(ds, tuple(x['pair'])): x for ds, rows_ in caches[n].items()
                     for x in rows_} for n in caches}
    pairs, cfgs = {}, {}
    for ds in pre['datasets']:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        cfgs[ds] = cfg
        for p in select_pairs(cfg, 'full'):
            pairs[(ds, p.scene.name, p.query, p.target)] = p
    prepared = []
    for i, r in enumerate(rows):
        ds, scene, q, t = r['key'].split('|')
        rec = cand[r['key']]
        valid = [c for c in rec['candidates']
                 if valid_pose(np.asarray(c['T'], float))]
        prepared.append((i, r, pairs[(ds, scene, q, t)], cfgs[ds], rec, valid))
    per = {m: [] for m in methods}
    for i, r, p, cfg, rec, valid in prepared:
        gt = benchmark.ground_truth(p, cfg)
        qa, ta = _pair_depths(p, cfg)
        rr_cache = {n: cache_idx[n][(r['ds'], (p.scene.name, p.query, p.target))]
                    for n in caches}
        for m in methods:
            j = int(picks[m][i])
            if j < 0 or j >= len(valid):
                per[m].append(dict(ds=r['ds'], ir=0.0, inl=0, fmr=False, rr=False,
                                   rre=None, rte=None))
                continue
            c = valid[j]
            T = np.asarray(c['T'], float)
            rre, rte = compute_T_err(gt, T)
            ok = bool(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres)
            uv, tuv = method_edges(c.get('src', c['arm']), c['arm'], cfg, p,
                                   rr_cache['roma'], rr_cache, TUNED, None)
            if len(uv):
                uv = np.round(np.asarray(uv)).astype(int)
                tuv = np.round(np.asarray(tuv)).astype(int)
                w, h = cfg.meta.rgb_size
                dw, dh = cfg.meta.dpt_size
                keep = _in_bounds(uv, w, h) & _in_bounds(tuv, dw, dh)
                uv, tuv = uv[keep], tuv[keep]
                ir, inl = ir_of(uv, tuv, qa, ta, gt, cfg) if len(uv) else (0.0, 0)
            else:
                ir, inl = 0.0, 0
            per[m].append(dict(ds=r['ds'], ir=float(ir), inl=int(inl),
                               fmr=bool(ir > 0.05), rr=ok, rre=float(rre),
                               rte=float(rte)))
    summary = {}
    for m in methods:
        entry = {}
        for ds in pre['datasets'] + ['all']:
            sub = [x for x in per[m] if ds == 'all' or x['ds'] == ds]
            succ = [x for x in sub if x['rr']]
            entry[ds] = dict(n=len(sub), IR=float(np.mean([x['ir'] for x in sub])),
                             IN=float(np.mean([x['inl'] for x in sub])),
                             FMR=float(np.mean([x['fmr'] for x in sub])),
                             RR=len(succ), RR_rate=len(succ) / max(1, len(sub)),
                             RRE=float(np.mean([x['rre'] for x in succ])) if succ else None,
                             RTE=float(np.mean([x['rte'] for x in succ])) if succ else None)
        summary[m] = entry
        print(m, {ds: entry[ds] for ds in pre['datasets']}, flush=True)
    (ROOT / args.out).write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
