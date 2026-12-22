"""Offline diagnostic: candidate-level RRE vs existing proxy/rotation features.

No new selection rule is deployed here; GT RRE is used only offline to measure
headroom and feature predictiveness on frozen dev56 candidate pools.
"""
from __future__ import annotations
import argparse, json, os, sys, multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K, T_gt_s2t
from experiments.freereg_swapview.fixed_field_proposal import build_fixed_source_data
from experiments.freereg_swapview.structural_prior_proposal import _sample_normal_units
from experiments.freereg_swapview.eval_rre_coarse_fine import (
    T_to_x, batch_components, rotation_kernel_J,
)
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _batch_metrics


def one(args):
    pid, row, d4_Ts, st_Ts, opt = args
    from scipy.spatial.transform import Rotation as Rot
    K = get_K('7scenes', row); pp = paths('7scenes', row)
    Ds = np.load(pp['source_da3']).astype(np.float32)
    Q = np.load(pp['target_cloud']).astype(np.float64)
    H, W = Ds.shape
    obj, data = build_fixed_source_data(Ds, Q, K, K, H, W)
    Tgt = T_gt_s2t(row); Tgtc = np.linalg.inv(Tgt); S = _S4(Q)
    Ts = list(d4_Ts) + list(st_Ts)
    src = ['d4'] * len(d4_Ts) + ['struct'] * len(st_Ts)
    X = np.asarray([T_to_x(T) for T in Ts], float)
    met = _batch_metrics(X, Tgtc, Tgt, S)
    comps = batch_components(obj, Ts)
    fs = data['feat_s']; vc = fs['vc']
    Ns = fs['N'][vc].astype(float); Ns /= np.maximum(np.linalg.norm(Ns, axis=1, keepdims=True), 1e-9)
    Nt = data['N_t'].astype(float); Nt /= np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-9)
    rng = np.random.RandomState(0)
    As, _ = _sample_normal_units(Ns, 200, rng); At, _ = _sample_normal_units(Nt, 200, rng)
    J = np.array([rotation_kernel_J(T[:3, :3], As, At) for T in Ts])
    feats = dict(J=J)
    for k in ('score', 'edge_term', 'depth_term', 'normal_term', 'normal_dot',
              'depth_corr', 'support_edge', 'support_depth', 'support_normal'):
        if k in comps:
            feats[k] = np.asarray(comps[k], float)
    out = []
    for i in range(len(Ts)):
        out.append(dict(
            idx=i, src=src[i], RRE=float(met['RRE'][i]), RTE=float(met['RTE'][i]),
            rmse=float(met['rmse'][i]), RR=int(met['RR'][i]),
            **{k: float(v[i]) for k, v in feats.items()}))
    return dict(pair_id=pid, scene=row['scene'], error=None, cands=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--d4-candidates', required=True)
    ap.add_argument('--struct-candidates', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    man = load_manifest('7scenes')
    ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    d4 = {r['pair_id']: r for r in json.load(open(ROOT / a.d4_candidates))['rows']}
    st = {r['pair_id']: r for r in json.load(open(ROOT / a.struct_candidates))['rows']}
    tasks = []
    for pid in ids:
        d4_Ts = [np.asarray(c['T'], float) for c in d4[pid]['candidates']]
        st_Ts = [np.asarray(c['T'], float) for c in st[pid]['candidates']]
        tasks.append((pid, man[pid], d4_Ts, st_Ts, {}))
    rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, len(tasks))) as pool:
        for rec in pool.imap_unordered(one, tasks):
            rows.append(rec)
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    for r in rows:
        cs = r['cands']
        r['min_RRE'] = float(min(c['RRE'] for c in cs))
        r['n_RRE_lt5'] = int(sum(c['RRE'] < 5 for c in cs))
    # feature selection top-1 offline over candidates
    feature_names = ['score', 'edge_term', 'depth_term', 'normal_term', 'normal_dot',
                     'depth_corr', 'support_edge', 'support_depth', 'support_normal', 'J']
    fs = {}
    for fn in feature_names:
        if not all(any(fn in c for c in r['cands']) for r in rows):
            continue
        rre_sel = []; p5 = 0; p10 = 0
        for r in rows:
            cs = r['cands']
            k = max(cs, key=lambda c: c[fn])['RRE']
            rre_sel.append(k); p5 += int(k < 5); p10 += int(k < 10)
        arr = np.array(rre_sel)
        fs[fn] = dict(RRE_mean=float(arr.mean()), RRE_med=float(np.median(arr)),
                      n_lt5=int(p5), n_lt10=int(p10),
                      rre_lt5_macro=float(np.mean([np.mean([int(r['cands'][max(range(len(r['cands'])), key=lambda j: r['cands'][j][fn])]['RRE'] < 5)
                                                             for r in rows if r['scene'] == sc]) for sc in sorted({r['scene'] for r in rows})])))
    # candidate-level Spearman corr features vs RRE (pooled ranks)
    corrs = {}
    for fn in feature_names:
        if not all(any(fn in c for c in r['cands']) for r in rows):
            continue
        x = [c[fn] for r in rows for c in r['cands']]
        y = [c['RRE'] for r in rows for c in r['cands']]
        corrs[fn] = float(spearmanr(x, y).correlation)
    # oracle min RRE over pool
    minr = np.array([r['min_RRE'] for r in rows])
    summary = dict(n=len(rows), n_scenes=len({r['scene'] for r in rows}),
                   oracle_min_RRE_mean=float(minr.mean()), oracle_min_RRE_med=float(np.median(minr)),
                   oracle_min_RRE_lt5_macro=float(np.mean([np.mean([r['min_RRE'] < 5 for r in rows if r['scene'] == sc]) for sc in sorted({r['scene'] for r in rows})])),
                   oracle_min_RRE_lt5_count=int((minr < 5).sum()),
                   oracle_min_RRE_lt10_count=int((minr < 10).sum()),
                   feature_select=fs, spearman_feature_vs_RRE=corrs)
    json.dump(dict(meta=dict(n=len(rows), note='offline GT RRE diagnostic only; no selection rule deployed'),
                   summary=summary, rows=rows), open(ROOT / a.out, 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
