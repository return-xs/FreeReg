"""RRE-only coarse selection experiment on frozen D4+Structural candidate pool.

TF-Global coarse stage goal: pick low-RRE coarse pose; translation refinement is
out of scope. Two pre-registered continuous no-training/no-GT/no-threshold pure
rotation scores:
  rot_nn_normal : symmetric soft nearest-neighbour normal alignment on fixed
                  200/side uniform samples, kappa=10.
  rot_corr_max  : max over t in [-2,2]^3 of the frozen normal-conditioned 3D
                  structural density cross-correlation for candidate rotation R.
GT RRE/RTE/RR used only offline in eval_ours_pair; fixed dev56 denominator.
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
from scipy import stats
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K, T_gt_s2t
from experiments.freereg_swapview.fixed_field_proposal import build_fixed_source_data
from experiments.freereg_swapview.structural_prior_proposal import (
    _sample_normal_units, correlation_peaks, CORR_TRANS_BOUND,
)
from experiments.freereg_swapview.eval_rre_coarse_fine import (
    T_to_x, FINE_TRANS_BOUND, _json_default, _metric_of,
)
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair

NORMAL_SAMPLES = 200
NORMAL_KAPPA = 10.0
NORMAL_SEED = 0
NEW_SELECTORS = ('rot_nn_normal', 'rot_corr_max')


def invalid_metrics():
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True, rmse=None)


def normal_samples(data):
    fs = data['feat_s']; vc = fs['vc']
    Ns = fs['N'][vc].astype(float)
    Ns = Ns / np.maximum(np.linalg.norm(Ns, axis=1, keepdims=True), 1e-9)
    Nt = data['N_t'].astype(float)
    Nt = Nt / np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-9)
    rng = np.random.RandomState(NORMAL_SEED)
    As, _ = _sample_normal_units(Ns, NORMAL_SAMPLES, rng)
    At, _ = _sample_normal_units(Nt, NORMAL_SAMPLES, rng)
    return As, At


def nn_normal_score(R, As, At, kappa=NORMAL_KAPPA):
    dot = (As @ np.asarray(R, float).T) @ At.T
    K = np.exp(kappa * (dot * dot - 1.0))
    return float(0.5 * (K.max(axis=1).mean() + K.max(axis=0).mean()))


def corr_max_score(R, data):
    fs = data['feat_s']; vc = fs['vc']
    Xs = fs['X'][vc].astype(float)
    ns_raw = fs['N'][vc].astype(float)
    Ns = ns_raw / np.maximum(np.linalg.norm(ns_raw, axis=1, keepdims=True), 1e-9)
    ws = data['E_s'][vc].astype(float)
    wsn = ws / max(float(ws.sum()), 1e-12) if ws.sum() > 1e-12 else np.ones(len(ws)) / max(len(ws), 1)
    Xt = data['X_t'].astype(float); Nt_raw = data['N_t'].astype(float)
    Nt = Nt_raw / np.maximum(np.linalg.norm(Nt_raw, axis=1, keepdims=True), 1e-9)
    wt = data['w_t'].astype(float)
    wtn = wt / max(float(wt.sum()), 1e-12) if wt.sum() > 1e-12 else np.ones(len(wt)) / max(len(wt), 1)
    vals, _ = correlation_peaks(np.asarray(R, float), Xs, wsn, Ns, Xt, wtn, Nt,
                                n_peaks=1, trans_bound=CORR_TRANS_BOUND)
    return float(vals[0]) if len(vals) else float('-inf')


def one(args):
    pid, row, d4_Ts, st_Ts, baseline_Ts, opt = args
    t0 = time.time()
    try:
        K = get_K('7scenes', row); pp = paths('7scenes', row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        Tgt_c2i = np.linalg.inv(T_gt_s2t(row))
        obj, data = build_fixed_source_data(Ds, Q, K, K, H, W)
        Ts = list(d4_Ts) + list(st_Ts)
        As, At = normal_samples(data)
        t_sc0 = time.time()
        scores = {s: np.zeros(len(Ts), float) for s in NEW_SELECTORS}
        for i, T in enumerate(Ts):
            R = np.asarray(T, float)[:3, :3]
            try:
                scores['rot_nn_normal'][i] = nn_normal_score(R, As, At)
            except Exception:
                scores['rot_nn_normal'][i] = -np.inf
            try:
                scores['rot_corr_max'][i] = corr_max_score(R, data)
            except Exception:
                scores['rot_corr_max'][i] = -np.inf
        score_s = time.time() - t_sc0
        selections = {}
        for sn in NEW_SELECTORS:
            sc = scores[sn]
            if not np.isfinite(sc).any():
                selections[sn] = dict(T=None, sel_score=None, pool_index=None,
                                      coarse_metrics=invalid_metrics(),
                                      coarse_error='all scores non-finite')
                continue
            bi = int(np.argmax(sc))
            rec = dict(T=Ts[bi], sel_score=float(sc[bi]), pool_index=bi,
                       coarse_metrics=None, coarse_error=None)
            try:
                rec['coarse_metrics'] = eval_ours_pair(Ts[bi], Tgt_c2i, Q)
            except Exception:
                rec['coarse_metrics'] = invalid_metrics()
                rec['coarse_error'] = traceback.format_exc()
            selections[sn] = rec
        for bname, b in baseline_Ts.items():
            rec = dict(T=b['T'], sel_score=None, pool_index=None,
                       coarse_metrics=None, coarse_error=None)
            try:
                rec['coarse_metrics'] = eval_ours_pair(b['T'], Tgt_c2i, Q)
            except Exception:
                rec['coarse_metrics'] = invalid_metrics()
                rec['coarse_error'] = traceback.format_exc()
            selections[bname] = rec
        return dict(pair_id=pid, scene=row['scene'], error=None, sec=float(time.time() - t0),
                    score_s=float(score_s), selections=selections)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    selections={}, sec=float(time.time() - t0))


def _vals(rows, vname):
    out = dict(RR=[], bad=[], RRE=[], RTE=[], valid=[])
    for r in rows:
        rec = None if r.get('error') else r.get('selections', {}).get(vname)
        m = _metric_of(rec, 'coarse') if rec else None
        if not m:
            out['RR'].append(0); out['bad'].append(True); out['RRE'].append(None)
            out['RTE'].append(None); out['valid'].append(False); continue
        out['RR'].append(int(m.get('RR', 0)))
        out['bad'].append(bool(m.get('bad_pose', True)))
        ok = bool(m.get('pose_valid')) and m.get('RRE') is not None and m.get('RTE') is not None and np.isfinite(m['RRE']) and np.isfinite(m['RTE'])
        out['valid'].append(ok)
        out['RRE'].append(float(m['RRE']) if ok else None)
        out['RTE'].append(float(m['RTE']) if ok else None)
    return out


def summarize(rows, vname):
    scenes = sorted({r['scene'] for r in rows})
    v = _vals(rows, vname)
    rr = v['RR']; bad = v['bad']; rre = v['RRE']; rte = v['RTE']
    rre5 = [int(x is not None and x < 5.0) for x in rre]
    rre10 = [int(x is not None and x < 10.0) for x in rre]
    def macro(arr):
        return float(np.mean([np.mean([arr[i] for i, r in enumerate(rows) if r['scene'] == sc]) for sc in scenes]))
    def cont(vals, fn):
        per = []
        for sc in scenes:
            z = [vals[i] for i, r in enumerate(rows) if r['scene'] == sc and vals[i] is not None]
            if z: per.append(float(fn(z)))
        return float(np.mean(per)) if per else None
    return dict(n=len(rows), n_scenes=len(scenes), n_valid=int(sum(v['valid'])),
                RR_macro=macro(rr), bad_total=int(sum(bad)), bad_macro=macro([int(x) for x in bad]),
                RRE_mean_macro=cont(rre, np.mean), RRE_med_macro=cont(rre, np.median),
                RRE_lt5_macro=macro(rre5), RRE_lt10_macro=macro(rre10),
                RRE_lt5_count=int(sum(rre5)), RRE_lt10_count=int(sum(rre10)),
                RTE_mean_macro=cont(rte, np.mean), RTE_med_macro=cont(rte, np.median))


def metrics_by_pid(rows, vname):
    out = {}
    for r in rows:
        m = None if r.get('error') else _metric_of(r.get('selections', {}).get(vname), 'coarse')
        out[r['pair_id']] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--d4-candidates', required=True)
    ap.add_argument('--struct-candidates', required=True)
    ap.add_argument('--baseline-eval', required=True)
    ap.add_argument('--reference-json', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    man = load_manifest('7scenes')
    ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    if len(ids) != len(set(ids)):
        raise SystemExit('duplicate pair ids')
    d4 = {r['pair_id']: r for r in json.load(open(ROOT / a.d4_candidates))['rows']}
    st = {r['pair_id']: r for r in json.load(open(ROOT / a.struct_candidates))['rows']}
    ev = {r['pair_id']: r for r in json.load(open(ROOT / a.baseline_eval))['rows']}
    baseline_specs = [('plus_d5', 'd5'), ('plus_f1', 'f1_fixed')]
    tasks = []
    for pid in ids:
        if pid not in man:
            raise SystemExit('unknown pid ' + pid)
        row = man[pid]
        d4c = d4[pid].get('candidates', []); stc = st[pid].get('candidates', [])
        if len(d4c) != 13 or len(stc) != 13:
            raise SystemExit(f'candidate slots != 13 for {pid}')
        d4_Ts = [np.asarray(c['T'], float) for c in d4c]
        st_Ts = [np.asarray(c['T'], float) for c in stc]
        plus_Ts = d4_Ts + st_Ts; plus_c = d4c + stc
        for j, (c, T) in enumerate(zip(plus_c, plus_Ts)):
            if T.shape != (4, 4) or not np.isfinite(T).all():
                raise SystemExit(f'invalid T {pid} {j}')
            if np.any(np.abs(T[:3, 3]) > CORR_TRANS_BOUND + 1e-9):
                raise SystemExit(f'candidate t outside frozen box {pid} {j}')
            if 'rank' not in c:
                raise SystemExit(f'missing candidate rank {pid} {j}')
        e = ev.get(pid, {})
        Tgt_c2i = np.linalg.inv(T_gt_s2t(row))
        Q = np.load(paths('7scenes', row)['target_cloud']).astype(np.float64)
        baseline = {}
        for bname, sname in baseline_specs:
            s = e.get('selections', {}).get('d4_plus_global', {}).get(sname)
            if not s:
                raise SystemExit(f'missing baseline {bname} {pid}')
            idx = s.get('index')
            if idx is None or int(idx) < 0 or int(idx) >= len(plus_Ts):
                raise SystemExit(f'bad baseline index {bname} {pid}: {idx}')
            idx = int(idx)
            expect_grp = 'd4' if idx < len(d4_Ts) else 'global'
            if s.get('group') != expect_grp:
                raise SystemExit(f'baseline group mismatch {pid} {bname}')
            if s.get('src_rank') is None or int(s['src_rank']) != int(plus_c[idx]['rank']):
                raise SystemExit(f'baseline src_rank mismatch {pid} {bname}')
            Tb = plus_Ts[idx]
            mm = eval_ours_pair(Tb, Tgt_c2i, Q); sm = s['metrics']
            for key in ('RR', 'RRE', 'RTE', 'rmse'):
                if key in sm and sm[key] is not None:
                    if key == 'RR':
                        assert int(mm[key]) == int(sm[key]), (pid, bname, key)
                    else:
                        assert abs(float(mm[key]) - float(sm[key])) < 1e-6, (pid, bname, key)
            baseline[bname] = dict(T=Tb)
        tasks.append((pid, row, d4_Ts, st_Ts, baseline, {}))

    rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, max(len(tasks), 1))) as pool:
        for rec in pool.imap_unordered(one, tasks):
            rows.append(rec)
            if len(rows) % 4 == 0 or len(rows) == len(tasks):
                print(len(rows), '/', len(tasks), 'err', sum(r.get('error') is not None for r in rows),
                      'last', rec['pair_id'], 'sec', round(rec.get('sec', 0), 2), flush=True)
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    errors = [r for r in rows if r.get('error')]
    # optional previous selector metrics as reference variants
    ref_variants = []
    if a.reference_json:
        rj = {r['pair_id']: r for r in json.load(open(ROOT / a.reference_json))['rows']}
        ref_specs = [('ref_plus_rot_edge_normal', 'plus:rot_edge_normal'),
                     ('ref_d4_rot_dist_J', 'd4:rot_dist_J')]
        for r in rows:
            old = rj.get(r['pair_id'], {}).get('selections', {})
            for newname, oldname in ref_specs:
                rec = old.get(oldname)
                if rec and 'coarse_metrics' in rec:
                    r.setdefault('selections', {})[newname] = dict(
                        T=None, sel_score=None, pool_index=None,
                        coarse_metrics=rec['coarse_metrics'], coarse_error=None)
        ref_variants = [x[0] for x in ref_specs]
    all_variants = ['plus_d5', 'plus_f1'] + list(NEW_SELECTORS) + ref_variants
    summary = {v: summarize(rows, v) for v in all_variants}

    # fixed high-RRE set defined by plus_f1 selected RRE>=5 (valid pose)
    m_f1 = metrics_by_pid(rows, 'plus_f1')
    high_ids = [r['pair_id'] for r in rows
                if m_f1.get(r['pair_id']) and m_f1[r['pair_id']].get('pose_valid')
                and m_f1[r['pair_id']].get('RRE') is not None
                and m_f1[r['pair_id']]['RRE'] >= 5.0]
    high_rre = dict(n_high=int(len(high_ids)), pair_ids=high_ids, variants={})
    for v in all_variants:
        mv = metrics_by_pid(rows, v)
        r5 = r10 = valid_n = 0; before = []; after = []
        for pid in high_ids:
            m = mv.get(pid)
            if m and m.get('pose_valid') and m.get('RRE') is not None and np.isfinite(m['RRE']):
                valid_n += 1; r5 += int(m['RRE'] < 5.0); r10 += int(m['RRE'] < 10.0); after.append(float(m['RRE']))
            before.append(float(m_f1[pid]['RRE']))
        high_rre['variants'][v] = dict(
            n_high=int(len(high_ids)), n_valid=int(valid_n),
            rescued_lt5_count=int(r5), rescued_lt10_count=int(r10),
            rescued_lt5_frac=float(r5 / len(high_ids)) if high_ids else None,
            RRE_before_mean=float(np.mean(before)) if before else None,
            RRE_after_mean=float(np.mean(after)) if after else None,
            RRE_after_median=float(np.median(after)) if after else None)

    # paired comparisons for new selectors vs baselines (RRE<5, RRE<10; RR secondary)
    comps = {}
    def flags(v, metric):
        mv = metrics_by_pid(rows, v); out = []
        for r in rows:
            m = mv.get(r['pair_id'])
            if not m or not m.get('pose_valid') or m.get('RRE') is None or not np.isfinite(m['RRE']):
                out.append(0); continue
            if metric == 'RRE_lt5': out.append(int(m['RRE'] < 5.0))
            elif metric == 'RRE_lt10': out.append(int(m['RRE'] < 10.0))
            else: out.append(int(m.get('RR', 0)) == 1)
        return out
    for v in list(NEW_SELECTORS) + ref_variants:
        for base in ('plus_d5', 'plus_f1'):
            for metric in ('RRE_lt5', 'RRE_lt10', 'RR'):
                a1 = flags(v, metric); a0 = flags(base, metric)
                w = sum(1 for x, y in zip(a1, a0) if x == 1 and y == 0)
                l = sum(1 for x, y in zip(a1, a0) if x == 0 and y == 1)
                p = float(stats.binomtest(w, w + l, 0.5).pvalue) if w + l > 0 else 1.0
                comps[f'{v}_vs_{base}_{metric}'] = dict(
                    W=int(w), L=int(l), p_two_sided_exploratory=p,
                    right_rate=float(np.mean(a1)), left_rate=float(np.mean(a0)), n=len(a1))
    # error counts
    ce = sum(1 for r in rows for rec in r.get('selections', {}).values() if rec.get('coarse_error') is not None)
    meta = dict(
        pairs_file=a.pairs_file, d4_candidates=a.d4_candidates,
        struct_candidates=a.struct_candidates, baseline_eval=a.baseline_eval,
        reference_json=a.reference_json, n=len(rows), n_unique_ids=len(set(ids)),
        infra_errors=len(errors), variant_errors=int(ce),
        new_selectors=list(NEW_SELECTORS), reference_variants=ref_variants,
        normal_samples=NORMAL_SAMPLES, normal_kappa=NORMAL_KAPPA, normal_seed=NORMAL_SEED,
        corr_params=dict(h=0.10, sigma=0.8, normal_w=2, trans_bound=CORR_TRANS_BOUND,
                         note='reuses frozen correlation_peaks n_peaks=1; pure rotation after max over t'),
        note='RRE-only coarse selection experiment; GT only offline eval_ours_pair; no translation refinement; no training; fixed 56 denominator; p exploratory unadjusted')
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=meta, summary=summary, high_rre=high_rre,
                   comparisons=comps, rows=rows), open(outp, 'w'), indent=1, default=_json_default)
    print(json.dumps(summary, indent=1))
    print('HIGH_RRE', json.dumps(high_rre, indent=1))
    print('saved', outp)
    if errors:
        print('ERRORS', len(errors), errors[0].get('pair_id'))


if __name__ == '__main__':
    main()
