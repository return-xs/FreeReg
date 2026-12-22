"""RRE-first coarse selection + translation-only local refinement diagnostic.

User architecture: TF-Global outputs a coarse pose that aligns source/target
structure as much as possible; translation bias is left to fine pose optimization.
This offline experiment (GT only for evaluation) tests on frozen candidate pools:
  1) pre-registered continuous, no-training, no-GT, no-threshold coarse selectors
     using fixed-field proxy normal/edge components and rotation-only normal kernel J(R);
  2) fixed-budget translation-only pattern refinement (rotation fixed) using the
     frozen FixedSourceViewObjective full score.

No new proposal search; fixed 56-pair manifest, full denominator; no tuning on data.
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.spatial.transform import Rotation as Rot
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, T_gt_s2t,
)
from experiments.freereg_swapview.fixed_field_proposal import build_fixed_source_data
from experiments.freereg_swapview.structural_prior_proposal import _sample_normal_units
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair

FINE_STEPS_TRANS = (0.10, 0.05, 0.025, 0.0125)   # m, frozen
FINE_ITERS = 2
FINE_TRANS_BOUND = 2.0
SELECTORS = ('rot_normal_term', 'rot_edge_normal', 'rot_dist_J')
POOLS = ('d4', 'struct', 'plus')
SCORE_CHUNK = 12
NORMAL_SAMPLES = 200
NORMAL_KAPPA = 10.0
NORMAL_SEED = 0


def T_to_x(T):
    T = np.asarray(T, float)
    return np.r_[Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def T_to_comps(T):
    return T_to_x(T)


def invalid_metrics():
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True, rmse=None)


def rotation_kernel_J(R, As, At, kappa=NORMAL_KAPPA):
    """Same squared-dot normal-distribution kernel as structural prior rotation term."""
    a = As @ np.asarray(R, float).T
    dot = a @ At.T
    return float(np.exp(kappa * (dot * dot - 1.0)).sum())


def batch_components(obj, Ts):
    X = np.asarray([T_to_x(T) for T in Ts], float)
    if len(X) == 0:
        return {}
    out = {k: [] for k in ('score', 'edge_term', 'depth_term', 'normal_term',
                           'normal_dot', 'depth_corr')}
    for st in range(0, len(X), SCORE_CHUNK):
        c = obj.components_x_batch(X[st:st + SCORE_CHUNK])
        for k in out:
            if k in c:
                out[k].append(np.asarray(c[k], float))
    res = {}
    for k, vals in out.items():
        if vals:
            res[k] = np.concatenate(vals, 0)
    return res


def score_xs(obj, X):
    X = np.asarray(X, float)
    vals = []
    for st in range(0, len(X), SCORE_CHUNK):
        vals.append(np.asarray(obj.score_x_batch(X[st:st + SCORE_CHUNK]), float))
    return np.concatenate(vals, 0) if vals else np.zeros(0)


def refine_translation_only(obj, T0, steps=FINE_STEPS_TRANS, iters=FINE_ITERS,
                            bound=FINE_TRANS_BOUND):
    """Fixed rotation; pattern search over translation only in T_s2t x params."""
    x = T_to_x(T0)
    x[3:6] = np.clip(x[3:6], -bound, bound)
    best = float(score_xs(obj, x[None])[0])
    n_eval = 1
    for st in steps:
        for _ in range(int(iters)):
            Xs = []
            for ax in range(3):
                for sgn in (1.0, -1.0):
                    xx = x.copy(); xx[3 + ax] += sgn * st
                    xx[3:6] = np.clip(xx[3:6], -bound, bound)
                    Xs.append(xx)
            Xs = np.asarray(Xs, float)
            ss = score_xs(obj, Xs)
            n_eval += len(Xs)
            bi = int(np.argmax(ss))
            if ss[bi] > best + 1e-12:
                best = float(ss[bi]); x = Xs[bi]
            else:
                break
    return obj.x_to_T(x[None])[0], float(best), int(n_eval)


def _macro(sel_summary):
    pass


def one(args):
    pid, row, d4_Ts, st_Ts, baseline_Ts, opt = args
    t0 = time.time()
    try:
        K = get_K('7scenes', row); pp = paths('7scenes', row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        Tgt_s2t = T_gt_s2t(row)
        Tgt_c2i = np.linalg.inv(Tgt_s2t)
        t_prep0 = time.time()
        obj, data = build_fixed_source_data(Ds, Q, K, K, H, W)
        prep_s = time.time() - t_prep0
        pools = {'d4': list(d4_Ts), 'struct': list(st_Ts),
                 'plus': list(d4_Ts) + list(st_Ts)}
        for nm in ('d4', 'struct', 'plus'):
            assert len(pools[nm]) > 0, (pid, nm)
        # one pass over unique T for components and rotation-only kernel
        all_T = []
        for nm in ('d4', 'struct', 'plus'):
            all_T.extend(pools[nm])
        # unique keys preserve list; cache by exact pose bytes
        uniq = {}; key_to_idx = {}
        for T in all_T:
            k = np.asarray(T, float).tobytes()
            if k not in key_to_idx:
                key_to_idx[k] = len(uniq); uniq[k] = np.asarray(T, float)
        uT = [uniq[k] for k in uniq]
        comps_u = batch_components(obj, uT)
        # rotation kernel samples exactly as structural prior (uniform, seed 0)
        fs = data['feat_s']; vc = fs['vc']
        Ns = fs['N'][vc].astype(float)
        Ns = Ns / np.maximum(np.linalg.norm(Ns, axis=1, keepdims=True), 1e-9)
        Nt = data['N_t'].astype(float)
        Nt = Nt / np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-9)
        rng = np.random.RandomState(NORMAL_SEED)
        As, _ = _sample_normal_units(Ns, NORMAL_SAMPLES, rng)
        At, _ = _sample_normal_units(Nt, NORMAL_SAMPLES, rng)
        J_u = np.array([rotation_kernel_J(np.asarray(T)[:3, :3], As, At) for T in uT])
        def idxof(T):
            return key_to_idx[np.asarray(T, float).tobytes()]

        def sel_score(T, sname):
            i = idxof(T)
            if sname == 'rot_normal_term':
                return float(comps_u['normal_term'][i])
            if sname == 'rot_edge_normal':
                return float(comps_u['edge_term'][i] + comps_u['normal_term'][i])
            if sname == 'rot_dist_J':
                return float(J_u[i])
            raise ValueError(sname)

        selections = {}  # variant -> dict(T, proxy_components, score etc)
        for pool in POOLS:
            Ts = pools[pool]
            for sname in SELECTORS:
                scores = np.array([sel_score(T, sname) for T in Ts], float)
                bi = int(np.argmax(scores))
                Tsel = Ts[bi]
                i = idxof(Tsel)
                comp_sel = {k: float(comps_u[k][i]) for k in comps_u}
                selections[f'{pool}:{sname}'] = dict(
                    T=Tsel, sel_score=float(scores[bi]),
                    comps=comp_sel, rot_J=float(J_u[i]),
                    pool=pool, selector=sname, pool_index=bi,
                    coarse_metrics=None, fine=None)
        # frozen evaluator baselines parsed from selection metadata in main:
        # baseline_specs maps variant name -> dict(pool, T)
        for bname, b in baseline_Ts.items():
            Tsel = b['T']; i = idxof(Tsel)
            rec = dict(
                T=Tsel, sel_score=float(comps_u['score'][i]),
                comps={k: float(comps_u[k][i]) for k in comps_u},
                rot_J=float(J_u[i]), pool=b['pool'], selector=bname,
                pool_index=None, coarse_metrics=None, coarse_error=None,
                fine=None)
            selections[bname] = rec

        # offline v2 metrics and translation-only fine refinement, isolated per variant
        for vname, rec in selections.items():
            try:
                rec['coarse_metrics'] = eval_ours_pair(rec['T'], Tgt_c2i, Q)
                rec['coarse_error'] = None
            except Exception:
                rec['coarse_metrics'] = invalid_metrics()
                rec['coarse_error'] = traceback.format_exc()
            # baselines for single pools are coarse-only (per review); plus baselines + all new selectors get fine
            is_baseline_single = vname in ('d4_d5', 'd4_f1', 'struct_d5', 'struct_f1')
            if is_baseline_single:
                rec['fine'] = None
                continue
            tf0 = time.time()
            Tf = None; scf = None; nev = 0; fine_ref_err = None
            try:
                Tf, scf, nev = refine_translation_only(obj, rec['T'])
            except Exception:
                fine_ref_err = traceback.format_exc()
            fine_met = invalid_metrics(); fine_met_err = None
            try:
                if Tf is not None:
                    fine_met = eval_ours_pair(Tf, Tgt_c2i, Q)
            except Exception:
                fine_met = invalid_metrics()
                fine_met_err = traceback.format_exc()
            rec['fine'] = dict(
                T=Tf, proxy_score_before=float(comps_u['score'][idxof(rec['T'])]),
                proxy_score_after=(None if scf is None else float(scf)),
                n_eval=int(nev), metrics=fine_met,
                sec=float(time.time() - tf0),
                error=fine_ref_err, metric_error=fine_met_err)
        return dict(pair_id=pid, scene=row['scene'], error=None,
                    prep_s=float(prep_s), sec=float(time.time() - t0),
                    selections=selections)
    except Exception:
        return dict(pair_id=pid, scene=row['scene'], error=traceback.format_exc(),
                    selections={}, sec=float(time.time() - t0))


def _metric_of(rec, key):
    if not isinstance(rec, dict):
        return None
    if key == 'fine':
        f = rec.get('fine')
        if not isinstance(f, dict):
            return None
        return f.get('metrics')
    return rec.get('coarse_metrics')


def _rr_vals(rows, vname, key):
    rr = []; bad = []; rre = []; rte = []; valid = []; rmse = []
    for r in rows:
        m = None
        if not r.get('error'):
            m = _metric_of(r.get('selections', {}).get(vname), key)
        if not m:
            rr.append(0); bad.append(True); rre.append(None); rte.append(None)
            valid.append(False); rmse.append(None); continue
        rr.append(int(m.get('RR', 0)))
        bad.append(bool(m.get('bad_pose', True)))
        ok = bool(m.get('pose_valid')) and m.get('RRE') is not None and m.get('RTE') is not None and np.isfinite(m['RRE']) and np.isfinite(m['RTE'])
        valid.append(ok)
        rre.append(float(m['RRE']) if ok else None)
        rte.append(float(m['RTE']) if ok else None)
        rmse.append(float(m['rmse']) if m.get('rmse') is not None and np.isfinite(m['rmse']) else None)
    return dict(RR=rr, bad=bad, RRE=rre, RTE=rte, valid=valid, rmse=rmse)


def summarize(rows, vname, key='coarse'):
    scenes = sorted({r['scene'] for r in rows})
    vals = _rr_vals(rows, vname, key)
    rr = vals['RR']; bad = vals['bad']; rre = vals['RRE']; rte = vals['RTE']; valid = vals['valid']
    rre5 = [int(x is not None and x < 5.0) for x in rre]
    rre10 = [int(x is not None and x < 10.0) for x in rre]
    def macro_ind(arr):
        return float(np.mean([np.mean([arr[i] for i, r in enumerate(rows) if r['scene'] == sc]) for sc in scenes]))
    def macro_cont(values):
        per = []
        for sc in scenes:
            v = [values[i] for i, r in enumerate(rows) if r['scene'] == sc and values[i] is not None]
            if v:
                per.append(float(np.mean(v)))
        return float(np.mean(per)) if per else None
    def macro_med(values):
        per = []
        for sc in scenes:
            v = [values[i] for i, r in enumerate(rows) if r['scene'] == sc and values[i] is not None]
            if v:
                per.append(float(np.median(v)))
        return float(np.mean(per)) if per else None
    return dict(n=len(rows), n_scenes=len(scenes), n_valid=int(sum(valid)),
                RR_macro=macro_ind(rr), bad_macro=macro_ind([int(x) for x in bad]),
                bad_total=int(sum(bad)),
                RRE_mean_macro=macro_cont(rre), RRE_med_macro=macro_med(rre),
                RRE_lt5_macro=macro_ind(rre5), RRE_lt10_macro=macro_ind(rre10),
                RRE_lt5_count=int(sum(rre5)), RRE_lt10_count=int(sum(rre10)),
                RTE_mean_macro=macro_cont(rte), RTE_med_macro=macro_med(rte),
                RR_count=int(sum(rr)))


def _subset_stats(rows, vname, subset_fn, label):
    idxs = [i for i, r in enumerate(rows) if subset_fn(r)]
    cvals = []; fvals = []
    for i in idxs:
        r = rows[i]
        rec = r.get('selections', {}).get(vname) if not r.get('error') else None
        cvals.append(_metric_of(rec, 'coarse') or invalid_metrics())
        fvals.append(_metric_of(rec, 'fine') or invalid_metrics())
    def rr(m): return int(m.get('RR', 0))
    def bad(m): return bool(m.get('bad_pose', True))
    rr_b = [rr(m) for m in cvals]; rr_a = [rr(m) for m in fvals]
    pv_c = [m.get('pose_valid') and m.get('RTE') is not None and np.isfinite(m.get('RTE')) and m.get('rmse') is not None and np.isfinite(m.get('rmse')) for m in cvals]
    pv_f = [m.get('pose_valid') and m.get('RTE') is not None and np.isfinite(m.get('RTE')) and m.get('rmse') is not None and np.isfinite(m.get('rmse')) for m in fvals]
    paired = [i for i in range(len(idxs)) if pv_c[i] and pv_f[i]]
    def mean(vals): return float(np.mean(vals)) if vals else None
    def med(vals): return float(np.median(vals)) if vals else None
    rte_b = [float(cvals[i]['RTE']) for i in paired]
    rte_a = [float(fvals[i]['RTE']) for i in paired]
    rmse_b = [float(cvals[i]['rmse']) for i in paired]
    rmse_a = [float(fvals[i]['rmse']) for i in paired]
    return dict(subset=label, n=len(idxs),
                RR_before_count=int(sum(rr_b)), RR_after_count=int(sum(rr_a)),
                RR_before_rate=float(np.mean(rr_b)) if rr_b else None,
                RR_after_rate=float(np.mean(rr_a)) if rr_a else None,
                conversions=int(sum(1 for b, a in zip(rr_b, rr_a) if b == 0 and a == 1)),
                losses=int(sum(1 for b, a in zip(rr_b, rr_a) if b == 1 and a == 0)),
                RTE_before_mean=mean(rte_b), RTE_after_mean=mean(rte_a),
                RTE_before_median=med(rte_b), RTE_after_median=med(rte_a),
                RMSE_before_mean=mean(rmse_b), RMSE_after_mean=mean(rmse_a),
                RMSE_before_median=med(rmse_b), RMSE_after_median=med(rmse_a),
                n_paired_pose_valid=len(paired),
                bad_before_count=int(sum(bad(m) for m in cvals)),
                bad_after_count=int(sum(bad(m) for m in fvals)),
                RR0_after_count=int(sum(1 for x in rr_a if x == 0)))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError('not JSON serializable: %r' % (type(o),))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--d4-candidates', required=True)
    ap.add_argument('--struct-candidates', required=True)
    ap.add_argument('--baseline-eval', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    man = load_manifest('7scenes')
    ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    if len(ids) != len(set(ids)):
        raise SystemExit('duplicate pair ids in pairs-file')
    d4 = {r['pair_id']: r for r in json.load(open(ROOT / a.d4_candidates))['rows']}
    st = {r['pair_id']: r for r in json.load(open(ROOT / a.struct_candidates))['rows']}
    ev = {r['pair_id']: r for r in json.load(open(ROOT / a.baseline_eval))['rows']}
    new_variants = [f'{p}:{s}' for p in POOLS for s in SELECTORS]
    baseline_specs = [
        ('d4_d5', 'd4', 'd4', 'd5'),
        ('d4_f1', 'd4', 'd4', 'f1_fixed'),
        ('struct_d5', 'struct', 'global', 'd5'),
        ('struct_f1', 'struct', 'global', 'f1_fixed'),
        ('plus_d5', 'plus', 'd4_plus_global', 'd5'),
        ('plus_f1', 'plus', 'd4_plus_global', 'f1_fixed'),
    ]
    required_variants = new_variants + [b[0] for b in baseline_specs]
    fine_enabled = new_variants + ['plus_d5', 'plus_f1']
    tasks = []
    for pid in ids:
        if pid not in man:
            raise SystemExit(f'unknown pair id in manifest: {pid}')
        row = man[pid]
        if d4[pid].get('error') or st[pid].get('error'):
            raise SystemExit(f'candidate error flag for {pid}')
        d4_c = d4[pid].get('candidates', [])
        st_c = st[pid].get('candidates', [])
        if len(d4_c) != 13 or len(st_c) != 13:
            raise SystemExit(f'candidate slot count != 13 for {pid}: {len(d4_c)}, {len(st_c)}')
        d4_Ts = [np.asarray(c['T'], float) for c in d4_c]
        st_Ts = [np.asarray(c['T'], float) for c in st_c]
        for label, cs, Ts in (('d4', d4_c, d4_Ts), ('struct', st_c, st_Ts)):
            for j, (c, T) in enumerate(zip(cs, Ts)):
                if T.shape != (4, 4) or not np.isfinite(T).all():
                    raise SystemExit(f'invalid T in {label} {pid} slot {j}')
                if np.any(np.abs(T[:3, 3]) > FINE_TRANS_BOUND + 1e-9):
                    raise SystemExit(f'candidate translation outside frozen box {pid} {label} slot {j}')
                if 'rank' not in c:
                    raise SystemExit(f'missing rank in {label} {pid} slot {j}')
        plus = d4_Ts + st_Ts
        plus_c = d4_c + st_c
        pool_info = {'d4': (d4_Ts, d4_c), 'struct': (st_Ts, st_c), 'plus': (plus, plus_c)}
        e = ev.get(pid, {})
        baseline = {}
        Tgt_c2i = np.linalg.inv(T_gt_s2t(row))
        Q = np.load(paths('7scenes', row)['target_cloud']).astype(np.float64)
        for bname, pool, eval_pool, sname in baseline_specs:
            s = e.get('selections', {}).get(eval_pool, {}).get(sname)
            if not s:
                raise SystemExit(f'missing baseline selection {bname} for {pid}')
            idx = s.get('index')
            if idx is None or int(idx) < 0:
                raise SystemExit(f'invalid baseline index {bname} {pid}: {idx}')
            idx = int(idx)
            Ts, cs = pool_info[pool]
            if idx >= len(Ts):
                raise SystemExit(f'baseline index out of range {bname} {pid}: {idx}')
            if pool == 'd4':
                expect_grp = 'd4'
            elif pool == 'struct':
                expect_grp = 'global'
            else:
                expect_grp = 'd4' if idx < len(d4_Ts) else 'global'
            if s.get('group') != expect_grp:
                raise SystemExit(f'baseline group mismatch {pid} {bname}: {s.get("group")} vs {expect_grp}')
            if s.get('src_rank') is None or int(s['src_rank']) != int(cs[idx]['rank']):
                raise SystemExit(f'baseline src_rank mismatch {pid} {bname}: {s.get("src_rank")} vs {cs[idx]["rank"]}')
            Tb = Ts[idx]
            mm = eval_ours_pair(Tb, Tgt_c2i, Q)
            sm = s['metrics']
            for key in ('RR', 'RRE', 'RTE', 'rmse'):
                if key in sm and sm[key] is not None:
                    if key == 'RR':
                        assert int(mm[key]) == int(sm[key]), (pid, bname, key, mm[key], sm[key])
                    else:
                        assert abs(float(mm[key]) - float(sm[key])) < 1e-6, (pid, bname, key, mm[key], sm[key])
            baseline[bname] = dict(pool=pool, T=Tb)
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
    summary = {}
    for v in required_variants:
        summary[v] = dict(coarse=summarize(rows, v, 'coarse'),
                          fine=(summarize(rows, v, 'fine') if v in fine_enabled else None))
    def pair_flag(vname, key, metric):
        vals = []
        for r in rows:
            m = None if r.get('error') else _metric_of(r.get('selections', {}).get(vname), key)
            if not m:
                vals.append(0); continue
            if metric == 'RRE_lt5':
                ok = bool(m.get('pose_valid')) and m.get('RRE') is not None and np.isfinite(m['RRE']) and m['RRE'] < 5.0
            elif metric == 'RRE_lt10':
                ok = bool(m.get('pose_valid')) and m.get('RRE') is not None and np.isfinite(m['RRE']) and m['RRE'] < 10.0
            else:
                ok = int(m.get('RR', 0)) == 1
            vals.append(int(bool(ok)))
        return vals
    comps = {}
    def add_comp(v, base, key, metric):
        a1 = pair_flag(v, key, metric); a0 = pair_flag(base, key, metric)
        w = sum(1 for x, y in zip(a1, a0) if x == 1 and y == 0)
        l = sum(1 for x, y in zip(a1, a0) if x == 0 and y == 1)
        p = float(stats.binomtest(w, w + l, 0.5).pvalue) if w + l > 0 else 1.0
        comps[f'{v}_vs_{base}_{key}_{metric}'] = dict(
            W=int(w), L=int(l), p_two_sided_exploratory=p,
            right_rate=float(np.mean(a1)), left_rate=float(np.mean(a0)), n=len(a1))
    for v in new_variants:
        pool_name = v.split(':')[0]
        bases = []
        for b in (f'{pool_name}_d5', f'{pool_name}_f1', 'plus_d5', 'plus_f1'):
            if b not in bases:
                bases.append(b)
        for base in bases:
            for metric in ('RRE_lt5', 'RRE_lt10', 'RR'):
                add_comp(v, base, 'coarse', metric)
        for base in ('plus_d5', 'plus_f1'):
            for metric in ('RRE_lt5', 'RRE_lt10', 'RR'):
                add_comp(v, base, 'fine', metric)
    fine_stats = {}
    fine_subsets = {}
    for v in fine_enabled:
        vals_c = _rr_vals(rows, v, 'coarse'); vals_f = _rr_vals(rows, v, 'fine')
        rr_c = vals_c['RR']; rr_f = vals_f['RR']
        rows_v = [(rr_c[i], rr_f[i]) for i in range(len(rows))]
        wins = sum(1 for c, f in rows_v if f == 1 and c == 0)
        losses = sum(1 for c, f in rows_v if c == 1 and f == 0)
        p_fc = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses > 0 else 1.0
        rre5_before = sum(int(x is not None and x < 5.0) for x in vals_c['RRE'])
        rre5_after = sum(int(x is not None and x < 5.0) for x in vals_f['RRE'])
        rre5_kept = sum(1 for c, f in zip(vals_c['RRE'], vals_f['RRE'])
                        if c is not None and f is not None and c < 5.0 and f < 5.0)
        evals = []; scored_imp = 0
        for r in rows:
            rec = None if r.get('error') else r.get('selections', {}).get(v)
            if not rec or not isinstance(rec.get('fine'), dict):
                continue
            evals.append(int(rec['fine'].get('n_eval', 0)))
            p_b = rec['fine'].get('proxy_score_before'); p_a = rec['fine'].get('proxy_score_after')
            if p_b is not None and p_a is not None and p_a > p_b + 1e-12:
                scored_imp += 1
        fine_stats[v] = dict(
            RR_wins=int(wins), RR_losses=int(losses),
            RR_fine_vs_coarse_p_two_sided_exploratory=p_fc,
            RRE_lt5_before=int(rre5_before), RRE_lt5_after=int(rre5_after),
            RRE_lt5_kept=int(rre5_kept),
            mean_evals=float(np.mean(evals)) if evals else 0.0,
            max_evals_fixed_bound=1 + len(FINE_STEPS_TRANS) * FINE_ITERS * 6,
            scored_improved=int(scored_imp))
        def subset_fn_factory(kind):
            def fn(r):
                if r.get('error'):
                    return kind == 'all'
                rec = r.get('selections', {}).get(v)
                m = _metric_of(rec, 'coarse')
                if kind == 'all':
                    return True
                if not m or not m.get('pose_valid') or m.get('RRE') is None or not np.isfinite(m['RRE']):
                    return False
                if kind == 'coarse_RRE_lt5':
                    return m['RRE'] < 5.0
                if kind == 'coarse_RRE_lt5_RR0':
                    return m['RRE'] < 5.0 and int(m.get('RR', 0)) == 0
                return False
            return fn
        fine_subsets[v] = [
            _subset_stats(rows, v, subset_fn_factory('all'), 'all_fixed_denominator'),
            _subset_stats(rows, v, subset_fn_factory('coarse_RRE_lt5'), 'coarse_RRE_lt5'),
            _subset_stats(rows, v, subset_fn_factory('coarse_RRE_lt5_RR0'), 'coarse_RRE_lt5_RR0'),
        ]
    # error accounting across variants/pairs
    coarse_err = 0; fine_ref_err = 0; fine_met_err = 0
    for r in rows:
        for rec in r.get('selections', {}).values():
            if rec.get('coarse_error') is not None:
                coarse_err += 1
            f = rec.get('fine')
            if isinstance(f, dict):
                if f.get('error') is not None:
                    fine_ref_err += 1
                if f.get('metric_error') is not None:
                    fine_met_err += 1
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(
        pairs_file=a.pairs_file, d4_candidates=a.d4_candidates,
        struct_candidates=a.struct_candidates, baseline_eval=a.baseline_eval,
        n=len(rows), n_unique_ids=len(set(ids)),
        infra_errors=len(errors), coarse_variant_errors=coarse_err,
        fine_refine_errors=fine_ref_err, fine_metric_errors=fine_met_err,
        selectors=list(SELECTORS), pools=list(POOLS),
        baseline_specs=[list(x) for x in baseline_specs],
        fine_steps_trans=list(FINE_STEPS_TRANS), fine_iters=FINE_ITERS,
        fine_trans_bound=FINE_TRANS_BOUND,
        fine_budget_note='fixed upper bound 1+4*2*6=49 proxy evals per start; actual can be lower',
        normal_samples=NORMAL_SAMPLES, normal_kappa=NORMAL_KAPPA, normal_seed=NORMAL_SEED,
        note='offline pilot: GT only in eval_ours_pair; no GT in components/selection/refine; full fixed denominator; no per-dataset thresholds; exploratory p-values unadjusted'),
        summary=summary, comparisons=comps, fine_stats=fine_stats,
        fine_subsets=fine_subsets, rows=rows), open(outp, 'w'), indent=1, default=_json_default)
    print(json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                           for kk, vv in summary[k]['coarse'].items() if kk in
                           ('RR_macro', 'bad_total', 'RRE_mean_macro', 'RRE_med_macro',
                            'RRE_lt5_macro', 'RRE_lt10_macro', 'RRE_lt5_count', 'RTE_mean_macro')}
                        for k in required_variants}, indent=1))
    print('saved', outp)
    if errors:
        print('ERRORS', len(errors), errors[0].get('pair_id'))


if __name__ == '__main__':
    main()
