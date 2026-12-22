"""RRE-only coarse selection via rotation-candidate consensus (dev56 frozen pool).

Motivation: TF-Global coarse stage should reduce RRE; translation is left to later
fine pose optimization. Candidate pool is frozen (D4 13 + Structural v2 13 = 26).
Each candidate rotation R is scored by a fixed continuous Gaussian kernel density
over pairwise SO(3) rotation angles among the 26 candidates (sigma=10 deg).
No training, no GT in selection, no thresholds, no translation refinement.

Validation per review: baseline metrics and fixed high-RRE set are validated
before scoring; new-selector/GT-eval errors are isolated; non-finite scores are
never selectable; input ID/slot/index/group/src_rank/valid_T assertions enforced.
"""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import stats
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K, T_gt_s2t
from experiments.freereg_swapview.fixed_field_proposal import build_fixed_source_data
from experiments.freereg_swapview.structural_prior_proposal import CORR_TRANS_BOUND
from experiments.freereg_swapview.eval_rre_coarse_fine import _json_default
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T

CLUSTER_SIGMA_DEG = 10.0   # fixed scale, not a classification threshold
NEW_SELECTOR = 'rot_cluster10'


def invalid_metrics():
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True, rmse=None)


def metric_problem(m):
    """Return None if metric dict is structurally complete and finite; else error string."""
    if not isinstance(m, dict):
        return 'metric is not dict'
    need = ('RR', 'pose_valid', 'bad_pose', 'RRE', 'RTE', 'rmse')
    miss = [k for k in need if k not in m]
    if miss:
        return 'missing keys: ' + str(miss)
    rr = m['RR']
    if isinstance(rr, bool) or not isinstance(rr, (int, np.integer)) or int(rr) not in (0, 1):
        return 'invalid RR: %r' % (rr,)
    pv = m['pose_valid']; bp = m['bad_pose']
    if not isinstance(pv, (bool, np.bool_)) or not isinstance(bp, (bool, np.bool_)):
        return 'pose_valid/bad_pose not bool'
    if bool(pv):
        for k in ('RRE', 'RTE', 'rmse'):
            v = m[k]
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(float(v)):
                return f'non-finite/invalid {k}: {v!r}'
    else:
        for k in ('RRE', 'RTE', 'rmse'):
            if m[k] is not None:
                return f'invalid non-valid pose {k}: {m[k]!r}'
        if int(rr) != 0 or not bool(bp):
            return 'invalid-pose must have RR=0/bad=True'
    return None


def metrics_equal(a, b, tol=1e-6):
    """Compare two validated metric dicts; returns error or None."""
    for key in ('RR', 'pose_valid', 'bad_pose'):
        if bool(a[key]) != bool(b[key]):
            return f'{key} mismatch {a[key]!r} vs {b[key]!r}'
    if bool(a['pose_valid']):
        for key in ('RRE', 'RTE', 'rmse'):
            if abs(float(a[key]) - float(b[key])) > tol:
                return f'{key} mismatch {a[key]!r} vs {b[key]!r}'
    return None


def load_rows_unique(path, name):
    d = json.load(open(ROOT / path))
    rows = d['rows']
    ids = [r['pair_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f'duplicate pair_id in {name}')
    return {r['pair_id']: r for r in rows}


def rotation_cluster_scores(Ts, sigma_deg=CLUSTER_SIGMA_DEG):
    R = np.stack([np.asarray(T, float)[:3, :3] for T in Ts], 0)
    # trace(R_a^T R_b) = sum_{i,j} R_a[i,j] R_b[i,j]
    tr = np.einsum('aij,bij->ab', R, R)
    ang = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    K = np.exp(-0.5 * (ang / float(sigma_deg)) ** 2)
    return K.sum(axis=1), ang


def one(args):
    pid, row, d4_Ts, st_Ts, d4_ranks, st_ranks, opt = args
    t0 = time.time()
    out = dict(pair_id=pid, scene=row['scene'], error=None, sec=None,
               selection=None, score_s=None, candidate_errors=[], n_valid_scores=0,
               candidate_scores=[], candidate_finite=[], candidate_sources=[],
               candidate_ranks=[])
    try:
        # selection is rotation-only; no GT / depth read
        Ts = list(d4_Ts) + list(st_Ts)
        ranks = list(d4_ranks) + list(st_ranks)
        sources = ['d4'] * len(d4_Ts) + ['struct'] * len(st_Ts)
        out['candidate_sources'] = sources
        out['candidate_ranks'] = [int(x) for x in ranks]
        t_s = time.time()
        score, ang = rotation_cluster_scores(Ts, CLUSTER_SIGMA_DEG)
        out['score_s'] = float(time.time() - t_s)
        finite = np.isfinite(score)
        out['candidate_scores'] = [float(x) for x in score]
        out['candidate_finite'] = [bool(x) for x in finite]
        out['n_valid_scores'] = int(finite.sum())
        out['candidate_errors'] = [
            dict(slot=int(j), source=sources[j], rank=int(ranks[j]), error='non-finite score')
            for j in range(len(score)) if not bool(finite[j])]
        if not finite.any():
            out['error'] = 'no finite candidate rotation score; error_slots=%r' % [e['slot'] for e in out['candidate_errors']]
            out['sec'] = float(time.time() - t0)
            return out
        masked = np.where(finite, score, -np.inf)
        bi = int(np.argmax(masked))
        if not np.isfinite(masked[bi]):
            out['error'] = 'top1score not finite'
            out['sec'] = float(time.time() - t0)
            return out
        out['selection'] = dict(T=np.asarray(Ts[bi], float), pool_index=bi,
                                sel_score=float(score[bi]), finite=bool(finite[bi]),
                                coarse_metrics=None, coarse_error=None)
        # GT evaluation is isolated from selection; failure never loses selected T
        try:
            K = get_K('7scenes', row); pp = paths('7scenes', row)
            Q = np.load(pp['target_cloud']).astype(np.float64)
            Tgt_c2i = np.linalg.inv(T_gt_s2t(row))
            mm = eval_ours_pair(Ts[bi], Tgt_c2i, Q)
            prob = metric_problem(mm)
            if prob is not None:
                raise ValueError('invalid fresh metric: ' + prob)
            out['selection']['coarse_metrics'] = mm
        except Exception:
            out['selection']['coarse_metrics'] = invalid_metrics()
            out['selection']['coarse_error'] = traceback.format_exc()
        out['sec'] = float(time.time() - t0)
        return out
    except Exception:
        out['error'] = traceback.format_exc()
        out['sec'] = float(time.time() - t0)
        return out


def summarize_metric_map(ids, scenes, mmap):
    rows = []
    for pid in ids:
        m = mmap.get(pid)
        if not m:
            rows.append(dict(scene=scenes[pid], RR=0, bad=True, valid=False,
                             RRE=None, RTE=None)); continue
        ok = bool(m.get('pose_valid')) and m.get('RRE') is not None and m.get('RTE') is not None and np.isfinite(m['RRE']) and np.isfinite(m['RTE'])
        rows.append(dict(scene=scenes[pid], RR=int(m.get('RR', 0)),
                         bad=bool(m.get('bad_pose', True)), valid=ok,
                         RRE=float(m['RRE']) if ok else None,
                         RTE=float(m['RTE']) if ok else None))
    sc_list = sorted(set(scenes[pid] for pid in ids))
    def macro_bool(keyfn):
        vals = []
        for sc in sc_list:
            sub = [r for r in rows if r['scene'] == sc]
            vals.append(float(np.mean([keyfn(r) for r in sub])))
        return float(np.mean(vals)) if vals else None
    def cont(vals, fn, valid_key='RRE'):
        per = []; nsc = 0
        for sc in sc_list:
            z = [r[valid_key] for r in rows if r['scene'] == sc and r[valid_key] is not None]
            if z:
                per.append(float(fn(z))); nsc += 1
        return (float(np.mean(per)) if per else None), int(nsc)
    rre_mean, rre_mean_nsc = cont(rows, np.mean)
    rre_med, rre_med_nsc = cont(rows, np.median)
    rte_mean, rte_mean_nsc = cont(rows, np.mean, 'RTE')
    rte_med, rte_med_nsc = cont(rows, np.median, 'RTE')
    return dict(n=len(ids), n_scenes=len(sc_list), n_valid=int(sum(r['valid'] for r in rows)),
                valid_counts_by_scene={sc: int(sum(1 for r in rows if r['scene'] == sc and r['valid'])) for sc in sc_list},
                RR_macro=macro_bool(lambda r: r['RR']),
                bad_macro=macro_bool(lambda r: int(r['bad'])),
                bad_total=int(sum(r['bad'] for r in rows)),
                RRE_mean_macro=rre_mean, RRE_mean_scenes_used=rre_mean_nsc,
                RRE_med_macro=rre_med, RRE_med_scenes_used=rre_med_nsc,
                RTE_mean_macro=rte_mean, RTE_mean_scenes_used=rte_mean_nsc,
                RTE_med_macro=rte_med, RTE_med_scenes_used=rte_med_nsc,
                RRE_lt5_macro=macro_bool(lambda r: int(r['RRE'] is not None and r['RRE'] < 5.0)),
                RRE_lt10_macro=macro_bool(lambda r: int(r['RRE'] is not None and r['RRE'] < 10.0)),
                RRE_lt5_count=int(sum(1 for r in rows if r['RRE'] is not None and r['RRE'] < 5.0)),
                RRE_lt10_count=int(sum(1 for r in rows if r['RRE'] is not None and r['RRE'] < 10.0)))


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
    pf = json.load(open(ROOT / a.pairs_file))['pairs']
    ids = [r['pair_id'] for r in pf]
    if len(ids) != 56 or len(set(ids)) != 56:
        raise SystemExit('dev56 frozen pairs-file must have 56 unique ids')
    missing_man = [p for p in ids if p not in man]
    if missing_man:
        raise SystemExit('unknown manifest ids: ' + str(missing_man[:5]))
    scenes = {p: man[p]['scene'] for p in ids}
    cnt_sc = Counter(scenes.values())
    if len(cnt_sc) != 7 or set(cnt_sc.values()) != {8}:
        raise SystemExit('frozen dev56 must be 7 scenes x 8 pairs: ' + str(cnt_sc))
    d4 = load_rows_unique(a.d4_candidates, 'd4 candidates')
    st = load_rows_unique(a.struct_candidates, 'struct candidates')
    ev = load_rows_unique(a.baseline_eval, 'baseline eval')
    ref_rows = load_rows_unique(a.reference_json, 'reference json') if a.reference_json else None
    check_maps = [('d4', d4), ('struct', st), ('eval', ev)]
    if ref_rows is not None:
        check_maps.append(('ref', ref_rows))
    for nm, mp_ in check_maps:
        if set(mp_.keys()) != set(ids):
            raise SystemExit(f'{nm} id set does not equal frozen dev56 ids')

    # Validate all inputs + baselines before any scoring; baseline metrics are
    # stored/validated independently and later never overwritten by new errors.
    baseline_metrics = {'plus_d5': {}, 'plus_f1': {}}
    ref_specs = ([('ref_plus_rot_edge_normal', 'plus:rot_edge_normal'),
                  ('ref_d4_rot_dist_J', 'd4:rot_dist_J')] if ref_rows is not None else [])
    ref_metrics = {v: {} for v, _ in ref_specs}
    tasks = []
    baseline_specs = [('plus_d5', 'd5'), ('plus_f1', 'f1_fixed')]
    dup_stats = []
    for pid in ids:
        row = man[pid]
        d4c = d4[pid].get('candidates'); stc = st[pid].get('candidates')
        if not isinstance(d4c, list) or not isinstance(stc, list) or len(d4c) != 13 or len(stc) != 13:
            raise SystemExit(f'candidate slot count != 13 for {pid}')
        d4_Ts = [np.asarray(c['T'], float) for c in d4c]
        st_Ts = [np.asarray(c['T'], float) for c in stc]
        plus_Ts = d4_Ts + st_Ts; plus_c = d4c + stc
        for j, (c, T) in enumerate(zip(plus_c, plus_Ts)):
            if not valid_T(T):
                raise SystemExit(f'invalid candidate T {pid} slot {j}')
            if np.any(np.abs(T[:3, 3]) > CORR_TRANS_BOUND + 1e-9):
                raise SystemExit(f'candidate t outside box {pid} slot {j}')
            rk = c.get('rank')
            if isinstance(rk, bool) or not isinstance(rk, (int, np.integer)) or int(rk) < 0:
                raise SystemExit(f'invalid candidate rank {pid} slot {j}: {rk!r}')
        e = ev[pid]
        Tgt_c2i = np.linalg.inv(T_gt_s2t(row))
        Q = np.load(paths('7scenes', row)['target_cloud']).astype(np.float64)
        for bname, sname in baseline_specs:
            s = e.get('selections', {}).get('d4_plus_global', {}).get(sname)
            if not isinstance(s, dict):
                raise SystemExit(f'missing baseline {bname} {pid}')
            idx = s.get('index')
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) or not (0 <= int(idx) < 26):
                raise SystemExit(f'invalid baseline index {bname} {pid}: {idx!r}')
            idx = int(idx)
            expect_grp = 'd4' if idx < 13 else 'global'
            if s.get('group') != expect_grp:
                raise SystemExit(f'group mismatch {pid} {bname}')
            sr = s.get('src_rank')
            if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or int(sr) != int(plus_c[idx]['rank']):
                raise SystemExit(f'src_rank mismatch {pid} {bname}')
            sm = s.get('metrics')
            prob = metric_problem(sm)
            if prob is not None:
                raise SystemExit(f'invalid baseline metrics {pid} {bname}: {prob}')
            mm = eval_ours_pair(plus_Ts[idx], Tgt_c2i, Q)
            prob2 = metric_problem(mm)
            if prob2 is not None:
                raise SystemExit(f'invalid recomputed baseline metric {pid} {bname}: {prob2}')
            eq = metrics_equal(mm, sm)
            if eq is not None:
                raise SystemExit(f'baseline metric mismatch {pid} {bname}: {eq}')
            baseline_metrics[bname][pid] = dict(sm)
        ro = ref_rows[pid].get('selections', {}) if ref_rows is not None else {}
        for v, oldname in ref_specs:
            rec = ro.get(oldname)
            if not isinstance(rec, dict):
                raise SystemExit(f'missing reference selection {v} {pid}')
            exp_pool, exp_sel = oldname.split(':')
            if rec.get('pool') != exp_pool or rec.get('selector') != exp_sel:
                raise SystemExit(f'reference pool/selector mismatch {v} {pid}: {rec.get("pool")}/{rec.get("selector")}')
            idx = rec.get('pool_index')
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) or not (0 <= int(idx) < 26):
                raise SystemExit(f'invalid reference pool_index {v} {pid}: {idx!r}')
            idx = int(idx)
            pool_Ts = d4_Ts if exp_pool == 'd4' else plus_Ts
            if idx >= len(pool_Ts):
                raise SystemExit(f'reference index out of range {v} {pid}')
            Tref = np.asarray(rec.get('T'), float)
            if not valid_T(Tref) or not np.allclose(Tref, pool_Ts[idx], atol=1e-9, rtol=0):
                raise SystemExit(f'reference T/index mismatch {v} {pid}')
            m = rec.get('coarse_metrics')
            prob = metric_problem(m)
            if prob is not None:
                raise SystemExit(f'invalid reference metrics {v} {pid}: {prob}')
            mm = eval_ours_pair(Tref, Tgt_c2i, Q)
            prob2 = metric_problem(mm)
            if prob2 is not None:
                raise SystemExit(f'invalid recomputed reference metric {v} {pid}: {prob2}')
            eq = metrics_equal(mm, m)
            if eq is not None:
                raise SystemExit(f'reference metric mismatch {v} {pid}: {eq}')
            ref_metrics[v][pid] = dict(m)
        d4_uniq = len({np.round(np.asarray(T[:3, :3], float), 8).tobytes() for T in d4_Ts})
        st_uniq = len({np.round(np.asarray(T[:3, :3], float), 8).tobytes() for T in st_Ts})
        dup_stats.append(dict(pair_id=pid, d4_unique=d4_uniq, struct_unique=st_uniq))
        tasks.append((pid, row, d4_Ts, st_Ts,
                      [int(c['rank']) for c in d4c], [int(c['rank']) for c in stc], {}))

    # Lock baseline metrics + fixed high27 set BEFORE any new scoring
    baseline_snapshot = {bv: {pid: dict(baseline_metrics[bv][pid]) for pid in ids}
                         for bv in ('plus_d5', 'plus_f1')}
    high27_ids_locked = [pid for pid in ids
                         if baseline_metrics['plus_f1'][pid]['pose_valid']
                         and float(baseline_metrics['plus_f1'][pid]['RRE']) >= 5.0]
    if len(high27_ids_locked) != 27:
        raise SystemExit(f'frozen high-RRE set expected 27 pairs, got {len(high27_ids_locked)}')
    dup_summary = dict(
        d4_unique_rotation_counts=sorted({x['d4_unique'] for x in dup_stats}),
        d4_pairs_with_duplicate=int(sum(x['d4_unique'] < 13 for x in dup_stats)),
        struct_unique_rotation_counts_minmax=[min(x['struct_unique'] for x in dup_stats),
                                              max(x['struct_unique'] for x in dup_stats)],
        struct_pairs_with_duplicate=int(sum(x['struct_unique'] < 13 for x in dup_stats)))

    rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, max(len(tasks), 1))) as pool:
        for rec in pool.imap_unordered(one, tasks):
            rows.append(rec)
            if len(rows) % 4 == 0 or len(rows) == len(tasks):
                print(len(rows), '/', len(tasks), 'err', sum(r.get('error') is not None for r in rows),
                      'last', rec['pair_id'], 'sec', round(rec.get('sec') or 0, 2), flush=True)
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    errors = [r for r in rows if r.get('error')]

    # build metric maps per variant; new selector errors stay isolated
    maps = {}
    maps['plus_d5'] = baseline_metrics['plus_d5']
    maps['plus_f1'] = baseline_metrics['plus_f1']
    maps[NEW_SELECTOR] = {}
    sel_err = 0; metric_err = 0
    for r in rows:
        sel = r.get('selection')
        if not sel:
            sel_err += 1; maps[NEW_SELECTOR][r['pair_id']] = invalid_metrics(); continue
        if sel.get('coarse_error') is not None:
            metric_err += 1
        maps[NEW_SELECTOR][r['pair_id']] = sel['coarse_metrics']
    for v, _ in ref_specs:
        maps[v] = ref_metrics[v]
    all_variants = ['plus_d5', 'plus_f1', NEW_SELECTOR] + [v for v, _ in ref_specs]
    summary = {v: summarize_metric_map(ids, scenes, maps[v]) for v in all_variants}

    high_ids = list(high27_ids_locked)
    if len(high_ids) != 27:
        raise SystemExit('high27 lock mismatch')
    high_set = dict(n_high=len(high_ids), pair_ids=high_ids, variants={})
    for v in all_variants:
        before = []; after = []; improved = 0
        r5 = r10 = valid_n = 0
        for pid in high_ids:
            mb = maps['plus_f1'][pid].get('RRE')
            ma = maps[v][pid].get('RRE') if maps[v][pid].get('pose_valid') else None
            if mb is None:
                continue
            before.append(float(mb))
            if ma is not None and np.isfinite(ma):
                valid_n += 1; after.append(float(ma))
                improved += int(ma < mb)
                r5 += int(ma < 5.0); r10 += int(ma < 10.0)
        def pooled_mean(vals): return float(np.mean(vals)) if vals else None
        def pooled_med(vals): return float(np.median(vals)) if vals else None
        # scene-macro of high-set metrics (label separately)
        def scene_macro(vals_by_pid, fn):
            per = []
            for sc in sorted(set(scenes.values())):
                z = [vals_by_pid[p] for p in high_ids if scenes[p] == sc and p in vals_by_pid]
                if z: per.append(float(fn(z)))
            return (float(np.mean(per)) if per else None), len(per)
        before_map = {p: float(maps['plus_f1'][p]['RRE']) for p in high_ids if maps['plus_f1'][p].get('RRE') is not None}
        after_map = {p: float(maps[v][p]['RRE']) for p in high_ids
                     if maps[v][p].get('pose_valid') and maps[v][p].get('RRE') is not None and np.isfinite(maps[v][p]['RRE'])}
        sm_b, ns_b = scene_macro(before_map, np.mean)
        sm_a, ns_a = scene_macro(after_map, np.mean)
        sm_bm, _ = scene_macro(before_map, np.median)
        sm_am, _ = scene_macro(after_map, np.median)
        high_set['variants'][v] = dict(
            n_high=int(len(high_ids)), n_valid_after=int(valid_n),
            improved_vs_plus_f1_count=int(improved),
            improved_vs_plus_f1_frac=float(improved / len(high_ids)) if high_ids else None,
            rescued_lt5_count=int(r5), rescued_lt10_count=int(r10),
            rescued_lt5_frac=float(r5 / len(high_ids)) if high_ids else None,
            pooled_RRE_before_mean=pooled_mean(before), pooled_RRE_after_mean=pooled_mean(after),
            pooled_RRE_before_median=pooled_med(before), pooled_RRE_after_median=pooled_med(after),
            scene_macro_RRE_before_mean=sm_b, scene_macro_RRE_after_mean=sm_a,
            scene_macro_RRE_before_median=sm_bm, scene_macro_RRE_after_median=sm_am,
            scene_macro_scenes_used_mean=(ns_b, ns_a))

    # paired comparisons for new selector (and references) vs baselines
    comps = {}
    def flags(v, metric):
        out = []
        for pid in ids:
            m = maps[v].get(pid)
            if not m or not m.get('pose_valid') or m.get('RRE') is None or not np.isfinite(m['RRE']):
                out.append(0); continue
            if metric == 'RRE_lt5': out.append(int(m['RRE'] < 5.0))
            elif metric == 'RRE_lt10': out.append(int(m['RRE'] < 10.0))
            else: out.append(int(m.get('RR', 0)) == 1)
        return out
    for v in [NEW_SELECTOR] + [v for v, _ in ref_specs]:
        for base in ('plus_d5', 'plus_f1'):
            for metric in ('RRE_lt5', 'RRE_lt10', 'RR'):
                a1 = flags(v, metric); a0 = flags(base, metric)
                w = sum(1 for x, y in zip(a1, a0) if x == 1 and y == 0)
                l = sum(1 for x, y in zip(a1, a0) if x == 0 and y == 1)
                p = float(stats.binomtest(w, w + l, 0.5).pvalue) if w + l > 0 else 1.0
                comps[f'{v}_vs_{base}_{metric}'] = dict(
                    W=int(w), L=int(l), p_two_sided_exploratory=p,
                    right_rate=float(np.mean(a1)), left_rate=float(np.mean(a0)), n=len(a1))
    # evaluation completeness: infrastructure / GT-eval exceptions forbid success claims
    new_all_present = all(pid in maps[NEW_SELECTOR] for pid in ids)
    evaluation_complete = bool(len(errors) == 0 and sel_err == 0 and metric_err == 0 and new_all_present)
    # success check against pre-registered criteria (reported; scene-macro for high set per protocol)
    succ = {}
    base5 = max(summary['plus_d5']['RRE_lt5_count'], summary['plus_f1']['RRE_lt5_count'])
    base10 = max(summary['plus_d5']['RRE_lt10_count'], summary['plus_f1']['RRE_lt10_count'])
    base_mean = min(summary['plus_d5']['RRE_mean_macro'], summary['plus_f1']['RRE_mean_macro'])
    base_med = min(summary['plus_d5']['RRE_med_macro'], summary['plus_f1']['RRE_med_macro'])
    for v in [NEW_SELECTOR] + [v for v, _ in ref_specs]:
        s = summary[v]; h = high_set['variants'][v]
        checks = dict(
            overall_RRE_lt5_gt_both=bool(s['RRE_lt5_count'] > base5),
            overall_RRE_lt10_ge_both=bool(s['RRE_lt10_count'] >= base10),
            overall_RRE_mean_le_both=bool(s['RRE_mean_macro'] is not None and s['RRE_mean_macro'] <= base_mean + 1e-12),
            overall_RRE_med_le_both=bool(s['RRE_med_macro'] is not None and s['RRE_med_macro'] <= base_med + 1e-12),
            high27_improved_majority=bool(h['improved_vs_plus_f1_count'] >= 14),
            high27_scene_macro_mean_down=bool(h['scene_macro_RRE_after_mean'] is not None and h['scene_macro_RRE_before_mean'] is not None and h['scene_macro_RRE_after_mean'] < h['scene_macro_RRE_before_mean']),
            high27_scene_macro_median_down=bool(h['scene_macro_RRE_after_median'] is not None and h['scene_macro_RRE_before_median'] is not None and h['scene_macro_RRE_after_median'] < h['scene_macro_RRE_before_median']),
            high27_half_below5_stronger=bool(h['rescued_lt5_count'] >= 14),
            high27_pooled_descriptive=dict(mean_down=bool(h['pooled_RRE_after_mean'] < h['pooled_RRE_before_mean']),
                                           median_down=bool(h['pooled_RRE_after_median'] < h['pooled_RRE_before_median'])),
            thresholds=dict(base5=base5, base10=base10, base_mean=base_mean, base_med=base_med,
                            required_lt5_count=base5 + 1, required_lt10_count=base10))
        core = ['overall_RRE_lt5_gt_both', 'overall_RRE_lt10_ge_both',
                'overall_RRE_mean_le_both', 'overall_RRE_med_le_both',
                'high27_improved_majority', 'high27_scene_macro_mean_down',
                'high27_scene_macro_median_down']
        succ[v] = dict(evaluation_complete=evaluation_complete, **checks,
                       all_criteria_pass=bool(evaluation_complete and all(checks[k] for k in core)))
    meta = dict(pairs_file=a.pairs_file, d4_candidates=a.d4_candidates,
                struct_candidates=a.struct_candidates, baseline_eval=a.baseline_eval,
                reference_json=a.reference_json, n=len(ids), n_unique_ids=len(set(ids)),
                scenes={k: int(v) for k, v in cnt_sc.items()},
                infra_errors=len(errors), new_selection_errors=int(sel_err),
                new_metric_errors=int(metric_err),
                evaluation_complete=bool(evaluation_complete),
                high27_locked_n=len(high27_ids_locked),
                high27_locked_ids=list(high27_ids_locked),
                duplicate_rotation_stats=dup_summary,
                cluster_sigma_deg=CLUSTER_SIGMA_DEG,
                new_selector=NEW_SELECTOR, reference_variants=[v for v, _ in ref_specs],
                note='RRE-only coarse selection; rotation-consensus score uses only candidate rotations; output pose carries original candidate translation unchanged; GT only offline eval_ours_pair; no translation refinement; fixed 56 denominator; p exploratory unadjusted')
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=meta, baseline_metrics_snapshot=baseline_snapshot,
                   summary=summary, high_rre=high_set,
                   comparisons=comps, success_checks=succ, rows=rows),
              open(outp, 'w'), indent=1, default=_json_default)
    print(json.dumps(summary, indent=1))
    print('HIGH', json.dumps(high_set, indent=1))
    print('SUCCESS', json.dumps(succ, indent=1))
    print('saved', outp)
    if errors:
        print('ERRORS', len(errors), errors[0].get('pair_id'))


if __name__ == '__main__':
    main()
