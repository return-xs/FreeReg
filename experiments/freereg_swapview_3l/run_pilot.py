"""Fixed-budget SwapView-3L pilot.

No GT is read during candidate search/evaluation/selection.  GT is read only
after a pose has been selected, via the unified eval_ours_pair metric helper.
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.freereg_swapview.swapview_common import load_manifest
from experiments.freereg_swapview.structure_representations import (
    load_tf_global_d4_d5_representations,
)
from experiments.freereg_coarsepose.continuous_global import solve_continuous
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_3l import swap3l_common as S


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError('not JSON serializable: ' + str(type(o)))


def _invalid_metrics():
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True, rmse=None)


def _make_metric_fn(row):
    """Offline-only unified pose metric with target cloud loaded once."""
    Rs = np.asarray(row['source_pose'], float)
    Rt = np.asarray(row['target_pose'], float)
    T_gt_c2i = np.linalg.inv(Rs) @ Rt  # cloud -> image
    pcd = np.load(row['target_cloud']).astype(np.float64)
    def fn(T_s2t):
        try:
            return eval_ours_pair(np.asarray(T_s2t, float), T_gt_c2i, pcd)
        except Exception:
            return _invalid_metrics()
    return fn


def _dedup_records(records):
    seen = set(); out = []
    for r in records:
        key = np.asarray(r['T'], float).tobytes()
        if key in seen:
            continue
        seen.add(key); out.append(r)
    return out


def _build_d5_pool(initial, refined, checkpoints, probes):
    """D5 sees every scored valid probe, including D4-rejected ones."""
    return _dedup_records(list(initial) + list(refined) +
                          list(checkpoints) + list(probes))


def _select_by(records, key):
    """Select max finite score; all-nonfinite never silently picks index 0."""
    if not records:
        return None, -1
    vals = []
    for r in records:
        if key == 'j3_search':
            v = r['result']['regimes']['search']['J3']
        elif key == 'd5':
            v = S.d5_score_from_result(r['result'])
        elif key == 'new_native_log':
            v = (r['result']['regimes']['sel']['log_native'] +
                 r['result']['regimes']['search']['log_native'])
        else:
            raise ValueError(key)
        vals.append(float(v))
    vals = np.asarray(vals, float)
    if not np.isfinite(vals).any():
        return None, -1
    j = int(np.nanargmax(np.where(np.isfinite(vals), vals, -np.inf)))
    return records[j], j


def _result_from_regimes_summary(T, regimes_summary):
    regimes = {}
    for a, d in regimes_summary.items():
        dd = dict(d)
        dd['regime'] = dict(S.REGIMES[a])
        regimes[a] = dd
    return dict(T=np.asarray(T, float), regimes=regimes)



def _probes_from_refined(refined, next_id):
    """Extract every scored valid D4 probe (accepted OR rejected) for D5 pool."""
    probes = []
    nid = int(next_id)
    for ref in refined:
        for h in ref.get('history', []):
            regs = h.get('regimes')
            if not isinstance(regs, dict) or any(a not in regs for a in ('sel', 'search')):
                continue
            if not all(np.isfinite(float(regs[a]['J3'])) for a in ('sel', 'search')):
                continue
            probes.append(dict(
                cand_id=int(nid), origin='d4_probe',
                source_refine_id=int(ref['cand_id']),
                source_init_id=int(ref['source_init_id']),
                probe_step=int(h['step']), probe_kind=h.get('kind'),
                probe_accepted=bool(h.get('accepted')),
                probe_view=h.get('view'), probe_weight_mode=h.get('weight_mode'),
                T=h['T'],
                result=_result_from_regimes_summary(h['T'], regs),
                pattern_score=float(h['score']),
                seconds=float(h.get('seconds', 0.0))))
            nid += 1
    return probes, nid

def run_one(args):
    pid, row, opt = args
    t0 = time.time()
    try:
        dataset = opt['dataset']
        metric_fn = _make_metric_fn(row)
        eng = S.Swap3LEngine(row, dataset)
        # Native D4 proposals use the frozen TF-Global D4/D5 caches only as init.
        P_s, NP_s, wP_s, P_t, NP_t, wP_t, cache_meta = \
            load_tf_global_d4_d5_representations(row, dataset)
        seeds = tuple(int(x) for x in opt['native_seeds'])
        best_T_native, best_sc_native, uniq = solve_continuous(
            P_s, NP_s, wP_s, P_t, NP_t, wP_t,
            seeds=seeds, stage2_top=opt['native_stage2_top'],
            n_cand_top=opt['native_n_cand'])
        initial = []
        for i, (native_score, T) in enumerate(uniq):
            T = np.asarray(T, np.float64)
            res = eng.evaluate(T, regimes=('sel', 'search'))
            rec = dict(cand_id=int(i), origin='native_init',
                       native_score=float(native_score), T=T.tolist(),
                       result=res)
            initial.append(rec)
        # D4-3L: select top fixed quota by real J3_search, refine with real L3.
        order = sorted(range(len(initial)),
                       key=lambda i: -initial[i]['result']['regimes']['search']['J3'])
        starts = order[:int(opt['refine_starts'])]
        refined = []
        checkpoints = []
        next_id = len(initial)
        for k, idx in enumerate(starts):
            rec = initial[idx]
            seed_props = []
            mode = opt.get('region_proposals', 'off')
            if mode != 'off':
                for vi, vw in enumerate(('native_fwd', 'native_bwd', 'srcview', 'tgtview')):
                    seed_props.append(S.view_soft_proposal(
                        eng, np.asarray(rec['T'], float), vw, 'search',
                        weight_mode=mode, seed=int(opt.get('region_seed', 0)) + 17 * vi))
            out = S.pattern_search_l3(
                eng, np.asarray(rec['T'], float),
                max_evals=int(opt['pattern_max_evals']),
                rot_steps_deg=tuple(float(x) for x in opt['rot_steps_deg']),
                trans_steps_m=tuple(float(x) for x in opt['trans_steps_m']),
                regime='search', initial_res=rec['result'],
                seed_proposals=seed_props)
            refined.append(dict(
                cand_id=int(next_id), origin='d4_refine',
                source_init_id=int(rec['cand_id']), T=out['T'].tolist(),
                result=out['result'], pattern_evals=int(out['evals']),
                pattern_score=float(out['score']),
                scales_executed=out['scales_executed'],
                n_accepted=int(out['n_accepted']),
                accepted=out['accepted'], history=out['history'],
                seed_proposals=seed_props,
                region_weight_mode=mode))
            # Preserve intermediate accepted checkpoints explicitly for D5 pool.
            for ai, a in enumerate(out['accepted'][1:]):
                cid = next_id + 1
                next_id += 1
                checkpoints.append(dict(
                    cand_id=int(cid), origin='d4_checkpoint',
                    source_init_id=int(rec['cand_id']),
                    source_refine_id=int(refined[-1]['cand_id']),
                    accepted_step=int(a['step']), T=a['T'],
                    result=_result_from_regimes_summary(a['T'], a['regimes']),
                    pattern_score=float(a['score']),
                    accepted_seconds=float(a.get('seconds', 0.0))))
            next_id += 1
        # Reviewer fix: every scored D4 probe (accepted OR rejected) with valid
        # D5 regimes enters the final D5 pool; no already-computed candidate is
        # silently dropped just because D4 J3 casually rejected it.
        probes, next_id = _probes_from_refined(refined, next_id)
        # Offline-free selections (metrics computed only after selection below).
        sel_native = dict(T=np.asarray(best_T_native, float).tolist(),
                          method='native_D5_top1')
        rec_l3, _ = _select_by(initial, 'j3_search')
        rec_d5, _ = _select_by(initial, 'd5')
        rec_new_nat, _ = _select_by(initial, 'new_native_log')
        refined_pool = _dedup_records(refined + checkpoints + probes)
        rec_ref_l3, _ = _select_by(refined_pool, 'j3_search')
        full_pool = _build_d5_pool(initial, refined, checkpoints, probes)
        rec_full, _ = _select_by(full_pool, 'd5')
        picks = dict(
            native_D5_top1=sel_native,
            NEW_NATIVE_LOG_INITIAL=dict(T=rec_new_nat['T'], method='NEW_NATIVE_LOG_INITIAL')
            if rec_new_nat is not None else None,
            L3_initial=dict(T=rec_l3['T'], method='L3_initial')
            if rec_l3 is not None else None,
            D5_3L_initial=dict(T=rec_d5['T'], method='D5_3L_initial')
            if rec_d5 is not None else None,
            D4_3L_refined_L3=dict(T=rec_ref_l3['T'], method='D4_3L_refined_L3')
            if rec_ref_l3 is not None else None,
            Swap3L_full=dict(T=rec_full['T'], method='Swap3L_full')
            if rec_full is not None else None,
        )
        # Metrics only after selection (GT read offline here).
        metrics = {}
        for k, p in picks.items():
            metrics[k] = (_invalid_metrics() if p is None
                          else metric_fn(np.asarray(p['T'], float)))
        # per-view rank diagnostics on complete pool (GT only in these diagnostics)
        for rec in full_pool:
            rec['metrics_offline'] = metric_fn(np.asarray(rec['T'], float))
        return dict(
            pair_id=pid, scene=row['scene'], error=None,
            meta=dict(
                engine=eng.meta(), version=S.VERSION,
                native_cache=cache_meta,
                config=dict(
                    native_seeds=list(seeds),
                    native_stage2_top=int(opt['native_stage2_top']),
                    native_n_cand=int(opt['native_n_cand']),
                    refine_starts=int(opt['refine_starts']),
                    pattern_max_evals=int(opt['pattern_max_evals']),
                    rot_steps_deg=list(opt['rot_steps_deg']),
                    trans_steps_m=list(opt['trans_steps_m']),
                    region_proposals=str(opt.get('region_proposals', 'off')),
                    region_seed=int(opt.get('region_seed', 0)),
                    no_fill=True,
                ),
                n_eval_full=int(eng.n_eval),
                n_render=int(eng.n_render),
                eval_seconds=float(eng.eval_seconds),
                n_d1d3_total=int(getattr(eng, 'n_d1d3', 0)),
                n_render_total=int(eng.n_render),
                n_d5_pool=int(len(full_pool)),
                n_probes=int(len(probes)),
                n_checkpoints=int(len(checkpoints)),
                region_proposals=str(opt.get('region_proposals', 'off')),
                wall_s=float(time.time() - t0),
            ),
            n_native_candidates=int(len(uniq)),
            initial=initial,
            refined=refined,
            checkpoints=checkpoints,
            probes=probes,
            selections=picks,
            selected_metrics=metrics,
        )
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'),
                    error=traceback.format_exc(), initial=[], refined=[], checkpoints=[],
                    selections={}, selected_metrics={},
                    meta=dict(wall_s=float(time.time() - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', default='output/freereg_swapview/independent_pairs.json')
    ap.add_argument('--limit', type=int, default=4)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out', required=True)
    ap.add_argument('--native-seeds', default='0,1')
    ap.add_argument('--native-stage2-top', type=int, default=4)
    ap.add_argument('--native-n-cand', type=int, default=20)
    ap.add_argument('--refine-starts', type=int, default=1)
    ap.add_argument('--pattern-max-evals', type=int, default=24)
    ap.add_argument('--rot-steps-deg', default='4,2')
    ap.add_argument('--trans-steps-m', default='0.10,0.05')
    ap.add_argument('--region-proposals', default='off',
                    choices=['off', 'response', 'uniform', 'shuffle'])
    ap.add_argument('--region-seed', type=int, default=0)
    ap.add_argument('--pair-ids', default='')
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    if a.pair_ids:
        ids = [x.strip() for x in a.pair_ids.split(',') if x.strip()]
    else:
        ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
        if a.limit > 0:
            ids = ids[:int(a.limit)]
    ids = [x for x in ids if x in man]
    opt = dict(dataset=a.dataset,
               native_seeds=[int(x) for x in a.native_seeds.split(',') if x.strip()],
               native_stage2_top=a.native_stage2_top,
               native_n_cand=a.native_n_cand, refine_starts=a.refine_starts,
               pattern_max_evals=a.pattern_max_evals,
               rot_steps_deg=[float(x) for x in a.rot_steps_deg.split(',')],
               trans_steps_m=[float(x) for x in a.trans_steps_m.split(',')],
               region_proposals=a.region_proposals,
               region_seed=a.region_seed)
    tasks = [(pid, man[pid], opt) for pid in ids]
    t0 = time.time(); rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, max(1, len(tasks)))) as pool:
        for rec in pool.imap_unordered(run_one, tasks):
            rows.append(rec)
            print(len(rows), '/', len(tasks), rec['pair_id'],
                  'err', rec.get('error') is not None,
                  'init', len(rec.get('initial', [])),
                  'ref', len(rec.get('refined', [])),
                  'wall', round(rec.get('meta', {}).get('wall_s', 0), 1),
                  flush=True)
            if rec.get('error'):
                print(rec['error'][:1000], flush=True)
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(dataset=a.dataset, ids=ids, opt=opt,
                             wall_s=float(time.time() - t0),
                             note='pilot only; GT used only for offline metrics'),
                   rows=rows), open(outp, 'w'), indent=1, default=_json_default)
    print('saved', outp, 'wall', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
