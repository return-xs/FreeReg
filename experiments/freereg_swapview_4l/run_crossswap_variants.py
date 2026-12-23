"""Frozen-pool crossswap mechanism controls (diagnostic only, no default change).

Variants:
  normal mode: undirected | abs(dot)  vs directed | max(dot,0)
  structural weight: uniform vs fixed-intrinsic planarity w_i*w_j (no floor)
  fixed sample density (100/200/400 per cloud) and intrinsic kNN (12/24/48).

Same frozen candidates/IDs/seeds; only crossswap is scored (fast path); GT is used
only for offline metrics after selection. No threshold/training/selection GT.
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
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview_4l import swap4l_common as S4
from experiments.freereg_swapview_4l import run_4l_frozen as R4
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows, invalid_metrics

NEG = float('-inf')


def _invalid():
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True, rmse=None)


def _run_pair(task):
    pid, row, ds, cfg = task
    t0 = time.time()
    try:
        man = load_manifest(ds)
        mrow = man[pid]
        eng = S4.FourLLEngine(
            mrow, ds, cross_n_source=int(cfg['cross_n_source']),
            cross_n_target=int(cfg['cross_n_target']),
            cross_knn=int(cfg['cross_knn']),
            cross_seed=int(cfg['cross_seed']),
            cross_normal_mode=cfg['cross_normal_mode'],
            cross_weight_mode=cfg['cross_weight_mode'])
        Rs = np.asarray(mrow['source_pose'], float)
        Rt = np.asarray(mrow['target_pose'], float)
        Tgt = np.linalg.inv(Rs) @ Rt
        pcd = np.load(mrow['target_cloud']).astype(np.float64)
        def metric(T):
            try:
                return eval_ours_pair(np.asarray(T, float), Tgt, pcd)
            except Exception:
                return _invalid()
        if not isinstance(row.get('candidates'), list):
            raise ValueError('input row must be frozen 4L output with candidates')
        # Preserve the frozen candidate list/order/IDs exactly (no re-dedup).
        cands = list(row['candidates'])
        out_c = []
        for ci, x in enumerate(cands):
            T = np.asarray(x['T'], float)
            try:
                res = eng.evaluate_crossswap_only(T)
                lc = float(res['log_crossswap'])
                reg = dict(log_native=NEG, log_srcview=NEG, log_tgtview=NEG,
                           log_crossswap=lc)
                cm = res['meta']
                rec = dict(cand_id=int(x.get('cand_id', ci)),
                           origin=x.get('origin'), T=T.tolist(),
                           regimes=dict(sel=dict(reg), search=dict(reg)),
                           cross_meta=dict(
                               cross_L=cm.get('cross_L'),
                               cross_logL=cm.get('cross_logL'),
                               mean_logk_visible=cm.get('cross_mean_logk_visible'),
                               vis_t=cm.get('cross_vis_target'),
                               vis_s=cm.get('cross_vis_source'),
                               vis_t_total=cm.get('cross_vis_target_total'),
                               vis_s_total=cm.get('cross_vis_source_total'),
                               view_errors=cm.get('view_errors', {}),
                               cross_status=cm.get('cross_status', 'ok')),
                           metrics_offline=metric(T), error=None)
            except Exception:
                rec = dict(cand_id=int(x.get('cand_id', ci)),
                           origin=x.get('origin'), T=T.tolist(),
                           regimes={}, cross_meta={},
                           metrics_offline=metric(T),
                           error=traceback.format_exc())
            out_c.append(rec)
        return dict(pair_id=pid, scene=mrow['scene'], error=None,
                    candidates=out_c,
                    meta=dict(engine=eng.meta(), wall_s=time.time() - t0,
                              n_eval=int(eng.n_eval), n_render=int(eng.n_render),
                              n_d1d3=int(getattr(eng, 'n_d1d3', 0)),
                              eval_seconds=float(eng.eval_seconds),
                              cross_seconds=float(eng.cross_seconds)))
    except Exception:
        return dict(pair_id=pid, scene=(row or {}).get('scene'),
                    error=traceback.format_exc(), candidates=[],
                    meta=dict(wall_s=time.time() - t0))


def _paired_metrics(selected_a, selected_b, expected_ids):
    w = l = t = 0
    for pid in expected_ids:
        a = (selected_a.get(pid) or {}).get('metrics') or _invalid()
        b = (selected_b.get(pid) or {}).get('metrics') or _invalid()
        ra = int(float(a.get('RR', 0))); rb = int(float(b.get('RR', 0)))
        if ra > rb: w += 1
        elif ra < rb: l += 1
        else: t += 1
    return dict(W=w, L=l, T=t)


def _summarize_selection(rows, subset, expected_ids, scene_by_id):
    s, sel, _ = R4.summarise_subset(rows, subset,
                                    expected_ids=expected_ids,
                                    scene_by_id=scene_by_id)
    return s, sel



def _validate_frozen_4l_input(D):
    """Reject old 3L raw-format inputs; require frozen 4L candidate scores."""
    rows = D.get('rows')
    if not isinstance(rows, list):
        raise ValueError('input missing rows list')
    req = tuple(S4.VIEW_KEYS.values())
    for r in rows:
        if r.get('error') is not None:
            continue
        if 'candidates' not in r or not isinstance(r['candidates'], list):
            raise ValueError('input row lacks frozen candidates list (old format?)')
        for c in r['candidates']:
            if 'T' not in c:
                raise ValueError('frozen candidate missing T')
            regs = c.get('regimes') or {}
            for a in ('sel', 'search'):
                if not isinstance(regs.get(a), dict) or not all(
                        k in regs[a] for k in req):
                    raise ValueError('frozen candidate missing four-view regime logs')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes')
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cross-n-source', type=int, default=400)
    ap.add_argument('--cross-n-target', type=int, default=400)
    ap.add_argument('--cross-knn', type=int, default=24)
    ap.add_argument('--cross-seed', type=int, default=0)
    ap.add_argument('--cross-normal-mode', default='undirected',
                    choices=['undirected', 'directed'])
    ap.add_argument('--cross-weight-mode', default='uniform',
                    choices=['uniform', 'planarity'])
    a = ap.parse_args()
    D = json.load(open(ROOT / a.input))
    _validate_frozen_4l_input(D)
    expected_ids, scene_by_id, rows_by_id = R4._prepare_dataset(
        D, a.dataset, limit=a.limit)
    if len(expected_ids) == 0:
        raise ValueError('empty evaluation set: meta.ids/rows contain no pair_id')
    cfg = dict(dataset=a.dataset, cross_n_source=a.cross_n_source,
               cross_n_target=a.cross_n_target, cross_knn=a.cross_knn,
               cross_seed=a.cross_seed,
               cross_normal_mode=a.cross_normal_mode,
               cross_weight_mode=a.cross_weight_mode)
    pre_rows = []
    tasks = []
    for pid in expected_ids:
        r = rows_by_id.get(pid)
        if r is None:
            pre_rows.append(dict(pair_id=pid, scene=scene_by_id[pid],
                                 error='missing_input_row', candidates=[],
                                 meta={}))
        elif r.get('error') is not None:
            pre_rows.append(dict(pair_id=pid, scene=scene_by_id[pid],
                                 error=r.get('error'), candidates=[], meta={}))
        else:
            r2 = dict(r); r2['scene'] = scene_by_id[pid]
            tasks.append((pid, r2, a.dataset, cfg))
    out_rows = list(pre_rows)
    t0 = time.time()
    if tasks:
        with mp.get_context('spawn').Pool(min(a.jobs, max(1, len(tasks)))) as pool:
            for rec in pool.imap_unordered(_run_pair, tasks):
                rec['scene'] = scene_by_id.get(rec['pair_id'],
                                               rec.get('scene') or '__missing__')
                out_rows.append(rec)
                if len(out_rows) % 5 == 0 or len(out_rows) == len(expected_ids):
                    print(len(out_rows), '/', len(expected_ids), rec['pair_id'],
                          'err', rec.get('error') is not None,
                          'wall', round(rec.get('meta', {}).get('wall_s', 0), 1),
                          flush=True)
    order = {pid: i for i, pid in enumerate(expected_ids)}
    out_rows.sort(key=lambda r: order.get(r['pair_id'], 10**9))
    # variant crossswap selection
    summary, sel = _summarize_selection(out_rows, ('crossswap',),
                                        expected_ids, scene_by_id)
    # baseline selection from input rows (orig and F0 crossswap) on same pairing
    base_summary, base_sel = _summarize_selection(
        [rows_by_id[pid] for pid in expected_ids if pid in rows_by_id],
        ('orig',), expected_ids, scene_by_id)
    f0_summary, f0_sel = _summarize_selection(
        [rows_by_id[pid] for pid in expected_ids if pid in rows_by_id],
        ('crossswap',), expected_ids, scene_by_id)
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(
        meta=dict(cfg=cfg, input=a.input, n=len(expected_ids),
                  ids=list(expected_ids),
                  scene_by_id={pid: str(scene_by_id[pid]) for pid in expected_ids},
                  wall_s=time.time() - t0,
                  note='frozen-pool crossswap variant control; fast crossswap-only '
                       'path; GT offline metrics only; no threshold/GT in selection'),
        summary=summary,
        paired_vs_orig=_paired_metrics(sel, base_sel, expected_ids),
        paired_vs_f0_crossswap=_paired_metrics(sel, f0_sel, expected_ids),
        baseline_orig=base_summary,
        baseline_f0_crossswap=f0_summary,
        selections=sel,
        rows=out_rows), open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t0, 1))
    def _fmt(x, nd):
        return 'NA' if x is None else f'{float(x):.{nd}f}'
    print('variant', cfg)
    print('  RR', _fmt(summary.get('RR'), 4),
          'RRE', _fmt(summary.get('RRE_mean'), 3),
          'RTE', _fmt(summary.get('RTE_mean'), 4),
          'bad', summary.get('bad_pose'),
          'vs_orig', _paired_metrics(sel, base_sel, expected_ids),
          'vs_f0cross', _paired_metrics(sel, f0_sel, expected_ids))
    print('  orig baseline RR', _fmt(base_summary.get('RR'), 4),
          'f0 cross baseline RR', _fmt(f0_summary.get('RR'), 4))


if __name__ == '__main__':
    main()
