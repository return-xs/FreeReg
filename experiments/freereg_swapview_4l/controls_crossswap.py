"""Frozen-pool diagnostic controls for crossswap: visibility mass vs conditional kernel.

Pure offline analysis of existing 4L JSON; no GT in selection; no threshold; no default change.
The decomposition is exact:
  log L_cross = log(f_t) + log(f_s) + log(mean_visible_kernel)
where f_t, f_s are fixed-sample visibility fractions.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview_3l.summarize_pilot import summarize_rows, invalid_metrics
from experiments.freereg_swapview_4l import swap4l_common as S4
from experiments.freereg_swapview_4l.run_4l_frozen import _prepare_dataset

SELECTORS = ('orig', 'cross_full', 'cross_vis_only', 'cross_vis_t_only',
             'cross_vis_s_only', 'cross_kernel_only')


def _row_sample_sizes(c, row, n_s_default, n_t_default):
    """Return (Ns, Nt) per candidate: candidate totals -> row engine -> CLI default."""
    cm = c.get('cross_meta') or {}
    if cm.get('vis_t_total') and cm.get('vis_s_total'):
        return int(cm['vis_s_total']), int(cm['vis_t_total'])
    eng = (row.get('meta') or {}).get('engine') or {}
    cs = eng.get('cross_sample') or {}
    if cs:
        return (int(cs.get('n_source_sample', n_s_default)),
                int(cs.get('n_target_sample', n_t_default)))
    return int(n_s_default), int(n_t_default)


def candidate_components(c, n_t, n_s):
    """Return per-selector scores; missing cross metadata never hides orig score."""
    regs = c.get('regimes') or {}
    if not regs:
        return None
    sm = {k: -np.inf for k in SELECTORS}
    if all(a in regs for a in ('sel', 'search')):
        sm['orig'] = S4.subset_score_from_result(
            dict(regimes={a: dict(regs[a]) for a in ('sel', 'search')}),
            ('orig',))
    log_cross = -np.inf
    for a in ('search', 'sel'):
        if a in regs:
            log_cross = float(regs[a].get('log_crossswap', -np.inf)); break
    cm = c.get('cross_meta') or {}
    vt = cm.get('vis_t'); vs = cm.get('vis_s')
    if vt is not None and vs is not None:
        Nt = int(cm.get('vis_t_total') or n_t)
        Ns = int(cm.get('vis_s_total') or n_s)
        f_t = float(vt) / float(max(Nt, 1))
        f_s = float(vs) / float(max(Ns, 1))
        log_ft = math.log(f_t) if f_t > 0 else -np.inf
        log_fs = math.log(f_s) if f_s > 0 else -np.inf
        log_vis = (log_ft + log_fs) if (np.isfinite(log_ft) and
                                         np.isfinite(log_fs)) else -np.inf
        log_k = (log_cross - log_vis) if (np.isfinite(log_cross) and
                                          np.isfinite(log_vis)) else -np.inf
        sm.update(cross_full=log_cross, cross_vis_only=log_vis,
                  cross_vis_t_only=log_ft, cross_vis_s_only=log_fs,
                  cross_kernel_only=log_k)
    return sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-source', type=int, default=400)
    ap.add_argument('--n-target', type=int, default=400)
    a = ap.parse_args()
    D = json.load(open(ROOT / a.input))
    ds = (D.get('meta') or {}).get('dataset', '7scenes')
    expected_ids, scene_by_id, rows_by_id = _prepare_dataset(D, ds, limit=0)
    if len(expected_ids) == 0:
        raise ValueError('empty evaluation set: meta.ids/rows contain no pair_id')
    rows_out = []
    used_ns = set(); used_nt = set()
    for pid in expected_ids:
        r = rows_by_id.get(pid)
        scene = str(scene_by_id.get(pid, '__missing__') or '__missing__')
        if r is None or r.get('error') is not None:
            rows_out.append(dict(pair_id=pid, scene=scene,
                                 error=('missing_pair' if r is None else 'pair_error'),
                                 selected_metrics={k: invalid_metrics()
                                                   for k in SELECTORS}))
            continue
        chosen = {k: None for k in SELECTORS}
        best = {k: -np.inf for k in SELECTORS}
        for c in r.get('candidates', []):
            ns_c, nt_c = _row_sample_sizes(c, r, a.n_source, a.n_target)
            used_ns.add(ns_c); used_nt.add(nt_c)
            comp = candidate_components(c, n_t=nt_c, n_s=ns_c)
            if comp is None:
                continue
            for k in SELECTORS:
                v = comp[k]
                if np.isfinite(v) and v > best[k]:
                    best[k] = v; chosen[k] = c
        sm = {k: (chosen[k]['metrics_offline'] if chosen[k] is not None
                  else invalid_metrics()) for k in SELECTORS}
        rows_out.append(dict(pair_id=pid, scene=scene,
                             error=None, selected_metrics=sm))
    summary = summarize_rows(rows_out, expected_ids=expected_ids,
                             scene_by_id=scene_by_id, baseline='orig')
    # paired vs orig W/L/T are already added by summarize_rows for RR
    out = dict(
        meta=dict(input=a.input, n=len(expected_ids),
                  n_source_sample=(next(iter(used_ns)) if len(used_ns) == 1 else None),
                  n_target_sample=(next(iter(used_nt)) if len(used_nt) == 1 else None),
                  used_source_sample_sizes=sorted(used_ns),
                  used_target_sample_sizes=sorted(used_nt),
                  cli_default_n_source=a.n_source,
                  cli_default_n_target=a.n_target,
                  sample_total_source='candidate vis_*_total else per-row engine.cross_sample else CLI default',
                  selectors=list(SELECTORS),
                  note='frozen-pool diagnostic controls; fixed denominator; '
                       'selection uses likelihood components only; GT offline metrics only'),
        summary=summary)
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    def _fmt(x, nd):
        return 'NA' if x is None else f"{float(x):.{nd}f}"
    for k in SELECTORS:
        m = summary['methods'][k]
        print(f"{k:18s} RR {_fmt(m['RR'],4)} RRE {_fmt(m['RRE_mean'],3)} "
              f"RTE {_fmt(m['RTE_mean'],4)} bad {m['bad_pose']} "
              f"vs_orig {m.get('vs_orig')}")
    print('saved', outp)


if __name__ == '__main__':
    main()
