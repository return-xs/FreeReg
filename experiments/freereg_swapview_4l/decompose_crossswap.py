"""Decompose crossswap logL into visibility-mass and conditional-kernel factors.

For fixed sampled clouds (N_t, N_s) and visible subsets:
  L_cross = (n_vis_t/N_t)*(n_vis_s/N_s) * mean_visible_kernel
  log L_cross = log(f_t) + log(f_s) + log(mean_visible_kernel).
Diagnostic only: no threshold, no GT used for selection, no default change.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview_4l import swap4l_common as S4


def pick(row, subset):
    best = None; best_t = -np.inf
    for c in row.get('candidates', []):
        regs = c.get('regimes') or {}
        if not regs:
            continue
        res = dict(regimes={a: dict(regs[a]) for a in ('sel', 'search') if a in regs})
        sc = S4.subset_score_from_result(res, subset)
        if np.isfinite(sc) and sc > best_t:
            best_t = sc; best = c
    return best, best_t


def _row_sample_sizes(c, row, n_s_default, n_t_default):
    cm = c.get('cross_meta') or {}
    if cm.get('vis_t_total') and cm.get('vis_s_total'):
        return int(cm['vis_s_total']), int(cm['vis_t_total'])
    eng = (row.get('meta') or {}).get('engine') or {}
    cs = eng.get('cross_sample') or {}
    if cs:
        return (int(cs.get('n_source_sample', n_s_default)),
                int(cs.get('n_target_sample', n_t_default)))
    return int(n_s_default), int(n_t_default)


CROSS_ERR_KEYS = ('srcview_render', 'tgtview_render', 'crossswap',
                  'crossswap_nonfinite')


def decompose_candidate(c, n_t, n_s):
    regs = c.get('regimes') or {}
    if not regs:
        return None
    a = 'search' if 'search' in regs else sorted(regs)[0]
    logL = float(regs[a].get('log_crossswap', -np.inf))
    cm = c.get('cross_meta') or {}
    vt = cm.get('vis_t'); vs = cm.get('vis_s')
    if vt is None or vs is None:
        vt = cm.get('cross_vis_target'); vs = cm.get('cross_vis_source')
    Nt = int(cm.get('vis_t_total') or n_t)
    Ns = int(cm.get('vis_s_total') or n_s)
    view_errors = cm.get('view_errors') or {}
    cross_err = {k: v for k, v in view_errors.items()
                 if k in CROSS_ERR_KEYS or k.startswith('crossswap')}
    nonfinite_err = any(('nonfinite' in str(v).lower() or 'nan' in str(v).lower())
                        for v in cross_err.values())
    if vt is None or vs is None:
        f_t = f_s = None; log_vis = -np.inf; log_kcond = -np.inf
        status = 'nonfinite' if nonfinite_err else (
            'exception' if cross_err else 'missing_visibility_metadata')
    else:
        f_t = float(vt) / float(max(Nt, 1)); f_s = float(vs) / float(max(Ns, 1))
        log_ft = math.log(f_t) if f_t > 0 else -np.inf
        log_fs = math.log(f_s) if f_s > 0 else -np.inf
        if f_t > 0 and f_s > 0:
            log_vis = log_ft + log_fs
        else:
            log_vis = -np.inf
        if cross_err:
            log_kcond = -np.inf
            status = 'nonfinite' if nonfinite_err else 'exception'
        elif not np.isfinite(logL):
            log_kcond = -np.inf
            if (vt == 0) or (vs == 0):
                status = 'empty_visible_side'
            else:
                status = 'cross_nonfinite_or_missing'
        elif f_t <= 0 or f_s <= 0:
            log_kcond = -np.inf
            status = 'empty_visible_side'
        else:
            log_kcond = logL - log_vis
            status = 'ok'
    return dict(log_cross=logL, log_vis=log_vis,
                log_kernel_cond=log_kcond, f_t=f_t, f_s=f_s,
                vis_t=(None if vt is None else int(vt)),
                vis_s=(None if vs is None else int(vs)),
                n_t=int(Nt), n_s=int(Ns), status=status)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-source', type=int, default=400)
    ap.add_argument('--n-target', type=int, default=400)
    a = ap.parse_args()
    D = json.load(open(ROOT / a.input))
    rows = D['rows']
    per_pair = []
    for r in rows:
        if r.get('error') is not None:
            continue
        co, sco = pick(r, ('orig',))
        cc, scc = pick(r, ('crossswap',))
        if co is None or cc is None:
            continue
        ns_o, nt_o = _row_sample_sizes(co, r, a.n_source, a.n_target)
        ns_c, nt_c = _row_sample_sizes(cc, r, a.n_source, a.n_target)
        do = decompose_candidate(co, nt_o, ns_o)
        dc = decompose_candidate(cc, nt_c, ns_c)
        if do is None or dc is None:
            continue
        def diff(key):
            x = dc[key] - do[key]
            try:
                x = float(x)
            except Exception:
                return None
            return x if np.isfinite(x) else None
        per_pair.append(dict(
            pair_id=r['pair_id'], scene=r['scene'],
            orig_cand=co.get('cand_id'), cross_cand=cc.get('cand_id'),
            same_candidate=bool(co.get('cand_id') == cc.get('cand_id')),
            orig=do, cross=dc,
            delta=dict(log_cross=diff('log_cross'), log_vis=diff('log_vis'),
                       log_kernel_cond=diff('log_kernel_cond'))))

    def camp(lst, path):
        vals = []
        for x in lst:
            v = x
            for k in path:
                v = v.get(k) if isinstance(v, dict) else None
            if v is not None and np.isfinite(v):
                vals.append(float(v))
        return dict(n=len(vals), mean=float(np.mean(vals)) if vals else None,
                    median=float(np.median(vals)) if vals else None,
                    min=float(np.min(vals)) if vals else None,
                    max=float(np.max(vals)) if vals else None)
    summary = dict(
        n_pairs=len(per_pair),
        n_same_candidate=sum(1 for x in per_pair if x['same_candidate']),
        n_orig_status_ok=sum(1 for x in per_pair
                             if (x['orig'] or {}).get('status') == 'ok'),
        n_cross_status_ok=sum(1 for x in per_pair
                              if (x['cross'] or {}).get('status') == 'ok'),
        cross_status_counts={st: sum(1 for x in per_pair
                                     if (x['cross'] or {}).get('status') == st)
                             for st in sorted({(x['cross'] or {}).get('status')
                                               for x in per_pair if x.get('cross')})},
        delta=dict(
            log_cross=camp(per_pair, ('delta', 'log_cross')),
            log_vis=camp(per_pair, ('delta', 'log_vis')),
            log_kernel_cond=camp(per_pair, ('delta', 'log_kernel_cond'))),
        orig=dict(log_cross=camp(per_pair, ('orig', 'log_cross')),
                  log_vis=camp(per_pair, ('orig', 'log_vis')),
                  log_kernel_cond=camp(per_pair, ('orig', 'log_kernel_cond')),
                  f_t=camp(per_pair, ('orig', 'f_t')),
                  f_s=camp(per_pair, ('orig', 'f_s'))),
        cross=dict(log_cross=camp(per_pair, ('cross', 'log_cross')),
                   log_vis=camp(per_pair, ('cross', 'log_vis')),
                   log_kernel_cond=camp(per_pair, ('cross', 'log_kernel_cond')),
                   f_t=camp(per_pair, ('cross', 'f_t')),
                   f_s=camp(per_pair, ('cross', 'f_s'))),
        note='Decomposition: logL_cross = log(f_t f_s) + log(mean_visible_kernel); '
             'diagnostic only, fixed denominator, no GT selection',
    )
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(summary=summary, rows=per_pair), open(out, 'w'), indent=1)
    print(json.dumps(summary, indent=1))
    print('saved', out)


if __name__ == '__main__':
    main()
