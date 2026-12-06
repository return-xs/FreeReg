"""Per-pair dynamic weighting pilot for the three experts.

Theory hooks (all computable from cached scores):
  inverse-variance / Fisher weighting: w_e proportional to 1 / sigma_e^2
  robust scale: margin between the top two candidates is a per-pair noise proxy
  depth physics: monocular scale error |log s| inflates render-consistency variance
  binomial reliability: sparse inlier count gives sigma^2 ~ 1 / (n_inl + 1)
  calibrated log-opinion pool: p_e(correct) from a scene-disjoint logistic model,
  weights = log(p / (1 - p))

All rules are evaluated with scene-disjoint folds on ScanNet + KITTI-DC and then
frozen on the KITTI-Odometry and 3DMatch dumps.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def ranks(v, lower):
    x = np.asarray(v, float)
    if not lower:
        x = -x
    return rankdata(x, method='average') - 1.0


def pick_min(score, sparse):
    sp = np.asarray(sparse, float)
    return int(np.lexsort((np.arange(len(sp)), -sp, np.asarray(score)))[0])


def margins(r):
    if len(r['norm']) < 2:
        return 0.0, 0.0, 0.0
    n = np.sort(np.asarray(r['norm'], float))
    s = -np.sort(-np.asarray(r['sparse'], float))
    p = np.sort(np.asarray(r['plain'], float))
    m_n = (n[1] - n[0]) / (abs(n[0]) + 1e-6)
    m_s = (s[0] - s[1]) / (abs(s[0]) + 1.0)
    m_p = (p[1] - p[0]) / (abs(p[0]) + 1e-6)
    return m_n, m_s, m_p


def features(r):
    rn = ranks(r['norm'], True)
    rs = ranks(r['sparse'], False)
    rp = ranks(r['plain'], True)
    i_n, i_s, i_p = int(np.argmin(rn)), int(np.argmax(rs)), int(np.argmin(rp))
    m_n, m_s, m_p = margins(r)
    sup = np.asarray(r['sup'], float)
    scale = np.asarray(r['scale'], float)
    # rank correlation between the two leading experts
    a, b = -rn, rs
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else 0.0
    n = len(r['ok'])
    pdisp = np.asarray(r.get('plain_disp', [0.0] * n), float)
    pcov = np.asarray(r.get('plain_cov', [-1.0] * n), float)
    ndisp = np.asarray(r.get('norm_disp', [0.0] * n), float)
    ncov = np.asarray(r.get('norm_cov', [-1.0] * n), float)
    ntiles = np.asarray(r.get('norm_tiles', [0] * n), float)
    return dict(
        rn=rn, rs=rs, rp=rp, i_n=i_n, i_s=i_s, i_p=i_p,
        scale_all=np.asarray(r.get('scale', [1.0] * n), float),
        sparse_all=np.asarray(r['sparse'], float),
        pdisp=pdisp, pcov=pcov, ndisp=ndisp, ncov=ncov, ntiles=ntiles,
        m_n=m_n, m_s=m_s, m_p=m_p,
        agree=float(i_n == i_s),
        corr=corr,
        scale_err=float(abs(np.log(max(scale[i_n], 1e-6)))),
        scale_min=float(np.min(np.abs(np.log(np.maximum(scale, 1e-6))))),
        n_inl=float(r['sparse'][i_s]),
        sup=float(sup[i_s]),
        log_depth=float(r['log_depth']),
        ok=np.asarray(r['ok'], int),
    )


def score_rule(f, rule, params):
    rn, rs, rp = f['rn'], f['rs'], f['rp']
    if rule == 'fixed':
        if f['log_depth'] < 1.2:
            s = 0.7 * rn + 0.3 * rp
        else:
            s = 0.5 * rn + 0.5 * rs - 0.02 * np.log1p(np.asarray(params['sup_all']))
        return pick_min(s, params['sparse_all'])
    if rule == 'sparse':
        return int(np.argmax(params['sparse_all']))
    if rule == 'norm':
        return int(np.argmin(rn))
    if rule == 'plain':
        return int(np.argmin(rp))
    if rule == 'margin_inv':
        eps = params['eps']
        w_n, w_s = 1.0 / (f['m_n'] + eps), 1.0 / (f['m_s'] + eps)
        s = w_n * rn + w_s * rs
        return pick_min(s, params['sparse_all'])
    if rule == 'margin_np':
        eps = params['eps']
        w_n, w_p = 1.0 / (f['m_n'] + eps), 1.0 / (f['m_p'] + eps)
        s = w_n * rn + w_p * rp
        return pick_min(s, params['sparse_all'])
    if rule == 'smooth':
        t, tau = params['t'], params['tau']
        a = 1.0 / (1.0 + np.exp(-(f['log_depth'] - t) / tau))
        sn = 0.7 * rn + 0.3 * rp
        sf = 0.5 * rn + 0.5 * rs - 0.02 * np.log1p(np.asarray(params['sup_all']))
        return pick_min((1 - a) * sn + a * sf, params['sparse_all'])
    if rule == 'cand_invvar':
        c, eps = params['c'], params['eps']
        sn = (f['ndisp'] ** 2 / np.maximum(f['ntiles'], 1.0)
              + (c * np.abs(np.log(np.maximum(f['scale_all'], 1e-6)))) ** 2 + eps)
        if f['log_depth'] < 1.2:
            sp = f['pdisp'] ** 2 / 16.0 + eps
            return pick_min(rn / sn + rp / sp, params['sparse_all'])
        ss = 1.0 / (f['sparse_all'] + 1.0) + eps
        return pick_min(rn / sn + rs / ss, params['sparse_all'])
    if rule == 'invvar':
        c, d, eps = params['c'], params['d'], params['eps']
        tiles = max(f['ntiles'][f['i_n']], 1.0)
        sig_n = f['ndisp'][f['i_n']] ** 2 / tiles + (c * f['scale_err']) ** 2
        cov = f['ncov'][f['i_n']]
        if cov >= 0:
            sig_n *= 1.0 + d * max(0.0, 0.5 - cov)
        sig_n += eps
        if f['log_depth'] < 1.2:
            sig_p = f['pdisp'][f['i_p']] ** 2 / 16.0 + eps
            s = rn / sig_n + rp / sig_p
        else:
            sig_s = 1.0 / (f['n_inl'] + 1.0) + eps
            s = rn / sig_n + rs / sig_s
        return pick_min(s, params['sparse_all'])
    if rule == 'physics':
        c, eps = params['c'], params['eps']
        sig_n2 = f['m_n'] ** 2 + (c * f['scale_err']) ** 2 + eps
        sig_s2 = f['m_s'] ** 2 + 1.0 / (f['n_inl'] + 1.0) + eps
        s = rn / sig_n2 + rs / sig_s2
        return pick_min(s, params['sparse_all'])
    if rule == 'calib':
        w_n, w_s = params['w_n'], params['w_s']
        s = w_n * rn + w_s * rs
        return pick_min(s, params['sparse_all'])
    raise ValueError(rule)


def calib_features(f):
    return np.array([f['m_n'], f['m_s'], f['scale_err'], f['scale_min'],
                     np.log1p(f['n_inl']), f['sup'], f['agree'], f['corr'],
                     f['log_depth']])


def eval_rows(rows, pick_fn):
    ok = 0
    per = {}
    for r in rows:
        f = features(r)
        i = pick_fn(r, f)
        hit = int(f['ok'][i])
        ok += hit
        per.setdefault(r['ds'], []).append(hit)
    return ok / len(rows), {k: float(np.mean(v)) for k, v in per.items()}, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--extra', default='', help='comma list of extra row dumps for frozen tests')
    ap.add_argument('--out', required=True)
    ap.add_argument('--subset', choices=['all', 'near', 'far'], default='all',
                    help='restrict rows by the frozen depth regime')
    args = ap.parse_args()
    def keep(r):
        if args.subset == 'near':
            return r['log_depth'] < 1.2
        if args.subset == 'far':
            return r['log_depth'] >= 1.2
        return True

    rows = [r for r in json.load(open(ROOT / args.rows)) if keep(r)]
    extra = []
    for p in filter(None, args.extra.split(',')):
        extra.append([r for r in json.load(open(ROOT / p)) if keep(r)])
    feats = [features(r) for r in rows]
    groups = np.array([r['scene'] for r in rows])
    ds = np.array([r['ds'] for r in rows])
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(rows)), groups=groups))
    res = {}

    def run_fixed(name, rule, params):
        acc, per, n = eval_rows(rows, lambda r, f: score_rule(
            f, rule, dict(params, sup_all=r['sup'], sparse_all=r['sparse'])))
        res[name] = dict(all=acc, per_ds=per, n=n)
        print(name, res[name])

    run_fixed('fixed', 'fixed', {})
    run_fixed('sparse', 'sparse', {})
    run_fixed('norm', 'norm', {})
    run_fixed('plain', 'plain', {})
    for eps in (0.01, 0.05, 0.1, 0.2, 0.5):
        run_fixed(f'margin_inv_eps{eps}', 'margin_inv', {'eps': eps})
    for c in (0.5, 1.0, 2.0, 4.0):
        for eps in (0.01, 0.05, 0.1):
            run_fixed(f'physics_c{c}_eps{eps}', 'physics', {'c': c, 'eps': eps})

    for t in (1.0, 1.2, 1.4, 1.6):
        for tau in (0.1, 0.2, 0.4):
            run_fixed(f'smooth_t{t}_tau{tau}', 'smooth',
                      {'t': t, 'tau': tau})
    for c in (0.5, 1.0, 2.0, 4.0):
        for d in (0.0, 2.0):
            for eps in (0.01, 0.05, 0.1):
                run_fixed(f'invvar_c{c}_d{d}_e{eps}', 'invvar',
                          {'c': c, 'd': d, 'eps': eps})

    # scene-disjoint selection of the margin-inverse epsilon (no test-scene leakage)
    grid = (0.01, 0.05, 0.1, 0.2, 0.5, 1.0)
    for kind, rule in (('far', 'margin_inv'), ('near', 'margin_np')):
        if not rows:
            continue
        pred = np.zeros(len(rows), int)
        picks = []
        for tr, te in folds:
            best = (-1, None)
            for eps in grid:
                h = 0
                for i in tr:
                    r = rows[i]
                    j = score_rule(feats[i], rule, dict(eps=eps, sparse_all=r['sparse']))
                    h += int(feats[i]['ok'][j])
                if h / len(tr) > best[0]:
                    best = (h / len(tr), eps)
            picks.append(best[1])
            for i in te:
                r = rows[i]
                j = score_rule(feats[i], rule, dict(eps=best[1], sparse_all=r['sparse']))
                pred[i] = feats[i]['ok'][j]
        acc = float(pred.mean())
        res[f'oof_{rule}'] = dict(all=acc, per_ds={d: float(pred[ds == d].mean())
                                                   for d in set(ds)}, n=len(rows),
                                    eps_per_fold=picks)
        print(f'oof_{rule}', res[f'oof_{rule}'])
    for c in (0.5, 1.0, 2.0, 4.0):
        for eps in (0.01, 0.05, 0.1):
            run_fixed(f'cand_invvar_c{c}_e{eps}', 'cand_invvar', {'c': c, 'eps': eps})
    cand_grid = [(c, eps) for c in (0.5, 1.0, 2.0, 4.0) for eps in (0.01, 0.05, 0.1)]
    pred = np.zeros(len(rows), int)
    picks = []
    for tr, te in folds:
        best = (-1, None)
        for (c, eps) in cand_grid:
            h = 0
            for i in tr:
                j = score_rule(feats[i], 'cand_invvar', dict(c=c, eps=eps,
                                                             sparse_all=rows[i]['sparse']))
                h += int(feats[i]['ok'][j])
            if h / len(tr) > best[0]:
                best = (h / len(tr), (c, eps))
        picks.append(best[1])
        for i in te:
            j = score_rule(feats[i], 'cand_invvar', dict(c=best[1][0], eps=best[1][1],
                                                         sparse_all=rows[i]['sparse']))
            pred[i] = feats[i]['ok'][j]
    res['oof_cand_invvar'] = dict(all=float(pred.mean()),
                                  per_ds={d: float(pred[ds == d].mean()) for d in set(ds)},
                                  n=len(rows), params_per_fold=picks)
    print('oof_cand_invvar', res['oof_cand_invvar'])
    sm_grid = [(t, tau) for t in (1.0, 1.2, 1.4, 1.6) for tau in (0.1, 0.2, 0.4)]
    pred = np.zeros(len(rows), int)
    picks = []
    for tr, te in folds:
        best = (-1, None)
        for (t, tau) in sm_grid:
            h = 0
            for i in tr:
                j = score_rule(feats[i], 'smooth', dict(t=t, tau=tau,
                                                        sup_all=rows[i]['sup'],
                                                        sparse_all=rows[i]['sparse']))
                h += int(feats[i]['ok'][j])
            if h / len(tr) > best[0]:
                best = (h / len(tr), (t, tau))
        picks.append(best[1])
        for i in te:
            j = score_rule(feats[i], 'smooth', dict(t=best[1][0], tau=best[1][1],
                                                    sup_all=rows[i]['sup'],
                                                    sparse_all=rows[i]['sparse']))
            pred[i] = feats[i]['ok'][j]
    res['oof_smooth'] = dict(all=float(pred.mean()),
                             per_ds={d: float(pred[ds == d].mean()) for d in set(ds)},
                             n=len(rows), params_per_fold=picks)
    print('oof_smooth', res['oof_smooth'])
    inv_grid = [(c, d, eps) for c in (0.5, 1.0, 2.0, 4.0)
                for d in (0.0, 2.0) for eps in (0.01, 0.05, 0.1)]
    pred = np.zeros(len(rows), int)
    picks = []
    for tr, te in folds:
        best = (-1, None)
        for (c, d, eps) in inv_grid:
            h = 0
            for i in tr:
                j = score_rule(feats[i], 'invvar', dict(c=c, d=d, eps=eps,
                                                        sparse_all=rows[i]['sparse']))
                h += int(feats[i]['ok'][j])
            if h / len(tr) > best[0]:
                best = (h / len(tr), (c, d, eps))
        picks.append(best[1])
        for i in te:
            j = score_rule(feats[i], 'invvar', dict(c=best[1][0], d=best[1][1],
                                                    eps=best[1][2],
                                                    sparse_all=rows[i]['sparse']))
            pred[i] = feats[i]['ok'][j]
    res['oof_invvar'] = dict(all=float(pred.mean()),
                             per_ds={d: float(pred[ds == d].mean()) for d in set(ds)},
                             n=len(rows), params_per_fold=picks)
    print('oof_invvar', res['oof_invvar'])

    # calibrated log-opinion pool, scene-disjoint
    X = np.array([calib_features(f) for f in feats])
    ok_n = np.array([f['ok'][f['i_n']] for f in feats])
    ok_s = np.array([f['ok'][f['i_s']] for f in feats])
    pred = np.zeros(len(rows), int)
    for tr, te in folds:
        clf_n = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf_s = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf_n.fit(X[tr], ok_n[tr])
        clf_s.fit(X[tr], ok_s[tr])
        p_n = clf_n.predict_proba(X[te])[:, 1]
        p_s = clf_s.predict_proba(X[te])[:, 1]
        for j, i in enumerate(te):
            w_n = np.log(max(p_n[j], 1e-6) / max(1 - p_n[j], 1e-6))
            w_s = np.log(max(p_s[j], 1e-6) / max(1 - p_s[j], 1e-6))
            # floor the weights so a single expert cannot dominate completely
            w_n, w_s = max(w_n, 0.05), max(w_s, 0.05)
            r = rows[i]
            s = w_n * feats[i]['rn'] + w_s * feats[i]['rs']
            pred[i] = feats[i]['ok'][pick_min(s, r['sparse'])]
    res['calib_logpool'] = dict(all=float(pred.mean()),
                                per_ds={d: float(pred[ds == d].mean()) for d in set(ds)},
                                n=len(rows))
    print('calib_logpool', res['calib_logpool'])

    # frozen test: fit on all rows of the main dump, evaluate extra dumps
    clf_n = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf_s = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf_n.fit(X, ok_n)
    clf_s.fit(X, ok_s)
    for name, erows in zip(filter(None, args.extra.split(',')), extra):
        eok = ephys = emarg = 0
        for r in erows:
            f = features(r)
            p_n = clf_n.predict_proba(calib_features(f)[None])[0, 1]
            p_s = clf_s.predict_proba(calib_features(f)[None])[0, 1]
            w_n = max(np.log(max(p_n, 1e-6) / max(1 - p_n, 1e-6)), 0.05)
            w_s = max(np.log(max(p_s, 1e-6) / max(1 - p_s, 1e-6)), 0.05)
            i = pick_min(w_n * f['rn'] + w_s * f['rs'], r['sparse'])
            eok += int(f['ok'][i])
            i_ph = score_rule(f, 'physics', dict(c=4.0, eps=0.05,
                                                 sparse_all=r['sparse']))
            ephys += int(f['ok'][i_ph])
            i_mg = score_rule(f, 'margin_inv', dict(eps=0.1, sparse_all=r['sparse']))
            emarg += int(f['ok'][i_mg])
        acc, per, n = eval_rows(erows, lambda r, f: score_rule(
            f, 'fixed', dict(sup_all=r['sup'], sparse_all=r['sparse'])))
        res[f'frozen_{name}'] = dict(calib=float(eok / len(erows)),
                                     physics=float(ephys / len(erows)),
                                     margin_inv=float(emarg / len(erows)),
                                     fixed=acc, per_ds=per, n=n)
        print('frozen', name, res[f'frozen_{name}'])
    (ROOT / args.out).write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
