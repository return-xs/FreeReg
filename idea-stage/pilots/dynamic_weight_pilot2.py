"""Corrected per-pair dynamic weighting pilot (v2).

Fixes over v1:
  - sparse expert's best candidate is argmax(sparse inliers), not argmax(rank)
    (v1 inverted it; 4939/4974 rows were affected)
  - every rule keeps the same expert pair per regime and the same support term
    as the fixed rule; only the weights change
  - weight vectors are normalised to sum to one, so the comparison is purely
    about the weight ratio
  - margin is used in the reliability direction (larger gap -> larger weight);
    the inverse direction is kept only as an explicitly labelled control
  - calibration is fitted separately for the near and far expert pairs and is
    saved/reloaded before the frozen test
  - development folds and frozen tests are reported separately; oracle and
    paired rescue/loss counts are included
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SUPPORT_W = 0.02


def ranks(v, lower):
    x = np.asarray(v, float)
    if not lower:
        x = -x
    return rankdata(x, method='average') - 1.0


def pick_min(score, sparse):
    sp = np.asarray(sparse, float)
    return int(np.lexsort((np.arange(len(sp)), -sp, np.asarray(score)))[0])


def prepare(r):
    rn = ranks(r['norm'], True)
    rs = ranks(r['sparse'], False)
    rp = ranks(r['plain'], True)
    i_n = int(np.argmin(rn))
    i_s = int(np.argmax(np.asarray(r['sparse'], float)))   # FIX: best sparse
    i_p = int(np.argmin(rp))
    n = len(r['ok'])

    def gap(v, lower):
        x = np.sort(np.asarray(v, float)) if lower else -np.sort(-np.asarray(v, float))
        if len(x) < 2:
            return 0.0
        return float((x[1] - x[0]) / (abs(x[0]) + 1e-6))

    def gap_sparse(v):
        x = -np.sort(-np.asarray(v, float))
        if len(x) < 2:
            return 0.0
        return float((x[0] - x[1]) / (abs(x[0]) + 1.0))

    sup = np.asarray(r['sup'], float)
    scale = np.asarray(r.get('scale', [1.0] * n), float)
    a, b = -rn, rs
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else 0.0
    return dict(
        rn=rn, rs=rs, rp=rp, i_n=i_n, i_s=i_s, i_p=i_p,
        m_n=gap(r['norm'], True), m_s=gap_sparse(r['sparse']),
        m_p=gap(r['plain'], True), agree=float(i_n == i_s), corr=corr,
        scale=scale, sup=sup, sparse=np.asarray(r['sparse'], float),
        norm_score=np.asarray(r['norm'], float),
        pdisp=np.asarray(r.get('plain_disp', [0.0] * n), float),
        pcov=np.asarray(r.get('plain_cov', [-1.0] * n), float),
        ndisp=np.asarray(r.get('norm_disp', [0.0] * n), float),
        ncov=np.asarray(r.get('norm_cov', [-1.0] * n), float),
        ntiles=np.asarray(r.get('norm_tiles', [0.0] * n), float),
        log_depth=float(r['log_depth']), ok=np.asarray(r['ok'], int),
        scene=r['scene'], ds=r['ds'])


def weights(f, rule, p, clfs=None):
    near = f['log_depth'] < 1.2
    if rule == 'invvar':
        c, d, eps = p['c'], p['d'], p['eps']
        tiles = max(f['ntiles'][f['i_n']], 1.0)
        sig_n = f['ndisp'][f['i_n']] ** 2 / tiles + (c * abs(np.log(max(f['scale'][f['i_n']], 1e-6)))) ** 2
        if f['ncov'][f['i_n']] >= 0:
            sig_n *= 1.0 + d * max(0.0, 0.5 - f['ncov'][f['i_n']])
        if f['ntiles'][f['i_n']] < 4 or f['norm_score'][f['i_n']] >= 10:
            sig_n = 1e6
        else:
            sig_n += eps
        if near:
            if f['pcov'][f['i_p']] < 0:
                sig_x = 1e6
            else:
                sig_x = f['pdisp'][f['i_p']] ** 2 / 16.0 + eps
        else:
            sig_x = 1.0 / (f['sparse'][f['i_s']] + 1.0) + eps
        w_n, w_x = 1.0 / sig_n, 1.0 / sig_x
    elif rule in ('margin_conf', 'margin_inv'):
        eps = p['eps']
        if rule == 'margin_conf':
            w_n, w_x = f['m_n'] + eps, (f['m_p'] if near else f['m_s']) + eps
        else:
            w_n = 1.0 / (f['m_n'] + eps)
            w_x = 1.0 / ((f['m_p'] if near else f['m_s']) + eps)
    elif rule == 'calib':
        clf_pair = clfs['near'] if near else clfs['far']
        if clf_pair is None:
            return 0.5, 0.5
        clf_n, clf_x = clf_pair
        x = np.array([[f['m_n'], f['m_p'] if near else f['m_s'], f['ncov'][f['i_n']],
                       np.log1p(f['sparse'][f['i_s']]), f['sup'][f['i_s']],
                       f['agree'], f['corr'], f['log_depth']]])
        p_n = clf_n.predict_proba(x)[0, 1]
        p_x = clf_x.predict_proba(x)[0, 1]
        w_n = max(np.log(max(p_n, 1e-6) / max(1 - p_n, 1e-6)), 0.05)
        w_x = max(np.log(max(p_x, 1e-6) / max(1 - p_x, 1e-6)), 0.05)
    else:
        raise ValueError(rule)
    z = w_n + w_x
    return (w_n / z, w_x / z) if z > 0 else (0.5, 0.5)


def score_pick(f, rule, p, clfs=None):
    near = f['log_depth'] < 1.2
    if rule == 'fixed':
        if near:
            s = 0.7 * f['rn'] + 0.3 * f['rp']
        else:
            s = 0.5 * f['rn'] + 0.5 * f['rs'] - SUPPORT_W * np.log1p(f['sup'])
    elif rule == 'smooth':
        a = 1.0 / (1.0 + np.exp(-(f['log_depth'] - p['t']) / p['tau']))
        sn = 0.7 * f['rn'] + 0.3 * f['rp']
        sf = 0.5 * f['rn'] + 0.5 * f['rs'] - SUPPORT_W * np.log1p(f['sup'])
        s = (1 - a) * sn + a * sf
    elif rule == 'hybrid':
        if near:
            s = 0.7 * f['rn'] + 0.3 * f['rp']
        else:
            w_n, w_s = weights(f, 'invvar', p)
            s = w_n * f['rn'] + w_s * f['rs'] - SUPPORT_W * np.log1p(f['sup'])
    elif rule == 'cand_invvar':
        c, eps = p['c'], p['eps']
        sn = (f['ndisp'] ** 2 / np.maximum(f['ntiles'], 1.0)
              + (c * np.abs(np.log(np.maximum(f['scale'], 1e-6)))) ** 2 + eps)
        bad_n = (f['ntiles'] < 4) | (f['norm_score'] >= 10)
        sn = np.where(bad_n, 1e6, sn)
        wn = 1.0 / sn
        if near:
            sx = np.where(f['pcov'] < 0, 1e6,
                          f['pdisp'] ** 2 / 16.0 + eps)
            wx = 1.0 / sx
            z = wn + wx
            s = wn / z * f['rn'] + wx / z * f['rp']
        else:
            sx = 1.0 / (f['sparse'] + 1.0) + eps
            wx = 1.0 / sx
            z = wn + wx
            s = wn / z * f['rn'] + wx / z * f['rs'] - SUPPORT_W * np.log1p(f['sup'])
    else:
        w_n, w_x = weights(f, rule, p, clfs)
        if near:
            s = w_n * f['rn'] + w_x * f['rp']
        else:
            s = w_n * f['rn'] + w_x * f['rs'] - SUPPORT_W * np.log1p(f['sup'])
    return pick_min(s, f['sparse'])


def calib_fit(feats, idx):
    out = {}
    for near in (True, False):
        sub = [i for i in idx if (feats[i]['log_depth'] < 1.2) == near]
        X = np.array([[feats[i]['m_n'],
                       feats[i]['m_p'] if near else feats[i]['m_s'],
                       feats[i]['ncov'][feats[i]['i_n']],
                       np.log1p(feats[i]['sparse'][feats[i]['i_s']]),
                       feats[i]['sup'][feats[i]['i_s']],
                       feats[i]['agree'], feats[i]['corr'],
                       feats[i]['log_depth']] for i in sub])
        y_n = np.array([feats[i]['ok'][feats[i]['i_n']] for i in sub])
        y_x = np.array([feats[i]['ok'][feats[i]['i_p'] if near else feats[i]['i_s']]
                        for i in sub])
        key = 'near' if near else 'far'
        if len(set(y_n)) < 2 or len(set(y_x)) < 2:
            out[key] = None
            continue
        cn = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        cx = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        cn.fit(X, y_n)
        cx.fit(X, y_x)
        out[key] = (cn, cx)
    return out


def eval_feats(fl, rule, p, clfs=None):
    return int(sum(f['ok'][score_pick(f, rule, p, clfs)] for f in fl))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--extra', default='')
    ap.add_argument('--regime', choices=['all', 'near', 'far'], default='all')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    def keep(r):
        if args.regime == 'near':
            return r['log_depth'] < 1.2
        if args.regime == 'far':
            return r['log_depth'] >= 1.2
        return True

    rows = [r for r in json.load(open(ROOT / args.rows)) if keep(r)]
    feats = [prepare(r) for r in rows]
    groups = np.array([r['scene'] for r in rows])
    ds = np.array([r['ds'] for r in rows])
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(rows)), groups=groups))
    grids = {
        'fixed': [{}],
        'smooth': [dict(t=t, tau=tau) for t in (1.0, 1.2, 1.4, 1.6)
                   for tau in (0.1, 0.2, 0.4)],
        'invvar': [dict(c=c, d=d, eps=e) for c in (0.5, 1.0, 2.0, 4.0)
                   for d in (0.0, 2.0) for e in (0.01, 0.05, 0.1)],
        'margin_conf': [dict(eps=e) for e in (0.01, 0.05, 0.1, 0.2, 0.5)],
        'margin_inv': [dict(eps=e) for e in (0.01, 0.05, 0.1, 0.2, 0.5)],
        'cand_invvar': [dict(c=c, eps=e) for c in (0.5, 1.0, 2.0, 4.0)
                        for e in (0.01, 0.05, 0.1)],
        'hybrid': [dict(c=c, d=d, eps=e) for c in (0.5, 1.0, 2.0, 4.0)
                   for d in (0.0, 2.0) for e in (0.01, 0.05, 0.1)],
    }
    fams = list(grids) + ['calib']
    res = dict(n=len(rows), regime=args.regime, dev={}, frozen={})
    # oracle and fixed counts
    res['oracle'] = int(sum(1 for f in feats if f['ok'].any()))
    res['fixed'] = eval_feats(feats, 'fixed', {})

    for fam in fams:
        pred = np.zeros(len(rows), int)
        sel_idx = np.zeros(len(rows), int)
        picks = []
        for tr, te in folds:
            tr = list(tr)
            te = list(te)
            if fam == 'calib':
                clfs = calib_fit(feats, tr)
                params = {}
            else:
                best = (-1, None)
                sel = [i for i in tr if fam != 'hybrid' or feats[i]['log_depth'] >= 1.2]
                if not sel:
                    sel = tr
                for p in grids[fam]:
                    h = eval_feats([feats[i] for i in sel], fam, p)
                    if h / len(sel) > best[0]:
                        best = (h / len(sel), p)
                params, clfs = best[1], None
            picks.append(params)
            for i in te:
                if fam == 'calib':
                    j = score_pick(feats[i], 'calib', {}, clfs)
                else:
                    j = score_pick(feats[i], fam, params)
                sel_idx[i] = j
                pred[i] = feats[i]['ok'][j]
        resc = int(sum(1 for i in range(len(rows))
                       if pred[i] and not feats[i]['ok'][score_pick(feats[i], 'fixed', {})]))
        lost = int(sum(1 for i in range(len(rows))
                       if feats[i]['ok'][score_pick(feats[i], 'fixed', {})] and not pred[i]))
        res['dev'][fam] = dict(acc=float(pred.mean()), picks=picks,
                               picks_idx=sel_idx.tolist(),
                               rescue=resc, loss=lost, net=resc - lost,
                               per_ds={d: float(pred[ds == d].mean()) for d in set(ds)})
        print('dev', fam, {k: res['dev'][fam][k] for k in ('acc', 'rescue', 'loss', 'net')})

    # frozen: mode of fold-selected params; calibration fitted on all dev rows
    extras = [p for p in args.extra.split(',') if p]
    for path in extras:
        erows = [r for r in json.load(open(ROOT / path)) if keep(r)]
        efeats = [prepare(r) for r in erows]
        out = dict(n=len(erows), fixed=eval_feats(efeats, 'fixed', {}),
                   picks_idx={})
        for fam in fams:
            if fam == 'calib':
                clfs = calib_fit(feats, list(range(len(rows))))
                blob = pickle.dumps(clfs)
                clfs2 = pickle.loads(blob)
                # reload consistency check on five rows
                for i in range(min(5, len(efeats))):
                    a = score_pick(efeats[i], 'calib', {}, clfs)
                    b = score_pick(efeats[i], 'calib', {}, clfs2)
                    assert a == b, 'calibration reload mismatch'
                idxs = [score_pick(efeats[i], 'calib', {}, clfs2) for i in range(len(erows))]
            elif fam == 'fixed':
                idxs = [score_pick(efeats[i], 'fixed', {}) for i in range(len(erows))]
            else:
                from collections import Counter
                cnt = Counter(json.dumps(p, sort_keys=True)
                              for p in res['dev'][fam]['picks'])
                params = json.loads(cnt.most_common(1)[0][0])
                idxs = [score_pick(efeats[i], fam, params) for i in range(len(erows))]
            out[fam] = int(sum(efeats[i]['ok'][idxs[i]] for i in range(len(erows))))
            out['picks_idx'][fam] = idxs
        res['frozen'][Path(path).stem] = out
        print('frozen', Path(path).stem, out)
    (ROOT / args.out).write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
