"""Step-2 evaluation: does P(render) follow real breakage under interventions?

The model is trained on clean pairs with a source-image-disjoint split; the
same held-out fold is then predicted on the intervened versions of those pairs.
We ask:
  - when the render expert actually breaks (base ok -> variant wrong), does
    P(render) drop more than when it stays correct?
  - AUC of -delta P for predicting the break;
  - does the 0.5 decision beat the depth regime on the intervened pairs?
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

FE = ['log_depth', 'depth_p95', 'target_valid', 'coverage', 'tile_std',
      'tile_med', 'free', 'occ', 'inl_eig', 'inl_spread', 'render_best',
      'render_margin', 'sparse_best', 'sparse_margin', 'sup_best', 'edge_max',
      'arm_frac']


def X_of(rows):
    return np.nan_to_num(np.array([[r[f] for f in FE] for r in rows], float))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clean', required=True)
    ap.add_argument('--intervene', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    clean = json.load(open(args.clean))
    var = json.load(open(args.intervene))
    by = {(r['key'], r['variant']): r for r in var}
    keys = sorted({r['key'] for r in var})
    res = {}
    for variant in ('base', 'cloud30', 'occlude', 'srcdepth'):
        ps = {}
        for dsn in ('scannet', 'kitti'):
            crows = [r for r in clean if r['ds'] == dsn]
            vrows = {r['key']: r for r in var
                     if r['ds'] == dsn and r['variant'] == variant}
            groups = np.array([f"{r['scene']}|{r['query']}" for r in crows])
            for tr, te in GroupKFold(n_splits=5).split(np.zeros(len(crows)), groups=groups):
                clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                                     learning_rate=0.05, l2_regularization=1.0)
                clf.fit(X_of([crows[i] for i in tr]),
                        np.array([crows[i]['render_ok'] for i in tr], int))
                te_groups = {groups[i] for i in te}
                sel = [r for r in crows if f"{r['scene']}|{r['query']}" in te_groups]
                if sel:
                    prob = clf.predict_proba(X_of(sel))[:, 1]
                    for r, p in zip(sel, prob):
                        ps[('clean', r['key'])] = float(p)
                vsel = [r for k, r in vrows.items()
                        if f"{r['scene']}|{r['query']}" in te_groups]
                if vsel:
                    prob = clf.predict_proba(X_of(vsel))[:, 1]
                    for r, p in zip(vsel, prob):
                        ps[('var', r['key'])] = float(p)
        rows = []
        for k in keys:
            r = by.get((k, variant))
            if r is None or ('var', k) not in ps or ('clean', k) not in ps:
                continue
            base = [c for c in clean if c['key'] == k][0]
            brk = bool(base['render_ok'] and not r['render_ok'])
            rows.append((ps[('var', k)] - ps[('clean', k)], brk, r, base))
        d = np.array([x[0] for x in rows])
        b = np.array([x[1] for x in rows])
        out = dict(n=len(rows), breaks=int(b.sum()))
        if b.sum() > 0 and (~b).sum() > 0:
            out['auc_break'] = float(roc_auc_score(b, -d))
            out['dp_break'] = float(d[b].mean())
            out['dp_stay'] = float(d[~b].mean())
        dec_model, dec_regime = [], []
        for k in keys:
            if (k, variant) not in by or ('var', k) not in ps:
                continue
            r = by[(k, variant)]
            dec_model.append(r['render_ok'] if ps[('var', k)] >= 0.5 else r['sparse_ok'])
            dec_regime.append(r['render_ok'] if r['log_depth'] < 1.2 else r['sparse_ok'])
        out['acc_model'] = float(np.mean(dec_model))
        out['acc_regime'] = float(np.mean(dec_regime))
        res[variant] = out
        print(variant, {k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in out.items()})
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
