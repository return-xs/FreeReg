"""Step-1 iteration: does a target-aware model beat the depth regime when its
decision thresholds are tuned without touching the test fold?

Nested GroupKFold: outer 5 folds by source image; inside each training fold a
3-fold split produces out-of-fold probabilities used to tune the policy
thresholds. Test folds are never used for tuning.
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

SRC = ['log_depth', 'depth_p95', 'n']
TGT = ['target_valid', 'coverage', 'tile_std', 'tile_med', 'free', 'occ',
       'inl_eig', 'inl_spread', 'render_best', 'render_margin', 'sparse_best',
       'sparse_margin', 'sup_best', 'edge_max', 'arm_frac']


def make_clf():
    return HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                          learning_rate=0.05, l2_regularization=1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = json.load(open(args.rows))
    groups = np.array([f"{r['ds']}|{r['scene']}|{r['query']}" for r in rows])
    yr = np.array([r['render_ok'] for r in rows], int)
    ys = np.array([r['sparse_ok'] for r in rows], int)
    X = np.nan_to_num(np.array([[r[f] for f in SRC + TGT] for r in rows], float))
    near = np.array([r['log_depth'] < 1.2 for r in rows])
    regime = np.where(near, yr, ys)
    ds_arr = np.array([r['ds'] for r in rows])

    def summarize(pred):
        return dict(rr=float(pred.mean()),
                    scannet=float(pred[ds_arr == 'scannet'].mean()),
                    kitti=float(pred[ds_arr == 'kitti'].mean()))

    res = {'regime': summarize(regime)}
    print('regime', res['regime'])

    def fit(tr, te, decisive=False):
        y = yr[tr]
        if decisive:
            m = yr[tr] != ys[tr]
            tr, y = tr[m], yr[tr][m]
        clf = make_clf().fit(X[tr], y)
        return clf.predict_proba(X[te])[:, 1]

    for name, decisive in (('model', False), ('decisive', True)):
        pred = np.zeros(len(rows), int)
        aucs = []
        thresholds = {}
        for tr, te in GroupKFold(n_splits=5).split(X, groups=groups):
            p_te = fit(tr, te, decisive)
            if (yr[te] != ys[te]).any():
                aucs.append(roc_auc_score(yr[te][yr[te] != ys[te]], p_te[yr[te] != ys[te]]))
            # inner out-of-fold probabilities on the training fold
            p_tr = np.zeros(len(tr))
            gtr = groups[tr]
            for itr, ite in GroupKFold(n_splits=3).split(X[tr], groups=gtr):
                p_tr[ite] = fit(tr[itr], tr[ite], decisive)
            # choose per-dataset override thresholds on the inner predictions
            th = {}
            for ds in ('scannet', 'kitti'):
                m = ds_arr[tr] == ds
                best = None
                for t in np.linspace(0.05, 0.95, 19):
                    # switch away from the regime default when the model's
                    # probability for the regime choice is below t
                    regime_ok = np.where(near[tr], yr[tr], ys[tr])
                    other_ok = np.where(near[tr], ys[tr], yr[tr])
                    use_other = (np.where(near[tr], p_tr, 1 - p_tr) < t)
                    pred_tr = np.where(use_other, other_ok, regime_ok)
                    score = pred_tr[m].mean() if m.any() else 0.0
                    best = max(best, (score, t)) if best is not None else (score, t)
                th[ds] = best[1]
            thresholds[ds] = thresholds.get(ds, []) + [th[ds]]
            # apply on the test fold
            pred_te = np.where(near[te], yr[te], ys[te])
            for ds in ('scannet', 'kitti'):
                m = ds_arr[te] == ds
                regime_ok = np.where(near[te], yr[te], ys[te])
                other_ok = np.where(near[te], ys[te], yr[te])
                use_other = (np.where(near[te], p_te, 1 - p_te) < th[ds])
                pred_te = np.where(m & use_other, other_ok,
                                   np.where(m, regime_ok, pred_te))
            pred[te] = pred_te
        res[name + '_override'] = summarize(pred)
        res[name + '_auc'] = float(np.mean(aucs)) if aucs else None
        res[name + '_thresholds'] = thresholds
        print(name, res[name + '_override'], 'AUC', res[name + '_auc'])
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
