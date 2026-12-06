"""Fit and evaluate the dynamic router / matcher gate on the full-dataset pilot rows.

Scene-disjoint split (a scene is entirely train or test). The router predicts,
from scene-profile cues, which selector expert is likely correct; the matcher
gate predicts whether the dense matcher is needed at all.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EXPERTS = ['sparse', 'render', 'consensus', 'combo']
FEATS = ['log_depth', 'depth_p95', 'target_valid', 'edge_max', 'arm_frac',
         'render_best', 'render_margin', 'sparse_best', 'sparse_margin',
         'sup_best', 'n']


def split(rows, mod=5):
    """Scene-disjoint, stratified by dataset: each dataset contributes scenes
    to both train and test (KITTI has only 4 sequences, so 2/2)."""
    import hashlib
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r['ds'], set()).add(r['scene'])
    train = set()
    for ds, scenes in by_ds.items():
        scenes = sorted(scenes)
        h = int.from_bytes(hashlib.md5((ds + '|' + '|'.join(scenes)).encode()).digest()[:4], 'big')
        rng = np.random.RandomState(h % 10000)
        rng.shuffle(scenes)
        k = max(1, int(round(len(scenes) * 3 / 5)))
        k = min(k, len(scenes) - 1) if len(scenes) > 1 else 1
        train |= {ds + '|' + s for s in scenes[:k]}
    return train


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = json.load(open(args.rows))
    train_scenes = split(rows)
    X = np.asarray([[r[f] for f in FEATS] for r in rows], float)
    is_train = np.array([r['ds'] + '|' + r['scene'] in train_scenes for r in rows])
    print('pairs', len(rows), 'train', int(is_train.sum()), 'test', int((~is_train).sum()))
    y = {e: np.array([r['experts'][e]['ok'] for r in rows]) for e in EXPERTS}
    y_union = np.array([any(y[e][i] for e in EXPERTS) for i in range(len(rows))])
    models = {}
    for e in EXPERTS:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced'))
        m.fit(X[is_train], y[e][is_train])
        models[e] = m
    test = ~is_train
    P = np.stack([models[e].predict_proba(X)[:, 1] for e in EXPERTS], 1)
    pick = P.argmax(1)
    route_ok = np.array([y[EXPERTS[pick[i]]][i] for i in range(len(rows))])

    def report(mask, name):
        n = int(mask.sum())
        out = dict(n=n, router=float(route_ok[mask].mean()),
                   oracle=float(y_union[mask].mean()))
        for e in EXPERTS:
            out[e] = float(y[e][mask].mean())
        out['fr_pool_sparse'] = float(np.mean([rows[i]['fr_pool']['sparse_ok'] for i in np.where(mask)[0]]))
        out['fr_pool_render'] = float(np.mean([rows[i]['fr_pool']['render_ok'] for i in np.where(mask)[0]]))
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()})
        return out

    res = dict(test=report(test, 'test'), train=report(is_train, 'train'))
    res['test_by_ds'] = {}
    for ds in ('scannet', 'kitti'):
        mask = test & np.array([r['ds'] == ds for r in rows])
        if mask.any():
            res['test_by_ds'][ds] = report(mask, 'test-' + ds)

    # matcher gate: which pairs can only be solved with matcher edges?
    need = np.array([r['oracle_full'] and not r['oracle_fr'] for r in rows])
    print('matcher-only rescues', int(need.sum()), '/', len(rows))
    if need.sum() >= 20:
        g = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced'))
        g.fit(X[is_train], need[is_train])
        pn = g.predict_proba(X)[:, 1]
        auc = roc_auc_score(need[test], pn[test])
        order = np.argsort(-pn[test])
        k = int(np.ceil(0.95 * need[test].sum()))
        thr = pn[test][order[k - 1]] if k > 0 else 1.0
        call = pn[test] >= thr
        res['gate'] = dict(auc=float(auc), recall=float((call & need[test]).sum() / max(need[test].sum(), 1)),
                           call_rate=float(call.mean()), n_need=int(need[test].sum()))
        print('gate', {k: round(v, 3) if isinstance(v, float) else v for k, v in res['gate'].items()})
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
