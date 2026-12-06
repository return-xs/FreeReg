"""Step 1 evaluation: source-image-disjoint reliability model.

Compares, on the same pairs:
  fixed render / fixed sparse
  depth-regime switch (current router)
  domain-fixed (indoor render, outdoor sparse; diagnostic upper reference)
  source-only model     (depth statistics only)
  target-aware model    (adds target-side cues: coverage, tile dispersion,
                         free-space violation, occlusion, inlier geometry)

GroupKFold is by (dataset, scene, query), so a source image never appears in
both train and test.
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC = ['log_depth', 'depth_p95', 'n']
TGT = ['target_valid', 'coverage', 'tile_std', 'tile_med', 'free', 'occ',
       'inl_eig', 'inl_spread', 'render_best', 'render_margin', 'sparse_best',
       'sparse_margin', 'sup_best', 'edge_max', 'arm_frac']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = json.load(open(args.rows))
    groups = np.array([f"{r['ds']}|{r['scene']}|{r['query']}" for r in rows])
    y_render = np.array([r['render_ok'] for r in rows], float)
    y_sparse = np.array([r['sparse_ok'] for r in rows], float)
    decisive = np.array([r['render_ok'] != r['sparse_ok'] for r in rows])

    def build(feats):
        X = np.array([[r[f] for f in feats] for r in rows], float)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def oof(feats, model='lr'):
        X = build(feats)
        p = np.zeros(len(rows))
        gkf = GroupKFold(n_splits=5)
        for tr, te in gkf.split(X, groups=groups):
            if model == 'lr':
                m = make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=3000, class_weight='balanced'))
            else:
                m = HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                                   learning_rate=0.05, l2_regularization=1.0)
            m.fit(X[tr], y_render[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        return p

    def route(p):
        return np.where(p >= 0.5, y_render, y_sparse)

    def report(name, pred, mask=None):
        m = np.ones(len(rows), bool) if mask is None else mask
        out = dict(n=int(m.sum()), rr=float(pred[m].mean()))
        for ds in ('scannet', 'kitti'):
            md = m & np.array([r['ds'] == ds for r in rows])
            out[ds] = float(pred[md].mean()) if md.any() else None
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()})
        return out

    res = {}
    res['render'] = report('fixed render', y_render)
    res['sparse'] = report('fixed sparse', y_sparse)
    regime = np.array([r['render_ok'] if r['log_depth'] < 1.2 else r['sparse_ok']
                       for r in rows])
    res['regime'] = report('depth regime', regime)
    dom = np.array([r['render_ok'] if r['ds'] == 'scannet' else r['sparse_ok']
                    for r in rows])
    res['domain_fixed'] = report('domain-fixed (diag)', dom)

    p_src = oof(SRC, 'lr')
    p_tgt = oof(SRC + TGT, 'lr')
    res['src_lr'] = report('source-only LR', route(p_src))
    res['tgt_lr'] = report('target-aware LR', route(p_tgt))
    p_src_g = oof(SRC, 'gb')
    p_tgt_g = oof(SRC + TGT, 'gb')
    res['src_gb'] = report('source-only GB', route(p_src_g))
    res['tgt_gb'] = report('target-aware GB', route(p_tgt_g))

    for name, p in (('src_lr', p_src), ('tgt_lr', p_tgt),
                    ('src_gb', p_src_g), ('tgt_gb', p_tgt_g)):
        res[name]['auc_decisive'] = float(roc_auc_score(y_render[decisive],
                                                        p[decisive]))
        print(name, 'AUC(decisive)', round(res[name]['auc_decisive'], 4),
              'n', int(decisive.sum()))
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
