"""Step 3: depth-range overlap analysis.

Median source depth does not overlap between ScanNet (near) and KITTI (far),
so the depth-regime rule can be a dataset classifier. This script looks for an
overlap along other depth statistics (p95 / max) and asks, inside the overlap:
  - is the expert preference explained by depth alone, or does the dataset
    (domain) still add information?
  - does a threshold fitted on one dataset transfer to the other on this
    stratum?
"""
import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = json.load(open(args.rows))
    ds = np.array([r['ds'] for r in rows])
    dec = np.array([r['render_ok'] != r['sparse_ok'] for r in rows])
    y = np.array([r['render_ok'] for r in rows], int)
    out = {}
    for feat in ('log_depth', 'depth_p95', 'target_valid', 'coverage'):
        v = np.array([r[feat] for r in rows])
        out[feat] = {d: [float(np.percentile(v[ds == d], q)) for q in (5, 50, 95)]
                     for d in ('scannet', 'kitti')}
        print(feat, out[feat])

    # overlap on depth_p95: from the KITTI 5th percentile to the ScanNet 95th
    p95 = np.array([r['depth_p95'] for r in rows])
    lo = np.percentile(p95[ds == 'kitti'], 5)
    hi = np.percentile(p95[ds == 'scannet'], 95)
    ov = (p95 >= lo) & (p95 <= hi)
    out['overlap'] = dict(lo=float(lo), hi=float(hi), n=int(ov.sum()),
                          scannet=int((ov & (ds == 'scannet')).sum()),
                          kitti=int((ov & (ds == 'kitti')).sum()))
    print('overlap', out['overlap'])
    for d in ('scannet', 'kitti'):
        m = ov & (ds == d) & dec
        out[f'overlap_{d}'] = dict(n_dec=int(m.sum()),
                                   render_win=float(y[m].mean()) if m.any() else None)
        print(d, out[f'overlap_{d}'])

    # does the dataset add information beyond depth inside the overlap?
    if ov.sum() > 30:
        Xd = np.stack([p95, np.array([r['log_depth'] for r in rows]),
                       np.array([r['target_valid'] for r in rows])], 1)[ov]
        Xd2 = np.column_stack([Xd, (ds[ov] == 'kitti').astype(float)])
        m = dec[ov]
        if m.sum() > 10 and (~m).sum() > 10:
            for name, X in (('depth', Xd), ('depth+domain', Xd2)):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                # in-sample AUC as a descriptive check
                clf.fit(X[m], y[ov][m])
                out[name] = dict(auc=float(roc_auc_score(y[ov][m], clf.predict_proba(X[m])[:, 1])))
                print(name, out[name])

    # threshold transfer on the overlap: fit log-depth threshold on one domain
    def acc_with(t, mask):
        pred = np.where(np.array([r['log_depth'] for r in rows])[mask] < t, y[mask],
                        1 - y[mask])  # careful below
        return None

    # simpler: for a candidate threshold t, accuracy = choose render if depth<t
    d = np.array([r['log_depth'] for r in rows])
    for src_ds, dst_ds in (('scannet', 'kitti'), ('kitti', 'scannet')):
        train = ov & (ds == src_ds) & dec
        if train.sum() < 10:
            continue
        t = np.linspace(0, 5, 51)
        accs = [np.where(d[train] < tt, y[train], 1 - y[train]).mean() for tt in t]
        best = t[int(np.argmax(accs))]
        test = ov & (ds == dst_ds) & dec
        if test.sum() >= 10:
            acc = np.where(d[test] < best, y[test], 1 - y[test]).mean()
            out[f'transfer_{src_ds}_to_{dst_ds}'] = dict(
                threshold=float(best), test_acc=float(acc), test_n=int(test.sum()),
                render_rate=float(y[test].mean()))
            print('transfer', src_ds, '->', dst_ds, out[f'transfer_{src_ds}_to_{dst_ds}'])
    json.dump(out, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
