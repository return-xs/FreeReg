"""Scale-error-aware render selection: plain vs scale-normalised scoring.

Rule: use the scale-normalised score when the estimated |log scale| exceeds a
threshold, otherwise the plain score. The threshold is tuned on scene-disjoint
training scenes and evaluated on held-out scenes.
"""
import argparse
import json

import numpy as np

from sklearn.model_selection import GroupKFold


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = json.load(open(args.rows))
    ok_p = np.array([r['ok_plain'] for r in rows], float)
    ok_n = np.array([r['ok_norm'] for r in rows], float)
    err = np.abs(np.log(np.array([r['scale'] for r in rows])))
    ds = np.array([r['ds'] for r in rows])
    groups = np.array([r['key'].split('|')[1] for r in rows])

    def summarize(pred):
        return dict(rr=float(pred.mean()),
                    scannet=float(pred[ds == 'scannet'].mean()),
                    kitti=float(pred[ds == 'kitti'].mean()))

    res = dict(plain=summarize(ok_p), norm=summarize(ok_n))
    print('plain', res['plain'])
    print('norm ', res['norm'])

    pred = np.zeros(len(rows))
    ths = []
    for tr, te in GroupKFold(n_splits=5).split(err.reshape(-1, 1), groups=groups):
        best = None
        for t in np.linspace(0, 1.0, 41):
            p = np.where(err[tr] > t, ok_n[tr], ok_p[tr])
            s = p.mean()
            best = max(best, (s, t)) if best is not None else (s, t)
        t = best[1]
        ths.append(float(t))
        pred[te] = np.where(err[te] > t, ok_n[te], ok_p[te])
    res['scale_aware'] = summarize(pred)
    res['thresholds'] = ths
    print('scale-aware', res['scale_aware'], 'thresholds', ths)

    # oracle over the two render variants and the sparse choice is not available
    # here; report the render-only oracle as a diagnostic
    res['oracle_render'] = summarize(np.maximum(ok_p, ok_n))
    print('oracle render', res['oracle_render'])
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
