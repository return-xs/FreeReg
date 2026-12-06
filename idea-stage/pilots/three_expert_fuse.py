"""Fuse the three experts at score level: plain render, scale-normalised render,
unified-edge sparse inliers (plus cross-source support).

Strategies evaluated with scene-disjoint folds:
  single experts
  rank fusion      w_n * rank(norm) + w_s * rank(sparse) + w_p * rank(plain)
  norm + support   score = norm - alpha * log(1 + support)
  regime + fusion  near: plain render; far: rank fusion of norm and sparse
"""
import argparse
import itertools
import json

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold


def ranks(v, lower_better):
    # average ranks so tied integer scores do not depend on list order
    x = np.asarray(v, dtype=float)
    if not lower_better:
        x = -x
    return rankdata(x, method='average') - 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = json.load(open(args.rows))
    groups = np.array([r['scene'] for r in rows])
    ds = np.array([r['ds'] for r in rows])
    near = np.array([r['log_depth'] < 1.2 for r in rows])
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(rows)), groups=groups))
    RP = [ranks(r['plain'], True) for r in rows]
    RN = [ranks(r['norm'], True) for r in rows]
    RS = [ranks(r['sparse'], False) for r in rows]

    def pick_min(i, scores):
        # same final tie-break as the application script: more sparse inliers,
        # then smaller candidate index
        sp = np.asarray(rows[i]['sparse'], float)
        return int(np.lexsort((np.arange(len(sp)), -sp, np.asarray(scores)))[0])

    def evaluate(picker, idx):
        return float(np.mean([rows[i]['ok'][picker(i)] for i in idx]))

    def single(signal, lower):
        def pick(i):
            v = rows[i][signal]
            return pick_min(i, v) if lower else int(np.argmax(v))
        return pick

    res = {}
    for name, sig, low in (('plain', 'plain', True), ('norm', 'norm', True), ('sparse', 'sparse', False)):
        p = single(sig, low)
        res[name] = dict(all=evaluate(p, range(len(rows))),
                         scannet=evaluate(p, [i for i in range(len(rows)) if ds[i] == 'scannet']),
                         kitti=evaluate(p, [i for i in range(len(rows)) if ds[i] == 'kitti']))
        print(name, res[name])

    # rank fusion grid
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.2), repeat=3)
            if abs(sum(w) - 1) < 1e-6]
    pred = np.zeros(len(rows))
    chosen = []
    for tr, te in folds:
        best = None
        for w in grid:
            score = 0.0
            for i in tr:
                r = rows[i]
                pred_i = pick_min(i, w[0] * RN[i] + w[1] * RS[i] + w[2] * RP[i])
                score += r['ok'][pred_i]
            score /= len(tr)
            best = max(best, (score, w)) if best is not None else (score, w)
        w = best[1]
        chosen.append([float(x) for x in w])
        for i in te:
            pred[i] = rows[i]['ok'][pick_min(i, w[0] * RN[i] + w[1] * RS[i] + w[2] * RP[i])]
    res['rank_fusion'] = dict(all=float(pred.mean()),
                              scannet=float(pred[ds == 'scannet'].mean()),
                              kitti=float(pred[ds == 'kitti'].mean()),
                              weights=chosen)
    print('rank_fusion', res['rank_fusion'])

    # norm + support
    pred = np.zeros(len(rows))
    alphas = []
    for tr, te in folds:
        best = None
        for a in np.linspace(0, 0.2, 21):
            s = 0.0
            for i in tr:
                r = rows[i]
                v = np.asarray(r['norm']) - a * np.log1p(np.asarray(r['sup']))
                s += r['ok'][pick_min(i, v)]
            s /= len(tr)
            best = max(best, (s, a)) if best is not None else (s, a)
        a = best[1]
        alphas.append(float(a))
        for i in te:
            r = rows[i]
            v = np.asarray(r['norm']) - a * np.log1p(np.asarray(r['sup']))
            pred[i] = r['ok'][pick_min(i, v)]
    res['norm_support'] = dict(all=float(pred.mean()),
                               scannet=float(pred[ds == 'scannet'].mean()),
                               kitti=float(pred[ds == 'kitti'].mean()), alphas=alphas)
    print('norm_support', res['norm_support'])

    # regime near plain / far rank fusion(norm, sparse)
    pred = np.zeros(len(rows))
    ws = []
    for tr, te in folds:
        best = None
        for w in np.linspace(0, 1, 11):
            s = 0.0
            for i in tr:
                r = rows[i]
                if near[i]:
                    pick = pick_min(i, r['plain'])
                else:
                    pick = pick_min(i, w * RN[i] + (1 - w) * RS[i])
                s += r['ok'][pick]
            s /= len(tr)
            best = max(best, (s, w)) if best is not None else (s, w)
        w = best[1]
        ws.append(float(w))
        for i in te:
            r = rows[i]
            if near[i]:
                pick = pick_min(i, r['plain'])
            else:
                pick = pick_min(i, w * RN[i] + (1 - w) * RS[i])
            pred[i] = r['ok'][pick]
    res['regime_fusion'] = dict(all=float(pred.mean()),
                                scannet=float(pred[ds == 'scannet'].mean()),
                                kitti=float(pred[ds == 'kitti'].mean()), w_far=ws)
    print('regime_fusion', res['regime_fusion'])

    # finer regime fusion: near mixes plain/norm; far mixes norm/sparse plus support
    pred = np.zeros(len(rows))
    params = []
    for tr, te in folds:
        best = None
        for wn in np.linspace(0, 1, 11):
            for wf in np.linspace(0, 1, 11):
                for a in (0.0, 0.005, 0.01, 0.02):
                    s = 0.0
                    for i in tr:
                        r = rows[i]
                        if near[i]:
                            pick = pick_min(i, wn * RN[i] + (1 - wn) * RP[i])
                        else:
                            pick = pick_min(i, wf * RN[i] + (1 - wf) * RS[i]
                                            - a * np.log1p(np.asarray(r['sup'])))
                        s += r['ok'][pick]
                    s /= len(tr)
                    best = max(best, (s, wn, wf, a)) if best is not None else (s, wn, wf, a)
        _, wn, wf, a = best
        params.append([float(wn), float(wf), float(a)])
        for i in te:
            r = rows[i]
            if near[i]:
                pick = pick_min(i, wn * RN[i] + (1 - wn) * RP[i])
            else:
                pick = pick_min(i, wf * RN[i] + (1 - wf) * RS[i]
                                - a * np.log1p(np.asarray(r['sup'])))
            pred[i] = r['ok'][pick]
    res['regime_fusion2'] = dict(all=float(pred.mean()),
                                 scannet=float(pred[ds == 'scannet'].mean()),
                                 kitti=float(pred[ds == 'kitti'].mean()),
                                 params=params,
                                 n=len(rows), n_sc=int((ds == 'scannet').sum()),
                                 n_ki=int((ds == 'kitti').sum()))
    print('regime_fusion2', res['regime_fusion2'])
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
