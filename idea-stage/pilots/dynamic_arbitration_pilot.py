"""Offline arbitration rules on the saved per-candidate pilot scores.

Compares, under the same scene-disjoint split:
  fixed experts        render / sparse / consensus / combo
  regime switch        render indoors, sparse outdoors (depth threshold swept)
  disagreement rule    when the two experts disagree, trust the one with more
                       cross-source support (tie: render)
  unified rank score   alpha * rank(render) + (1-alpha) * rank(sparse), swept

Everything is per-pair and uses only inference-time quantities; GT is only the
success label.
"""
import argparse
import hashlib
import json

import numpy as np


def scene_split(rows):
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r['ds'], set()).add(r['scene'])
    train = set()
    for ds, scenes in by_ds.items():
        scenes = sorted(scenes)
        h = int.from_bytes(hashlib.md5((ds + '|' + '|'.join(scenes)).encode()).digest()[:4], 'big')
        rng = np.random.RandomState(h % 10000)
        rng.shuffle(scenes)
        k = min(max(1, int(round(len(scenes) * 3 / 5))), len(scenes) - 1)
        train |= {ds + '|' + s for s in scenes[:k]}
    return train


def eval_rule(rows, idx, picker):
    ok = [rows[i]['cands'][picker(rows[i])][3] for i in idx]
    return float(np.mean(ok))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = json.load(open(args.rows))
    train = scene_split(rows)
    tr = [i for i, r in enumerate(rows) if r['ds'] + '|' + r['scene'] in train]
    te = [i for i, r in enumerate(rows) if r['ds'] + '|' + r['scene'] not in train]
    print('train', len(tr), 'test', len(te))

    def fixed(name):
        return lambda r: r['picks'][name]

    res = {}
    for name in ('sparse', 'render', 'consensus', 'combo'):
        res[name] = dict(train=eval_rule(rows, tr, fixed(name)),
                         test=eval_rule(rows, te, fixed(name)))

    # regime switch on log depth
    best = None
    for t in np.linspace(0, 5, 26):
        rule = lambda r, t=t: r['picks']['render'] if r['log_depth'] < t else r['picks']['sparse']
        v = eval_rule(rows, tr, rule)
        if best is None or v > best[0]:
            best = (v, t)
    t = best[1]
    rule = lambda r, t=t: r['picks']['render'] if r['log_depth'] < t else r['picks']['sparse']
    res['regime_switch'] = dict(train=best[0], test=eval_rule(rows, te, rule), threshold=float(t))

    # disagreement -> higher support, tie render
    def arb(r):
        i, j = r['picks']['render'], r['picks']['sparse']
        if i == j:
            return i
        return i if r['cands'][i][2] >= r['cands'][j][2] else j
    res['disagree_support'] = dict(train=eval_rule(rows, tr, arb),
                                   test=eval_rule(rows, te, arb))

    # unified rank score
    def rank_pick(r, alpha):
        c = r['cands']
        n = len(c)
        rr = np.argsort(np.argsort([x[0] for x in c]))          # low render = low rank
        ss = np.argsort(np.argsort([-x[1] for x in c]))         # high sparse = low rank
        score = alpha * rr + (1 - alpha) * ss
        return int(np.argmin(score))
    best = None
    for alpha in np.linspace(0, 1, 21):
        v = eval_rule(rows, tr, lambda r, a=alpha: rank_pick(r, a))
        if best is None or v > best[0]:
            best = (v, alpha)
    a = best[1]
    res['rank_mix'] = dict(train=best[0], test=eval_rule(rows, te, lambda r: rank_pick(r, a)),
                           alpha=float(a))

    # per-dataset breakdown of the main rules
    res['by_ds'] = {}
    for ds in ('scannet', 'kitti'):
        te_ds = [i for i in te if rows[i]['ds'] == ds]
        tr_ds = [i for i in tr if rows[i]['ds'] == ds]
        res['by_ds'][ds] = dict(
            n_test=len(te_ds),
            render=eval_rule(rows, te_ds, fixed('render')),
            sparse=eval_rule(rows, te_ds, fixed('sparse')),
            combo=eval_rule(rows, te_ds, fixed('combo')),
            regime=eval_rule(rows, te_ds,
                             lambda r, t=t: r['picks']['render'] if r['log_depth'] < t else r['picks']['sparse']),
            rank_mix=eval_rule(rows, te_ds, lambda r: rank_pick(r, a)),
            oracle=float(np.mean([rows[i]['oracle_full'] for i in te_ds])))

    print(json.dumps({k: ({kk: round(vv, 4) if isinstance(vv, float) else vv
                           for kk, vv in v.items()} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1))
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
