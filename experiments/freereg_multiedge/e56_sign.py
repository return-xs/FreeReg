"""E56f: sign-stratified MSE attribution and bias-aware fusion prediction.

Reviewer 01a26a6a: (a) the "simplified" sqrt((1+rho)/2) rule holds only for
equal weights, equal variances and zero bias; (b) the share of *samples* with
opposite-sign errors is not the share of the *MSE improvement* they cause;
(c) several pairs are the same scene, so a pair-level leave-one-out is not a
scene-level one.

This script recomputes, on the stored offsets:
  - per-scene breakdown of the "both detect" samples,
  - the MSE improvement split by same/opposite sign,
  - the bias-aware prediction
        MSE_f = a^2 MSE1 + (1-a)^2 MSE2 + 2a(1-a)(rho s1 s2 + mu1 mu2)
    with MSE_i = s_i^2 + mu_i^2 (mean signed error as mu).
"""
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_multiedge.common import pair_meta  # noqa: E402

SCENE = {0: 'mit_76', 1: 'hotel_umd', 2: 'brown_cogsci_1', 3: 'brown_cs_2',
         4: 'hotel_umd', 5: 'scene0457_01', 6: 'scene0457_01'}


def load():
    return json.load(open('experiments/freereg_multiedge/e56_channels.json'))


def both(data, ty, a, b):
    """(pair, scene, ea, eb) for samples where both channels fire."""
    out = []
    for o in data:
        pi = o['pair']
        for r in o['rows']:
            if r['type'] != ty:
                continue
            if r['ch'][a][1] >= 1 and r['ch'][b][1] >= 1:
                out.append((pi, SCENE[pi], r['ch'][a][0], r['ch'][b][0]))
    return out


def stats(rows, alpha=0.5):
    pi = np.array([r[0] for r in rows])
    sc = np.array([r[1] for r in rows])
    ea = np.array([r[2] for r in rows])
    eb = np.array([r[3] for r in rows])
    ef = alpha * ea + (1 - alpha) * eb
    return pi, sc, ea, eb, ef


def report(ty, a, b):
    rows = both(load(), ty, a, b)
    if len(rows) < 20:
        return
    pi, sc, ea, eb, ef = stats(rows)
    print('\n[%s] %s+%s  n=%d  scenes=%s' % (ty, a, b, len(rows),
                                             {s: int((sc == s).sum()) for s in sorted(set(sc))}))
    # sample share vs MSE-improvement share, opposite vs same sign
    opp = np.sign(ea) != np.sign(eb)
    imp = ea ** 2 - ef ** 2
    tot = imp.sum()
    print('  opposite-sign samples %.0f%%  -> share of MSE improvement %.0f%%'
          % (100 * opp.mean(), 100 * imp[opp].sum() / max(tot, 1e-12)))
    print('  same-sign   samples %.0f%%  -> share %.0f%% (mean per-sample improvement %+.2f px^2)'
          % (100 * (~opp).mean(), 100 * imp[~opp].sum() / max(tot, 1e-12),
             imp[~opp].mean()))
    # per scene
    print('  per scene: n / rms_a / rms_b / rms_fused / improvement')
    for s in sorted(set(sc)):
        k = sc == s
        if k.sum() < 10:
            continue
        print('    %-14s n=%4d  %.2f / %.2f / %.2f  %+.2f px^2' % (
            s, k.sum(), np.sqrt(np.mean(ea[k] ** 2)), np.sqrt(np.mean(eb[k] ** 2)),
            np.sqrt(np.mean(ef[k] ** 2)), (ea[k] ** 2 - ef[k] ** 2).mean()))
    # bias-aware prediction with inverse-MSE weights fitted on the other scenes
    print('  bias-aware prediction (weights from other scenes), observed vs pred:')
    for s in sorted(set(sc)):
        k = sc == s
        tr = ~k
        if k.sum() < 10 or tr.sum() < 30:
            continue
        m1 = np.mean(ea[tr] ** 2); m2 = np.mean(eb[tr] ** 2)
        mu1 = np.mean(ea[tr]); mu2 = np.mean(eb[tr])
        s1 = np.std(ea[tr]); s2 = np.std(eb[tr])
        rho = np.corrcoef(ea[tr], eb[tr])[0, 1] if s1 > 1e-9 and s2 > 1e-9 else 0.0
        al = m2 / (m1 + m2)
        pred = np.sqrt(al ** 2 * m1 + (1 - al) ** 2 * m2 +
                       2 * al * (1 - al) * (rho * s1 * s2 + mu1 * mu2))
        obs = np.sqrt(np.mean((al * ea[k] + (1 - al) * eb[k]) ** 2))
        print('    %-14s n=%4d  obs %.2f  pred %.2f  ratio %.2f' % (
            s, k.sum(), obs, pred, obs / max(pred, 1e-9)))


if __name__ == '__main__':
    for ty, a, b in [('sil', 'rgb', 'd3d'), ('crease', 'd3d', 'cldn'),
                     ('crease', 'd3n', 'cldn'), ('crease', 'rgb', 'd3d'),
                     ('contact', 'd3n', 'cldn')]:
        report(ty, a, b)
