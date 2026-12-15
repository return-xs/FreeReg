"""E56 statistics: per-type channel errors, correlation, complement, fusion.

Definitions
  detected   peak statistic >= 95th percentile of the null distribution of the
             same statistic at control points -> 5 % false detections/location
             for EVERY channel (the fixed false-positive budget)
  offset     signed distance (px) from the reference edge to the channel peak
  rho        Pearson correlation of the signed offsets of two channels on the
             samples both detect (this is the quantity in
             RMS_fusion / RMS_single = sqrt((1+rho)/2))
  complement P(|e_A| > T and |e_B| <= T)
"""
import itertools
import json
import sys

import numpy as np

T = 1.5          # px: "a channel is right" tolerance
BORDER = 10.0


def load(path='experiments/freereg_multiedge/e56_channels.json'):
    return json.load(open(path))


def table(data, types=('sil', 'crease', 'contact'), chs=None):
    rows = [r for o in data for r in o['rows']]
    chs = chs or list(rows[0]['ch'].keys())
    out = {}
    for ty in types + ('all',):
        sel = rows if ty == 'all' else [r for r in rows if r['type'] == ty]
        sel = [r for r in sel if BORDER <= r['u'] < 640 - BORDER
               and BORDER <= r['v'] < 480 - BORDER]
        if not sel:
            continue
        d = {}
        for c in chs:
            off = np.array([r['ch'][c][2] for r in sel])   # nearest significant peak
            z = np.array([r['ch'][c][1] for r in sel])
            det = z >= 1.0
            d[c] = dict(n=len(sel), det=float(det.mean()),
                        bias=float(np.median(off[det])) if det.any() else None,
                        rms=float(np.sqrt(np.mean(off[det] ** 2))) if det.any() else None,
                        far=float(np.mean(np.abs(off[det]) > T)) if det.any() else None)
        out[ty] = d
    return out


OI = 0    # 0 = global argmax (unbiased), 2 = nearest significant peak


def pair_stats(rows, a, b):
    sel = [r for r in rows if r['ch'][a][1] >= 1 and r['ch'][b][1] >= 1]
    if len(sel) < 10:
        return None
    xa = np.array([r['ch'][a][OI] for r in sel])
    xb = np.array([r['ch'][b][OI] for r in sel])
    rho = float(np.corrcoef(xa, xb)[0, 1]) if xa.std() > 1e-9 and xb.std() > 1e-9 else float('nan')
    # within-edge (bias removed)
    ea = np.array([r['comp'] for r in sel])
    xa0 = xa - np.array([np.median(xa[ea == e]) if (ea == e).any() else 0 for e in ea])
    xb0 = xb - np.array([np.median(xb[ea == e]) if (ea == e).any() else 0 for e in ea])
    rho0 = float(np.corrcoef(xa0, xb0)[0, 1]) if xa0.std() > 1e-9 and xb0.std() > 1e-9 else float('nan')
    fa = np.abs(xa) > T
    fb = np.abs(xb) > T
    compA = float(np.mean(~fa & fb))     # B fails, A right
    compB = float(np.mean(fa & ~fb))     # A fails, B right
    both_bad = float(np.mean(fa & fb))
    sd_a, sd_b = float(xa.std()), float(xb.std())
    ratio = float(np.sqrt((1 + rho) / 2)) if np.isfinite(rho) else float('nan')
    return dict(n=len(sel), rho=rho, rho_within=rho0, rms_a=float(np.sqrt(np.mean(xa**2))),
                rms_b=float(np.sqrt(np.mean(xb**2))),
                sd_a=sd_a, sd_b=sd_b, pred=ratio,
                compA=compA, compB=compB, both_bad=both_bad,
                frac_a_far=float(fa.mean()), frac_b_far=float(fb.mean()))


def fusion_test(rows, chs, weights):
    """Weighted mean of the detected channels; returns rms and coverage."""
    errs, n_used, per = [], 0, []
    for r in rows:
        num, den, oks = 0.0, 0.0, []
        for c in chs:
            if r['ch'][c][1] >= 1.0:
                w = weights.get(c, 0.0)
                if w <= 0:
                    continue
                num += w * r['ch'][c][0]
                den += w
                oks.append(r['ch'][c][0])
        if den <= 0:
            continue
        per.append(num / den)
        n_used += 1
    if not per:
        return None
    per = np.array(per)
    return dict(n=n_used, rms=float(np.sqrt(np.mean(per**2))),
                bias=float(np.median(per)),
                far=float(np.mean(np.abs(per) > T)))


def main():
    data = load()
    rows = [r for o in data for r in o['rows']]
    chs = list(rows[0]['ch'].keys())
    print('=== per-type per-channel: det rate / median bias / rms (px) ===')
    tab = table(data)
    for ty, d in tab.items():
        print('\n[%s]' % ty)
        print('   %-6s %5s %6s %7s %7s %6s' % ('ch', 'n', 'det', 'bias', 'rms', 'far>T'))
        for c in chs:
            v = d.get(c)
            if v is None:
                continue
            print('   %-6s %5d %6.3f %7.2f %7.2f %6.3f' % (
                c, v['n'], v['det'], v['bias'] if v['bias'] is not None else np.nan,
                v['rms'] if v['rms'] is not None else np.nan,
                v['far'] if v['far'] is not None else np.nan))
    print('\n=== pairwise rho (total / within-edge), complement, prediction ===')
    for ty in ('sil', 'crease', 'contact', 'all'):
        s = rows if ty == 'all' else [r for r in rows if r['type'] == ty]
        s = [r for r in s if BORDER <= r['u'] < 630 and BORDER <= r['v'] < 470]
        if len(s) < 30:
            continue
        print('\n[%s] n=%d' % (ty, len(s)))
        for a, b in itertools.combinations(chs, 2):
            ps = pair_stats(s, a, b)
            if ps is None:
                continue
            print('  %-5s %-5s n=%4d rho=%+.2f (within %+.2f) pred=%.3f | '
                  'rms %.2f/%.2f | B-fails-A-right %.3f A-fails-B-right %.3f both-bad %.3f'
                  % (a, b, ps['n'], ps['rho'], ps['rho_within'], ps['pred'],
                     ps['rms_a'], ps['rms_b'], ps['compA'], ps['compB'], ps['both_bad']))


if __name__ == '__main__':
    main()


def fusion_lopo(data, types=('sil', 'crease', 'contact', 'all'), pairs=None):
    """Leave-one-pair-out fused offset vs single channels vs the sqrt((1+rho)/2)
    prediction.  Weights and rho are estimated on the other pairs, so the
    comparison on the held-out pair is a genuine prediction."""
    chs = list(data[0]['rows'][0]['ch'].keys())
    pairs = pairs or [o['pair'] for o in data]
    print('\n=== leave-one-pair-out fusion (offsets = nearest significant peak) ===')
    for ty in types:
        sel = {o['pair']: [r for r in o['rows'] if (ty == 'all' or r['type'] == ty)]
               for o in data}
        print('\n[%s]' % ty)
        print('  NOTE: pred is sqrt((1+rho)/2), valid ONLY for equal weights/variances/zero bias;')
        print('        use fusion_exact() for the bias-aware prediction.')
        print('  %-5s %-5s %6s %6s %6s %7s %7s' % ('a', 'b', 'rms_a', 'rms_b', 'fused', 'pred_eqvar', 'obs/single'))
        for a, b in itertools.combinations(chs, 2):
            rows_va, rows_vb, fused, preds = [], [], [], []
            for pi in pairs:
                tr = [r for q in pairs if q != pi for r in sel[q]]
                te = sel[pi]
                if len(tr) < 50 or len(te) < 10:
                    continue
                # variances/MSE on the training pairs, per channel
                def mse(rows, c):
                    o = np.array([r['ch'][c][OI] for r in rows if r['ch'][c][1] >= 1])
                    return float(np.mean(o ** 2)) if len(o) > 10 else None
                ma, mb = mse(tr, a), mse(tr, b)
                if not ma or not mb:
                    continue
                wa, wb = 1.0 / ma, 1.0 / mb
                # predicted rho from the training pairs
                trs = [r for r in tr if r['ch'][a][1] >= 1 and r['ch'][b][1] >= 1]
                if len(trs) < 20:
                    continue
                xa = np.array([r['ch'][a][OI] for r in trs]); xb = np.array([r['ch'][b][OI] for r in trs])
                if xa.std() < 1e-6 or xb.std() < 1e-6:
                    continue
                rho = float(np.corrcoef(xa, xb)[0, 1])
                oa, ob = [], []
                for r in te:
                    if r['ch'][a][1] >= 1 and r['ch'][b][1] >= 1:
                        oa.append(r['ch'][a][OI]); ob.append(r['ch'][b][OI])
                if len(oa) < 5:
                    continue
                oa, ob = np.array(oa), np.array(ob)
                rows_va.append(np.sqrt(np.mean(oa ** 2)))
                rows_vb.append(np.sqrt(np.mean(ob ** 2)))
                fused.append(np.sqrt(np.mean(((wa * oa + wb * ob) / (wa + wb)) ** 2)))
                preds.append(np.sqrt((1 + rho) / 2))
            if not fused:
                continue
            ra, rb, rf = np.mean(rows_va), np.mean(rows_vb), np.mean(fused)
            best = min(ra, rb)
            print('  %-5s %-5s %6.2f %6.2f %6.2f %7.3f %7.3f' % (
                a, b, ra, rb, rf, np.mean(preds), rf / best))


def fusion_exact(data, types=('sil', 'crease', 'contact')):
    """Exact GLS prediction for TWO channels with unequal variances.

    For unbiased estimators with variances s1^2, s2^2 and correlation rho the
    minimum-variance combination has variance
        s1^2 s2^2 (1-rho^2) / (s1^2 + s2^2 - 2 rho s1 s2)
    (equal variances reduce to s^2 (1+rho)/2, i.e. the sqrt((1+rho)/2) rule).
    s1,s2,rho are estimated on the OTHER pairs; the prediction is compared with
    the observed fused RMS on the held-out pair."""
    chs = list(data[0]['rows'][0]['ch'].keys())
    pairs = [o['pair'] for o in data]
    print('\n=== exact GLS prediction vs observed (leave-one-pair-out) ===')
    for ty in types:
        sel = {o['pair']: [r for r in o['rows'] if (ty == 'all' or r['type'] == ty)]
               for o in data}
        print('\n[%s]' % ty)
        print('  %-5s %-5s %6s %6s %6s %6s %6s' % ('a', 'b', 'obs_f', 'exact', 'pred_f', 'pred/o', 'equalvar'))
        for a, b in itertools.combinations(chs, 2):
            obs, ex, eq, ratios = [], [], [], []
            for pi in pairs:
                tr = [r for q in pairs if q != pi for r in sel[q]]
                te = sel[pi]
                tra = np.array([r['ch'][a][0] for r in tr if r['ch'][a][1] >= 1])
                trb = np.array([r['ch'][b][0] for r in tr if r['ch'][b][1] >= 1])
                trs = [r for r in tr if r['ch'][a][1] >= 1 and r['ch'][b][1] >= 1]
                if len(tra) < 30 or len(trb) < 30 or len(trs) < 30:
                    continue
                s1 = float(np.sqrt(np.mean(tra ** 2))); s2 = float(np.sqrt(np.mean(trb ** 2)))
                xa = np.array([r['ch'][a][0] for r in trs]); xb = np.array([r['ch'][b][0] for r in trs])
                if xa.std() < 1e-9 or xb.std() < 1e-9:
                    continue
                rho = float(np.corrcoef(xa, xb)[0, 1])
                den = s1 ** 2 + s2 ** 2 - 2 * rho * s1 * s2
                if den <= 1e-9:
                    continue
                v = s1 ** 2 * s2 ** 2 * (1 - rho ** 2) / den
                w1 = (s2 ** 2 - rho * s1 * s2) / den
                w2 = (s1 ** 2 - rho * s1 * s2) / den
                oa, ob = [], []
                for r in te:
                    if r['ch'][a][1] >= 1 and r['ch'][b][1] >= 1:
                        oa.append(r['ch'][a][0]); ob.append(r['ch'][b][0])
                if len(oa) < 8:
                    continue
                oa, ob = np.array(oa), np.array(ob)
                fu = (w1 * oa + w2 * ob) / (w1 + w2)
                obs.append(float(np.sqrt(np.mean(fu ** 2))))
                ex.append(float(np.sqrt(v)))
                eq.append(float(np.sqrt((1 + rho) / 2) * min(s1, s2)))
                ratios.append(rho)
            if not obs:
                continue
            print('  %-5s %-5s %6.2f %6.2f %6.2f %6.2f %6.2f' % (
                a, b, np.mean(obs), np.mean(ex), np.mean(eq),
                np.mean(np.array(obs) / np.array(ex)), np.mean(ratios)))
