"""Summarize evaluation JSON: pool/selector macro + paired W/L / McNemar."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy import stats
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))


def pair_rr(row, pool, selector):
    if row.get('error'):
        return 0, True
    s = row.get('selections', {}).get(pool, {}).get(selector)
    if not s:
        return 0, True
    return int(s['metrics'].get('RR', 0)), bool(s['metrics'].get('bad_pose', True))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--eval', required=True); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    d = json.load(open(ROOT / a.eval)); rows = d['rows']; sumry = d['summary']
    out = dict(meta=d['meta'], summary=sumry, comparisons={})
    comps = [
        ('d4_plus_global', 'd5', 'd4', 'd5'),
        ('d4_plus_global', 'f1_fixed', 'd4', 'f1_fixed'),
        ('d4_merged', 'd5', 'd4_plus_global', 'd5'),
        ('d4_merged', 'f1_fixed', 'd4_plus_global', 'f1_fixed'),
        ('global', 'd5', 'd4', 'd5'),
        ('global', 'f1_fixed', 'd4', 'f1_fixed'),
        ('d4_merged', 'd5', 'd4', 'd5'),
        ('d4', 'f1_fixed', 'd4', 'd5'),
    ]
    for p1, s1, p0, s0 in comps:
        w = l = 0; rr1 = []; rr0 = []; bad1 = bad0 = 0
        for r in rows:
            a1, b1 = pair_rr(r, p1, s1); a0, b0 = pair_rr(r, p0, s0)
            rr1.append(a1); rr0.append(a0); bad1 += b1; bad0 += b0
            w += int(a1 == 1 and a0 == 0); l += int(a1 == 0 and a0 == 1)
        p = float(stats.binomtest(w, w + l, 0.5).pvalue) if w + l > 0 else 1.0
        out['comparisons'][f'{p1}:{s1}_vs_{p0}:{s0}'] = dict(
            W=int(w), L=int(l), mcnemar_p_two_sided=p,
            mean_RR_1=float(np.mean(rr1)), mean_RR_0=float(np.mean(rr0)),
            bad_1=int(bad1), bad_0=int(bad0), n=len(rows))
    txt = json.dumps(out, indent=1)
    if a.out:
        json.dump(out, open(ROOT / a.out, 'w'), indent=1)
    print(txt[:6000])


if __name__ == '__main__':
    main()
