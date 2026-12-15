"""E56b: precision / recall at a MATCHED detection budget.

Comparing "fusion vs one channel" at per-channel thresholds is meaningless: a
union of channels simply spends more edge pixels, and "call every pixel an
edge" would win.  Here every method is reduced to a ranking of pixels and is
evaluated at the *same number of detected pixels* N (0.1 % ... 5 % of the
image).  That is the fixed false-positive budget.

  precision = TP / N,  TP = detected pixel within TOL px of a reference edge
  recall    = fraction of reference edge pixels with a detected pixel within TOL
"""
import json
import os
import sys

import cv2

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, '.')
from experiments.freereg_multiedge.channels import channel_maps  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.reference import build_reference  # noqa: E402

TOL = float(os.environ.get('E56_TOL', 2.0))
BUDGETS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]

FUSIONS = {
    'mean_rgb+d3d': ['rgb', 'd3d'],
    'mean_rgb+d3n': ['rgb', 'd3n'],
    'mean_rgb+d3n+cldn': ['rgb', 'd3n', 'cldn'],
    'mean_rgb+d3d+d3n+d3p+cldn+cldp': ['rgb', 'd3d', 'd3n', 'd3p', 'cldn', 'cldp'],
    'max_rgb+d3n+cldn': ['rgb', 'd3n', 'cldn'],
}


def _draw_edge(m, uv, W, H):
    """Rasterise the reference as a CONTINUOUS curve (reviewer: discrete
    4-px samples under-count the reference)."""
    pts = np.stack([np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1),
                    np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)], 1)
    m[pts[:, 1], pts[:, 0]] = True
    for a, b in zip(pts[:-1], pts[1:]):
        if np.hypot(*(b - a)) < 40:      # do not bridge segment gaps
            cv2.line(m.view(np.uint8), tuple(a), tuple(b), 1, 1)
    return m


def ref_mask(ref, H, W):
    m = np.zeros((H, W), bool)
    for e in ref['edges']:
        _draw_edge(m, e['uv'], W, H)
    return m


def ref_mask_type(ref, H, W, ty):
    m = np.zeros((H, W), bool)
    for e in ref['edges']:
        if e['type'] != ty:
            continue
        _draw_edge(m, e['uv'], W, H)
    return m


def top_n_mask(m, n):
    """Exactly n pixels with the largest values.  A threshold-based version
    cannot be used: sparse maps have a large plateau at 0 and 'm > v[n]'
    would return far MORE than n pixels, giving that channel a free budget."""
    flat = m.ravel()
    n = int(min(max(n, 0), flat.size))
    out = np.zeros(flat.size, bool)
    if n == 0:
        return out.reshape(m.shape)
    idx = np.argpartition(flat, -n)[-n:]
    out[idx] = True
    return out.reshape(m.shape)


def eval_at_budgets(m, dref, refpx, H, W, types=None):
    out = {}
    N0 = H * W
    for b in BUDGETS:
        N = max(1, int(round(b * N0)))
        D = top_n_mask(m, N)
        nd = int(D.sum())
        if nd == 0:
            continue
        tp = int((dref[D] <= TOL).sum())
        em = np.zeros((H, W), bool)
        em[D] = True
        den = ndi.distance_transform_edt(~em)
        rec = float((den[refpx] <= TOL).mean())
        d = dict(n=nd, prec=tp / nd, recall=rec)
        if types:
            d['by_type'] = {ty: float((den[mk] <= TOL).mean())
                            for ty, mk in types.items() if mk.any()}
        out[b] = d
    return out


def _z(m):
    s = max(float(np.percentile(m, 95)), 1e-6)
    return (m / s).astype(np.float32)


def fusion_map(M, chs, mode='mean'):
    Z = np.stack([_z(M[c]) for c in chs])
    return Z.mean(0) if mode == 'mean' else Z.max(0)


def main():
    pairs = [int(x) for x in sys.argv[1:]] or list(range(7))
    res = []
    for pi in pairs:
        P = load_pair(pi)
        H, W = P['image'].shape[:2]
        ref = build_reference(P)
        M = channel_maps(P)
        rmask = ref_mask(ref, H, W)
        refpx = rmask
        dref = ndi.distance_transform_edt(~rmask)
        types = {ty: ref_mask_type(ref, H, W, ty) for ty in ('sil', 'crease', 'contact')}
        entry = dict(pair=pi, tag=P['tag'], n_ref=int(rmask.sum()), ch={})
        for c in list(M.keys()):
            entry['ch'][c] = eval_at_budgets(M[c], dref, refpx, H, W, types)
        for name, chs in FUSIONS.items():
            mode = 'max' if name.startswith('max_') else 'mean'
            entry['ch'][name] = eval_at_budgets(fusion_map(M, chs, mode), dref, refpx, H, W, types)
        res.append(entry)
        print('pair %d %s refpx=%d' % (pi, P['tag'], entry['n_ref']), flush=True)
    json.dump(res, open(os.environ.get('E56_OUT', 'experiments/freereg_multiedge/e56_pr.json'), 'w'), indent=1)

    names = list(res[0]['ch'].keys())
    B = [b for b in BUDGETS if all(b in r['ch'][names[0]] for r in res)]
    print('\nmean recall at matched detection budget (image fraction)')
    print('%-32s %s' % ('method', ' '.join('%6.1f%%' % (b * 100) for b in B)))
    for n in names:
        row = [np.mean([r['ch'][n][b]['recall'] for r in res if b in r['ch'][n]]) for b in B]
        print('%-32s %s' % (n, ' '.join('%6.3f' % v for v in row)))
    print('\nmean recall by reference type')
    for ty in ('sil', 'crease', 'contact'):
        print(' [%s]' % ty)
        print('%-32s %s' % ('method', ' '.join('%6.1f%%' % (b * 100) for b in B)))
        for n in names:
            row = [np.mean([r['ch'][n][b]['by_type'][ty] for r in res
                            if b in r['ch'][n] and ty in r['ch'][n][b]['by_type']])
                   for b in B]
            print('%-32s %s' % (n, ' '.join('%6.3f' % v for v in row)))
    print('\nmean precision')
    print('%-32s %s' % ('method', ' '.join('%6.1f%%' % (b * 100) for b in B)))
    for n in names:
        row = [np.mean([r['ch'][n][b]['prec'] for r in res if b in r['ch'][n]]) for b in B]
        print('%-32s %s' % (n, ' '.join('%6.3f' % v for v in row)))


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------------------
# Budget-split union: the clean test of complementary information.
# At a FIXED total detection budget N, take the top alpha*N pixels of A and the
# top (1-alpha)*N of B.  If the best alpha is interior and beats both single
# channels at the same N, the two channels carry complementary edges.
# ---------------------------------------------------------------------------
def top_mask(m, n):
    return top_n_mask(m, n)


def eval_split(MA, MB, dref, refpx, H, W, N, alphas=(0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0)):
    out = []
    for a in alphas:
        D = top_mask(MA, a * N) | top_mask(MB, (1 - a) * N)
        if D.sum() == 0:
            continue
        em = D
        den = ndi.distance_transform_edt(~em)
        rec = float((den[refpx] <= TOL).mean())
        tp = int((dref[D] <= TOL).sum())
        out.append(dict(alpha=a, n=int(D.sum()), recall=rec, prec=tp / max(D.sum(), 1)))
    return out


def split_report():
    res = json.load(open('experiments/freereg_multiedge/e56_pr.json'))
    regen = {}
    for r in res:
        regen[r['pair']] = r['tag']
    pairs = sorted(regen)
    combos = [('rgb', 'd3d'), ('d3d', 'd3n'), ('d3d', 'cldn'), ('d3d', 'cldp'),
              ('d3n', 'cldn'), ('rgb', 'cldn'), ('d3n', 'cldp')]
    print('\n=== budget-split union (best alpha at the budget, mean over pairs) ===')
    for budget in (0.01, 0.02):
        print(' budget %.0f%% of pixels' % (budget * 100))
        for A, B in combos:
            best = None
            single = []
            for pi in pairs:
                P = load_pair(pi)
                H, W = P['image'].shape[:2]
                ref = build_reference(P)
                M = channel_maps(P)
                rmask = ref_mask(ref, H, W)
                dref = ndi.distance_transform_edt(~rmask)
                N = int(budget * H * W)
                e = eval_split(M[A], M[B], dref, rmask, H, W, N)
                l1 = [x for x in e if x['alpha'] == 1.0][0]['recall']
                l0 = [x for x in e if x['alpha'] == 0.0][0]['recall']
                bi = max(e, key=lambda x: x['recall'])
                single.append((l1, l0))
                if best is None or bi['recall'] - max(l1, l0) > best[0]:
                    best = (bi['recall'] - max(l1, l0), bi['alpha'], bi['recall'], l1, l0, pi)
            sA = np.mean([s[0] for s in single])
            sB = np.mean([s[1] for s in single])
            print('   %-5s+%-5s  single %.3f/%.3f  best-comp %.3f  gain %+0.3f at alpha=%.2f'
                  % (A, B, sA, sB, best[2], best[0], best[1]))
    print('(single values are mean recalls of A and B at the same budget)')
