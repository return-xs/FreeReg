"""E56e: budget-split union, cross-validated across scenes.

At a fixed total budget N, take the top alpha*N pixels of A and the top
(1-alpha)*N of B.  This tests whether the two channels carry *different*
edges (a mean of maps can dilute; a union cannot).

Honest protocol: alpha is chosen on the other scenes and applied to the held-out
scene (leave-one-scene-out).  The per-scene oracle alpha is reported separately
as an upper bound.  Aggregation is per scene, never "best pair wins".
"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, '.')
from experiments.freereg_multiedge.channels import channel_maps  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.e56_pr import TOL, top_n_mask  # noqa: E402
from experiments.freereg_multiedge.reference import build_reference  # noqa: E402

BUDGET = 0.01
ALPHAS = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
COMBOS = [('rgb', 'd3d'), ('d3d', 'd3n'), ('d3d', 'cldn'), ('d3n', 'cldn'),
          ('rgb', 'cldn'), ('d3n', 'cldp')]


def main():
    res = {}
    for pi in range(7):
        P = load_pair(pi)
        H, W = P['image'].shape[:2]
        ref = build_reference(P)
        M = channel_maps(P)
        N = int(BUDGET * H * W)
        m = np.zeros((H, W), bool)
        for e in ref['edges']:
            ui = np.clip(np.round(e['uv'][:, 0]).astype(int), 0, W - 1)
            vi = np.clip(np.round(e['uv'][:, 1]).astype(int), 0, H - 1)
            m[vi, ui] = True
        if m.sum() < 20:
            continue
        mt = {}
        for ty in ('sil', 'crease', 'contact'):
            mk = np.zeros((H, W), bool)
            for e in ref['edges']:
                if e['type'] != ty:
                    continue
                ui = np.clip(np.round(e['uv'][:, 0]).astype(int), 0, W - 1)
                vi = np.clip(np.round(e['uv'][:, 1]).astype(int), 0, H - 1)
                mk[vi, ui] = True
            if mk.sum() >= 15:
                mt[ty] = mk
        res[pi] = {'_types': mt}
        for A, B in COMBOS:
            MA, MB = M[A], M[B]
            vals = []
            for a in ALPHAS:
                D = top_n_mask(MA, a * N) | top_n_mask(MB, (1 - a) * N)
                den = ndi.distance_transform_edt(~D)
                vals.append(float((den[m] <= TOL).mean()))
            res[pi]['%s+%s' % (A, B)] = np.array(vals)
            for ty, mk in mt.items():
                vals = []
                for a in ALPHAS:
                    D = top_n_mask(MA, a * N) | top_n_mask(MB, (1 - a) * N)
                    den = ndi.distance_transform_edt(~D)
                    vals.append(float((den[mk] <= TOL).mean()))
                res[pi]['%s+%s|%s' % (A, B, ty)] = np.array(vals)
        print('pair', pi, 'ok', flush=True)
    json.dump({str(k): {c: (v.tolist() if hasattr(v, 'tolist') else {})
                        for c, v in d.items()} for k, d in res.items()},
              open('experiments/freereg_multiedge/e56_split.json', 'w'), indent=1)

    pairs = sorted(res)
    print('\nleave-one-scene-out: alpha fixed on other scenes, applied to held-out')
    print('%-18s %6s %6s %6s %6s %6s' % ('combo|type', 'A', 'B', 'split', 'gain', 'oracle'))
    for A, B in COMBOS:
        for ty in (None, 'sil', 'crease', 'contact'):
            key = '%s+%s' % (A, B) if ty is None else '%s+%s|%s' % (A, B, ty)
            if not any(key in res[q] for q in pairs):
                continue
            gains, oracles, sp, sa, sb = [], [], [], [], []
            for pi in pairs:
                others = [q for q in pairs if q != pi and key in res[q]]
                if not others or key not in res[pi]:
                    continue
                mean_other = np.mean([res[q][key] for q in others], 0)
                ai = int(np.argmax(mean_other))
                r_split = res[pi][key][ai]
                best_single = max(res[pi][key][0], res[pi][key][-1])
                oracles.append(res[pi][key].max())
                gains.append(r_split - best_single)
                sp.append(r_split); sa.append(res[pi][key][0]); sb.append(res[pi][key][-1])
            if not sp:
                continue
            print('%-18s %6.3f %6.3f %6.3f %+6.3f %6.3f' % (
                key, np.mean(sa), np.mean(sb), np.mean(sp), np.mean(gains),
                np.mean(oracles)))
    print('(split is cross-validated; oracle picks alpha per scene = upper bound)')


if __name__ == '__main__':
    main()
