"""E56c: chance baseline for the per-edge "coverage" statistic.

Problem (reviewer 01a26a59): the per-edge coverage picks the max of a +-7 px
profile, so a channel with no information still "hits" with probability
1-(1-0.05)^k for k independent pixels.  Coverage must be reported net of that.

Chance is measured by running the EXACT same locator on control pixels that are
>15 px away from any reference edge, with random directions, at the same
per-channel threshold.  Reported: observed / chance / net for each type.
"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, '.')
from experiments.freereg_multiedge.channels import ALL_CHANNELS, channel_maps  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.e56_study import (  # noqa: E402
    W_PX, control_points, peak_along)
from experiments.freereg_multiedge.reference import build_reference  # noqa: E402

W_PX_I = int(W_PX)


def main():
    out = []
    for pi in range(7):
        P = load_pair(pi)
        H, W = P['image'].shape[:2]
        ref = build_reference(P)
        M = channel_maps(P)
        rmask = np.zeros((H, W), bool)
        for e in ref['edges']:
            ui = np.clip(np.round(e['uv'][:, 0]).astype(int), 0, W - 1)
            vi = np.clip(np.round(e['uv'][:, 1]).astype(int), 0, H - 1)
            rmask[vi, ui] = True
        thr = {}
        for c in ALL_CHANNELS:
            g = M[c][W_PX_I:-W_PX_I, W_PX_I:-W_PX_I]
            thr[c] = max(float(np.percentile(g, 95)), 0.15)
        ctrl = control_points(rmask, H, W, n=6000, min_dist=15.0, seed=pi)
        rng = np.random.default_rng(pi + 100)
        ang = rng.uniform(0, np.pi, len(ctrl))
        ndir = np.stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
        entry = dict(pair=pi, obs={}, chance={})
        for c in ALL_CHANNELS:
            hit = 0
            for k in range(len(ctrl)):
                _, v = peak_along(M[c], ctrl[k], ndir[k])
                hit += v >= thr[c]
            entry['chance'][c] = hit / max(len(ctrl), 1)
            for ty in ('sil', 'crease', 'contact'):
                uv = [e['uv'] for e in ref['edges'] if e['type'] == ty]
                if not uv:
                    continue
                uv = np.vstack(uv)
                uv = uv[(uv[:, 0] >= W_PX) & (uv[:, 0] < W - W_PX) &
                        (uv[:, 1] >= W_PX) & (uv[:, 1] < H - W_PX)]
                nn = [e['n'] for e in ref['edges'] if e['type'] == ty]
                nn = np.vstack([x for x in nn])[:len(uv)] if uv.__len__() else None
                # match normals to the filtered samples
                U, Nn = [], []
                for e in ref['edges']:
                    if e['type'] != ty:
                        continue
                    for q, n in zip(e['uv'], e['n']):
                        if W_PX <= q[0] < W - W_PX and W_PX <= q[1] < H - W_PX:
                            U.append(q); Nn.append(n)
                if not U:
                    continue
                U = np.array(U); Nn = np.array(Nn)
                hits = [peak_along(M[c], U[k], Nn[k])[1] >= thr[c] for k in range(len(U))]
                entry['obs'].setdefault(ty, {})[c] = dict(n=len(U), hit=float(np.mean(hits)))
        out.append(entry)
        print('pair %d: chance ' % pi +
              ' '.join('%s=%.2f' % (c, entry['chance'][c]) for c in ALL_CHANNELS), flush=True)
    json.dump(out, open('experiments/freereg_multiedge/e56_chance.json', 'w'), indent=1)

    chs = ALL_CHANNELS
    print('\nobserved / chance / net coverage by type (mean over pairs)')
    for ty in ('sil', 'crease', 'contact'):
        print('\n[%s]' % ty)
        print('  %-5s %6s %6s %6s   per-pair net' % ('ch', 'obs', 'chance', 'net'))
        for c in chs:
            obs, ch = [], []
            nets = []
            for e in out:
                if ty in e['obs'] and c in e['obs'][ty]:
                    o = e['obs'][ty][c]['hit']
                    obs.append(o); ch.append(e['chance'][c]); nets.append(o - e['chance'][c])
            if not obs:
                continue
            print('  %-5s %6.3f %6.3f %+6.3f   %s' % (
                c, np.mean(obs), np.mean(ch), np.mean(obs) - np.mean(ch),
                ' '.join('%+.2f' % x for x in nets)))


if __name__ == '__main__':
    main()
