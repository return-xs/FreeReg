"""E56d: shifted-reference chance recall for the pixel protocol.

Reviewer 01a26a59 asked for the random-shift null of the *pixel* protocol: the
whole reference edge map is translated by (du,dv) to a location unrelated to
the image structure, and the same detectors are scored.  Net recall =
observed - chance, per type.
"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, '.')
from experiments.freereg_multiedge.channels import channel_maps  # noqa: E402
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.e56_pr import (  # noqa: E402
    TOL, _draw_edge, fusion_map, top_n_mask)
from experiments.freereg_multiedge.reference import build_reference  # noqa: E402

METHODS = {
    'rgb': ('single', 'rgb'),
    'd3d': ('single', 'd3d'),
    'd3n': ('single', 'd3n'),
    'cldn': ('single', 'cldn'),
    'mean_rgb+d3d': ('fuse', ['rgb', 'd3d']),
}
BUDGET = 0.01
NSHIFT = 6


def main():
    out = []
    rng = np.random.default_rng(7)
    for pi in range(7):
        P = load_pair(pi)
        H, W = P['image'].shape[:2]
        ref = build_reference(P)
        M = channel_maps(P)
        masks = {}
        for ty in ('sil', 'crease', 'contact'):
            m = np.zeros((H, W), bool)
            for e in ref['edges']:
                if e['type'] != ty:
                    continue
                _draw_edge(m, e['uv'], W, H)
            if m.any():
                masks[ty] = m
        N = int(BUDGET * H * W)
        D = {}
        for name, (kind, arg) in METHODS.items():
            D[name] = top_n_mask(M[arg] if kind == 'single' else fusion_map(M, arg),
                                 N)
        ent = dict(pair=pi, obs={}, chance={})
        for ty, m in masks.items():
            ent['obs'][ty] = {}
            for name, mask in D.items():
                den = ndi.distance_transform_edt(~mask)
                ent['obs'][ty][name] = float((den[m] <= TOL).mean())
        # shifted null
        shifts = []
        while len(shifts) < NSHIFT:
            du = int(rng.integers(20, W - 20)); dv = int(rng.integers(20, H - 20))
            shifts.append((du, dv))
        for ty, m in masks.items():
            acc = {k: [] for k in D}
            Hh, Ww = m.shape
            # circular shift of the reference
            for du, dv in shifts:
                ms = np.roll(np.roll(m, dv, 0), du, 1)
                for name, mask in D.items():
                    den = ndi.distance_transform_edt(~mask)
                    acc[name].append(float((den[ms] <= TOL).mean()))
            ent['chance'][ty] = {k: float(np.mean(v)) for k, v in acc.items()}
        out.append(ent)
        print('pair %d ok' % pi, flush=True)
    json.dump(out, open('experiments/freereg_multiedge/e56_shift.json', 'w'), indent=1)

    for ty in ('sil', 'crease', 'contact'):
        print('\n[%s] 1%% budget, TOL=%.0f: observed / shifted-chance / net'
              % (ty, TOL))
        for name in METHODS:
            obs = [e['obs'][ty][name] for e in out if ty in e['obs'] and name in e['obs'][ty]]
            ch = [e['chance'][ty][name] for e in out if ty in e['chance'] and name in e['chance'][ty]]
            if not obs:
                continue
            print('  %-13s %.3f / %.3f / %+.3f' % (name, np.mean(obs), np.mean(ch),
                                                  np.mean(obs) - np.mean(ch)))


if __name__ == '__main__':
    main()
