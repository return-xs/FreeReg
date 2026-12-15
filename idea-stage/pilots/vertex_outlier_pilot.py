"""Vertex PnP robustness with the full attempt denominator.

The earlier sensitivity pilot only averaged over successful PnP calls, which
inflates the success rate. This script counts every attempt (including failed
solves) and records structured association errors (cyclic vertex shifts) in
addition to random 2D outliers.
"""
import json
import sys

import numpy as np

sys.path.insert(0, 'idea-stage/pilots')
from vertex_pnp_pilot import collect_vertices, pnp_error  # noqa: E402


def trial(X3, uv, K, T, rng, n=8, noise=3.0, out_frac=0.0, cyclic=0):
    idx = rng.choice(len(X3), size=min(n, len(X3)), replace=False)
    x3, uv_n = X3[idx], uv[idx].copy()
    uv_n = uv_n + rng.normal(scale=noise, size=uv_n.shape)
    if out_frac > 0:
        n_out = int(round(out_frac * len(idx)))
        oi = rng.choice(len(idx), size=n_out, replace=False)
        uv_n[oi] = rng.uniform([0, 0], [640, 480], size=(n_out, 2))
    if cyclic:
        # cyclic shift of 2D assignments simulates wrong vertex association
        uv_n = np.roll(uv_n, cyclic, axis=0)
    e = pnp_error(x3, uv_n, K, T)
    return e is not None and e[0] < 20 and e[1] < 0.5


def main():
    pos = json.load(open('idea-stage/pilots/7scenes_pos8.json'))
    rng = np.random.default_rng(0)
    out = []
    settings = [dict(out_frac=0.0, cyclic=0),
                dict(out_frac=0.2, cyclic=0),
                dict(out_frac=0.3, cyclic=0),
                dict(out_frac=0.4, cyclic=0),
                dict(out_frac=0.0, cyclic=1),
                dict(out_frac=0.0, cyclic=2),
                dict(out_frac=0.0, cyclic=3),
                dict(out_frac=0.0, cyclic=4)]
    for p in pos[:4]:
        X3, uv, K, T = collect_vertices(p)
        if len(X3) < 8:
            print('skip', p['scene_name'], len(X3))
            continue
        for s in settings:
            attempts = 100
            succ = 0
            for _ in range(attempts):
                succ += int(trial(X3, uv, K, T, rng, n=8, noise=3.0, **s))
            out.append(dict(scene=p['scene_name'], n=8, noise=3.0,
                            **s, attempts=attempts, success=succ,
                            rate=succ / attempts))
            print(out[-1], flush=True)
    json.dump(out, open('idea-stage/pilots/vertex_outlier_7scenes.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
