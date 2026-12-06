"""Compare two smoke extraction runs (actual-chain reload closure).

Both runs must rebuild the model in separate processes. Compare source/target
descriptors for A/B/C/C-fixed and the shared geometry metadata.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ["geom_a_s", "geom_a_t", "geom_b_s", "geom_b_t",
        "geom_c_s", "geom_c_t", "geom_cf_s", "geom_cf_t",
        "diff_s", "diff_t", "s_xyz", "t_xyz"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a, b = Path(args.a), Path(args.b)
    ma = json.loads((a / "run_meta_smoke.json").read_text())
    mb = json.loads((b / "run_meta_smoke.json").read_text())
    assert [r["key"] for r in ma["records"]] == [r["key"] for r in mb["records"]]
    worst = {}
    for rec in ma["records"]:
        key = rec["key"]
        ds, scene, q, t = key.split("|")
        za = np.load(a / ds / f"{scene}__{q}__{t}.npz")
        zb = np.load(b / ds / f"{scene}__{q}__{t}.npz")
        for k in KEYS:
            d = float(np.abs(za[k].astype(np.float64) - zb[k].astype(np.float64)).max())
            worst[k] = max(worst.get(k, 0.0), d)
        for k in ("voxel", "radius", "fill_s", "fill_t"):
            if k in za and k in zb:
                worst[k] = max(worst.get(k, 0.0), float(abs(za[k] - zb[k])))
    print(json.dumps(worst, indent=1))
    bad = {k: v for k, v in worst.items() if not k.startswith(("fill", "voxel", "radius")) and v > 1e-5}
    if bad:
        raise SystemExit("reload mismatch: " + str(bad))


if __name__ == "__main__":
    main()
