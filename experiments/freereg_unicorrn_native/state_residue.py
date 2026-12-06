"""A -> B -> A state-residue check for the native UniCorrn entry.

Runs one pair, then a different pair, then the first pair again with the same
model instance. Any persistent buffer/cache mutated by another sample shows up
as a difference between the first and third runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.freereg_unicorrn_native.native_infer import (  # noqa: E402
    CKPT, CKPT_SHA, UNICORRN_ROOT, load_model, run_pair, set_deterministic,
)
from experiments.freereg_unicorrn.feature_only import sha256  # noqa: E402


def diff(a, b):
    d = {}
    for k in ("corr", "info", "desc_s", "pred_xyz"):
        x, y = np.asarray(a[k], np.float64), np.asarray(b[k], np.float64)
        d[k] = float(np.abs(x - y).max()) if x.size else 0.0
    ta, tb = a["T"], b["T"]
    d["T_max_elem"] = (0.0 if (ta is None and tb is None)
                       else float(np.abs(np.asarray(ta, np.float64)
                                         - np.asarray(tb, np.float64)).max()))
    d["pnp_ok_equal"] = a["pnp_ok"] == b["pnp_ok"]
    d["inliers_equal"] = np.array_equal(np.asarray(a["inliers"]), np.asarray(b["inliers"]))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "experiments/freereg_unicorrn_native/pairs_smoke.json"))
    ap.add_argument("--out", default=str(ROOT / "output/freereg_unicorrn_native/state_residue.json"))
    args = ap.parse_args()
    if sha256(CKPT) != CKPT_SHA:
        raise SystemExit("weight hash mismatch")
    model, _ = load_model(UNICORRN_ROOT, CKPT, device="cuda")
    for p in model.parameters():
        p.requires_grad_(False)
    model.bidirectional = False
    model.d1_meta_enabled = False
    model.eval()
    set_deterministic(model)
    pairs = json.loads(Path(args.pairs).read_text())
    a_key = pairs[0]["key"]
    b_key = pairs[-1]["key"]
    def run(key):
        ds, scene, q, t = key.split("|")
        torch.manual_seed(0)
        np.random.seed(0)
        return run_pair(model, ds, scene, q, t)
    a1 = run(a_key)
    _ = run(b_key)
    a2 = run(a_key)
    row = {"a": a_key, "b": b_key, "diff": diff(a1, a2)}
    row["pass"] = all(v == 0 for k, v in row["diff"].items() if k.endswith("_max_elem") or k in
                      ("corr", "info", "desc_s", "pred_xyz"))
    row["pass"] = bool(row["pass"] and row["diff"]["pnp_ok_equal"]
                       and row["diff"]["inliers_equal"])
    Path(args.out).write_text(json.dumps(row, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False))
    if not row["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
