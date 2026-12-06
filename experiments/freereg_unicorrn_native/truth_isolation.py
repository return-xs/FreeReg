"""Truth-isolation check for the native UniCorrn entry.

Order matters:
1. Run the same allowed input twice (A, A2). If they differ, the pipeline is
   nondeterministic; the isolation verdict is "cannot_judge", not "leak".
2. Only if A==A2, inject fake GT-like fields into the sample and rerun (B).
   Outputs must stay identical; otherwise the forward path reads those fields.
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
    CKPT, CKPT_SHA, UNICORRN_ROOT, load_model, run_pair,
)
from experiments.freereg_unicorrn.feature_only import sha256  # noqa: E402


def diff(a, b):
    d = {}
    for k in ("corr", "info", "desc_s", "pred_xyz"):
        x, y = np.asarray(a[k]), np.asarray(b[k])
        d[k] = float(np.abs(x - y).max()) if x.size else 0.0
    ta, tb = a["T"], b["T"]
    if ta is None or tb is None:
        d["T_max_elem"] = 0.0 if (ta is None and tb is None) else None
    else:
        d["T_max_elem"] = float(np.abs(np.asarray(ta) - np.asarray(tb)).max())
    d["pnp_ok_equal"] = a["pnp_ok"] == b["pnp_ok"]
    d["inliers_equal"] = np.array_equal(np.asarray(a["inliers"]), np.asarray(b["inliers"]))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "experiments/freereg_unicorrn_native/pairs_smoke.json"))
    ap.add_argument("--out", default=str(ROOT / "output/freereg_unicorrn_native/truth_isolation.json"))
    args = ap.parse_args()
    if sha256(CKPT) != CKPT_SHA:
        raise SystemExit("weight hash mismatch")
    model, _ = load_model(UNICORRN_ROOT, CKPT, device="cuda")
    for p in model.parameters():
        p.requires_grad_(False)
    model.bidirectional = False
    model.d1_meta_enabled = False
    model.eval()
    from experiments.freereg_unicorrn_native.native_infer import set_deterministic
    set_deterministic(model)

    pairs = json.loads(Path(args.pairs).read_text())
    rows = []
    for rec in pairs:
        ds, scene, q, t = rec["key"].split("|")
        torch.manual_seed(0)
        np.random.seed(0)
        a = run_pair(model, ds, scene, q, t)
        torch.manual_seed(0)
        np.random.seed(0)
        a2 = run_pair(model, ds, scene, q, t)
        rd = diff(a, a2)
        stable = (all(v == 0.0 for v in rd.values() if isinstance(v, float))
                  and rd["pnp_ok_equal"] and rd["inliers_equal"])
        row = dict(key=rec["key"], repeat_diff=rd, repeat_stable=stable)
        if stable:
            torch.manual_seed(0)
            np.random.seed(0)
            b = run_pair(model, ds, scene, q, t, poison=True)
            pd = diff(a, b)
            row["poison_diff"] = pd
            row["pass"] = (all(v == 0.0 for v in pd.values() if isinstance(v, float))
                           and pd["pnp_ok_equal"] and pd["inliers_equal"])
            row["verdict"] = "pass" if row["pass"] else "leak_detected"
        else:
            row["pass"] = False
            row["verdict"] = "cannot_judge_due_to_nondeterminism"
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out = dict(ckpt_sha256=CKPT_SHA,
               protocol="repeat-first; poison fake GT fields only if repeat is stable",
               rows=rows,
               all_pass=all(r["verdict"] == "pass" for r in rows),
               any_stable=any(r["repeat_stable"] for r in rows))
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if not out["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
