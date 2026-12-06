"""Two-process reload closure for the native UniCorrn entry."""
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


def run(out_dir, pairs):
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
    out_dir.mkdir(parents=True, exist_ok=True)
    for rec in pairs:
        ds, scene, q, t = rec["key"].split("|")
        torch.manual_seed(0)
        np.random.seed(0)
        r = run_pair(model, ds, scene, q, t)
        np.savez_compressed(out_dir / f"{ds}__{scene}__{q}__{t}.npz",
                            corr=r["corr"], info=r["info"], desc_s=r["desc_s"],
                            desc_t=r["desc_t"], pred_xyz=r["pred_xyz"], uv=r["uv"],
                            K=r["K"], T=np.asarray(r["T"], np.float64) if r["T"] is not None else np.array([]),
                            pnp_ok=np.array(r["pnp_ok"]), n_inliers=np.array(r["n_inliers"]),
                            inliers=r["inliers"], desc_t_is_none=np.array(r["desc_t_is_none"]))
        print("saved", rec["key"], flush=True)


def tensor_tol(x, y, atol=1e-5, rtol=1e-4):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.size == 0 or y.size == 0:
        return dict(max_abs=0.0, n_exceed=0, frac_exceed=0.0, p99=0.0,
                    pass_=(x.size == y.size), strict_equal=bool(x.size == y.size),
                    finite=bool(np.isfinite(x).all() and np.isfinite(y).all()))
    d = np.abs(x - y)
    tol = atol + rtol * np.abs(x)
    return dict(max_abs=float(d.max()), n_exceed=int((d > tol).sum()),
                frac_exceed=float((d > tol).mean()), p99=float(np.quantile(d, 0.99)),
                pass_=bool((d <= tol).all()),
                strict_equal=bool(x.shape == y.shape and np.array_equal(x, y)),
                finite=bool(np.isfinite(x).all() and np.isfinite(y).all()))


def pose_diff(ta, tb):
    ta, tb = np.asarray(ta), np.asarray(tb)
    if ta.size == 0 or tb.size == 0:
        return dict(rot_deg=None, trans=None, pass_=(ta.size == tb.size == 0))
    R = ta[:3, :3].T @ tb[:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    d = np.abs(ta - tb)
    tol = 1e-5 + 1e-4 * np.abs(ta)
    return dict(rot_deg=float(ang), trans=float(np.linalg.norm(ta[:3, 3] - tb[:3, 3])),
                max_elem=float(d.max()), pass_=bool((d <= tol).all()))


def check(a, b, pairs, out):
    rows = []
    for rec in pairs:
        ds, scene, q, t = rec["key"].split("|")
        name = f"{ds}__{scene}__{q}__{t}.npz"
        x, y = np.load(a / name), np.load(b / name)
        d = dict(key=rec["key"])
        for k in ("corr", "info", "desc_s", "pred_xyz"):
            d[k] = tensor_tol(x[k], y[k])
        d["desc_t_is_none_equal"] = bool(x["desc_t_is_none"] == y["desc_t_is_none"])
        d["pnp_ok_equal"] = bool(x["pnp_ok"] == y["pnp_ok"])
        d["inliers_equal"] = bool(np.array_equal(x["inliers"], y["inliers"]))
        d["T"] = pose_diff(x["T"], y["T"])
        d["pass"] = (all(d[k]["pass_"] for k in ("corr", "info", "desc_s", "pred_xyz"))
                     and all(d[k]["strict_equal"] for k in ("corr", "info", "desc_s", "pred_xyz"))
                     and all(d[k]["finite"] for k in ("corr", "info", "desc_s", "pred_xyz"))
                     and d["desc_t_is_none_equal"] and d["pnp_ok_equal"]
                     and d["inliers_equal"] and d["T"]["pass_"])
        rows.append(d)
    res = dict(rows=rows, all_pass=all(r["pass"] for r in rows))
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=1))
    if not res["all_pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["save", "check"])
    ap.add_argument("--pairs", default=str(ROOT / "experiments/freereg_unicorrn_native/pairs_smoke.json"))
    ap.add_argument("--dir", default=str(ROOT / "output/freereg_unicorrn_native/reload"))
    args = ap.parse_args()
    pairs = json.loads(Path(args.pairs).read_text())
    if args.mode == "save":
        run(Path(args.dir) / "a", pairs)
    else:
        run(Path(args.dir) / "b", pairs)
        check(Path(args.dir) / "a", Path(args.dir) / "b", pairs,
              Path(args.dir) / "compare.json")


if __name__ == "__main__":
    main()
