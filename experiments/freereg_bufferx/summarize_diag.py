"""Aggregate the 36-pair diagnostic rows into a compact summary."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="output/freereg_bufferx/diag_eval.json")
    ap.add_argument("--out", default="output/freereg_bufferx/diag_summary.json")
    args = ap.parse_args()
    rows = [r for r in json.loads(Path(args.inp).read_text())["rows"] if r.get("status") == "ok"]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["label"], r["kind"], r["ds"], r["group"], r["arm"])].append(r)
    out = []
    for k, v in sorted(agg.items()):
        label, kind, ds, group, arm = k
        out.append(dict(label=label, kind=kind, ds=ds, group=group, arm=arm, n=len(v),
                        top1=mean([x["top1"] for x in v]),
                        top16=mean([x["top16"] for x in v]),
                        top1_eval=mean([x["top1_eval"] for x in v]),
                        top16_eval=mean([x["top16_eval"] for x in v]),
                        unique16=mean([x["unique16"] for x in v]),
                        auc=mean([x["auc"] for x in v]),
                        ir=mean([x["ir_scorable"] for x in v]),
                        fmr=mean([x["fmr"] for x in v]),
                        n_edges=mean([x["n_edges"] for x in v]),
                        coverage=mean([x["n_scorable"] / x["n_kept"] if x["n_kept"] else None for x in v])))
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for r in out:
        if r["label"] == "measured" and r["kind"] == "fuse" and r["group"] in ("hard", "control"):
            print(f"{r['ds']:9s} {r['group']:7s} {r['arm']:8s} "
                  f"top1={r['top1']} top16={r['top16']} eval1={r['top1_eval']} "
                  f"auc={r['auc']} ir={r['ir']} fmr={r['fmr']} n={r['n']}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
