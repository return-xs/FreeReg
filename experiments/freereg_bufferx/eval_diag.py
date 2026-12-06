"""Evaluate the 36-pair descriptor diagnostic (independent process).

Reads the frozen pair list and the npz files produced by extract_diag.py.
Ground truth is used only here. Metrics:
- top-1 / top-16 true-correspondence hit (conditional on queries with a true
  target, plus all-evaluable coverage),
- unique-nearest true target in top-16,
- full AUC on the fixed candidate set,
- IR / IN / FMR after mutual matching and tau=0.3 pruning, with unscorable
  edges (invalid measured depth) separated from false edges.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.freereg_scale_prune.scale_prune import prune_edges  # noqa: E402

THRES = {"3dmatch": 0.3, "scannet": 0.3, "kitti": 3.0}
ARMS = ["A", "B", "C", "C-fixed", "C-zero", "C-shuffle"]


def l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def mutual(cost):
    if cost.size == 0:
        return np.zeros((0, 2), np.int64)
    nn1 = cost.argmin(1)
    nn0 = cost.argmin(0)
    idx = np.arange(len(nn1))
    keep = nn0[nn1] == idx
    return np.stack([idx[keep], nn1[keep]], 1)


def pair_cost(xs, xt):
    x = xs.astype(np.float64)
    t = xt.astype(np.float64)
    d2 = (x * x).sum(1)[:, None] + (t * t).sum(1)[None, :] - 2.0 * x @ t.T
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def labels_for(z, label_type):
    ds = str(z["key"]).split("|")[0]
    thres = THRES[ds]
    if label_type == "measured":
        xyz = z["xyz_meas"].astype(np.float64)
        valid = z["valid_meas"].astype(bool)
    else:
        xyz = z["s_xyz"].astype(np.float64)
        valid = np.ones(len(xyz), bool)
    t_xyz = z["t_xyz"].astype(np.float64)
    gt = z["gt"].astype(np.float64)
    src = xyz @ gt[:3, :3].T + gt[:3, 3]
    d = np.linalg.norm(src[:, None, :] - t_xyz[None, :, :], axis=2)
    pos = d < thres
    return pos, valid, d


def rank_metrics(cost, pos, valid, dist3d, want_auc=True):
    n_valid = int(valid.sum())
    if n_valid == 0:
        return dict(n_valid=0, n_query=0, top1=None, top16=None,
                    top1_eval=None, top16_eval=None, unique16=None, auc=None)
    c = cost[valid]
    p = pos[valid]
    has = p.sum(1) > 0
    n_query = int(has.sum())
    if n_query:
        pc = p[has]
        cc = c[has]
        top1 = float(np.mean(pc[np.arange(len(cc)), cc.argmin(1)]))
        k = min(16, cc.shape[1])
        topk = np.argsort(cc, axis=1)[:, :k]
        top16 = float(np.mean([pc[i, topk[i]].any() for i in range(len(cc))]))
        # unique nearest true target (by 3D distance surrogate: use descriptor order among positives)
        # cost is the only ranking signal here, so define the unique nearest as the
        # positive with the lowest descriptor cost; report whether it is in top-16.
        unique_hit = []
        dd = dist3d[valid][has]
        for i in range(len(cc)):
            ids = np.where(pc[i])[0]
            j = ids[dd[i, ids].argmin()]
            unique_hit.append(j in set(topk[i].tolist()))
        unique16 = float(np.mean(unique_hit))
    else:
        top1 = top16 = unique16 = None
    # all-evaluable: queries with no true target count as misses
    hits1 = p[np.arange(len(c)), c.argmin(1)].sum()
    top1_eval = float(hits1 / n_valid)
    k = min(16, c.shape[1])
    topk_all = np.argsort(c, axis=1)[:, :k]
    top16_eval = float(np.mean([p[i, topk_all[i]].any() for i in range(len(c))]))
    y = p.ravel().astype(np.int8)
    if (not want_auc) or y.min() == y.max():
        auc = None
    else:
        auc = float(roc_auc_score(y, -c.ravel()))
    return dict(n_valid=n_valid, n_query=n_query, top1=top1, top16=top16,
                top1_eval=top1_eval, top16_eval=top16_eval, unique16=unique16,
                auc=auc)


def arm_geometry(z, arm, shuf):
    if arm == "A":
        return z["geom_a_s"], z["geom_a_t"]
    if arm == "B":
        return z["geom_b_s"], z["geom_b_t"]
    if arm == "C":
        return z["geom_c_s"], z["geom_c_t"]
    if arm == "C-fixed":
        return z["geom_cf_s"], z["geom_cf_t"]
    if arm == "C-zero":
        s, t = z["geom_c_s"], z["geom_c_t"]
        return np.zeros_like(s), np.zeros_like(t)
    if arm == "C-shuffle":
        return shuf
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "experiments/freereg_bufferx/pairs_36.json"))
    ap.add_argument("--desc", default=str(ROOT / "output/freereg_bufferx/diag_desc"))
    ap.add_argument("--out", default=str(ROOT / "output/freereg_bufferx/diag_eval.json"))
    args = ap.parse_args()

    pairs = json.loads(Path(args.pairs).read_text())
    rows = []
    for rec in pairs:
        key = rec["key"]
        ds, scene, q, t = key.split("|")
        f = Path(args.desc) / ds / f"{scene}__{q}__{t}.npz"
        if not f.is_file():
            rows.append(dict(key=key, ds=ds, group=rec["group"], status="missing_file"))
            continue
        z = np.load(f, allow_pickle=True)
        if str(z["key"]) != key:
            rows.append(dict(key=key, ds=ds, group=rec["group"], status="key_mismatch"))
            continue
        smask = z["smask"].astype(np.int64)
        tmask = z["tmask"].astype(np.int64)
        s_all = z["s_xyz"].astype(np.float32)
        t_xyz = z["t_xyz"].astype(np.float32)
        rng = np.random.default_rng(0)
        shuf = (z["geom_c_s"][rng.permutation(len(z["geom_c_s"]))],
                z["geom_c_t"][rng.permutation(len(z["geom_c_t"]))])
        cache = {}

        for label_type in ("measured", "predicted"):
            pos_full, valid_full, d_full = labels_for(z, label_type)
            pos = pos_full[np.ix_(smask, tmask)]
            valid = valid_full[smask]
            d_sub = d_full[np.ix_(smask, tmask)]
            for arm in ARMS:
                gs, gt = arm_geometry(z, arm, shuf)
                gs = gs[smask].astype(np.float32)
                gt = gt[tmask].astype(np.float32)
                geo_s, geo_t = l2(gs), l2(gt)
                fuse_s = np.concatenate([0.5 * l2(z["diff_s"][smask].astype(np.float32)), 0.5 * geo_s], 1)
                fuse_t = np.concatenate([0.5 * l2(z["diff_t"][tmask].astype(np.float32)), 0.5 * geo_t], 1)
                for kind, (xs, xt) in (("geo", (geo_s, geo_t)), ("fuse", (fuse_s, fuse_t))):
                    ck = (arm, kind)
                    if ck not in cache:
                        c = pair_cost(xs, xt)
                        e = mutual(c)
                        ef = np.stack([smask[e[:, 0]], tmask[e[:, 1]]], 1) if len(e) else np.zeros((0, 2), np.int64)
                        kp = prune_edges(ef, s_all, t_xyz, tau=0.3, seed=2929)[0] if len(ef) >= 6 else ef
                        cache[ck] = (c, e, kp)
                    cost, edges, kept = cache[ck]
                    rm = rank_metrics(cost, pos, valid, d_sub, want_auc=(kind == "fuse"))
                    if len(kept) == 0:
                        hits = scorable = 0
                    else:
                        edge_true = pos_full[kept[:, 0], kept[:, 1]].astype(bool)
                        edge_valid = valid_full[kept[:, 0]].astype(bool)
                        hits = int((edge_true & edge_valid).sum())
                        scorable = int(edge_valid.sum())
                    ir_scorable = float(hits / scorable) if scorable else None
                    ir_all = float(hits / len(kept)) if len(kept) else 0.0
                    fmr = None if ir_scorable is None else int(ir_scorable > 0.05)
                    rows.append(dict(key=key, ds=ds, group=rec["group"], status="ok",
                                     arm=arm, kind=kind, label=label_type,
                                     n_edges=int(len(edges)), n_kept=int(len(kept)),
                                     n_hits=hits, n_scorable=scorable,
                                     n_unscorable=int(len(kept) - scorable),
                                     ir_scorable=ir_scorable, ir_all=ir_all, fmr=fmr,
                                     **rm))
        print("eval", key, flush=True)

    Path(args.out).write_text(json.dumps(dict(rows=rows), indent=1, ensure_ascii=False) + "\n")
    print("wrote", args.out, len(rows))


if __name__ == "__main__":
    main()
