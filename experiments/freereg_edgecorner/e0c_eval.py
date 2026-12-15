"""Separate GT-only evaluation of the sealed E0c outputs.

- final RR: top-1 final pose (fallback included), official 20 deg / 0.5 m;
  abstention/fail counts as fail.
- raw corner RR: pose from corner correspondences before plane refine/fallback.
- IR: dedup one-to-one output correspondences that satisfy fixed truth gate:
    3D position <= 0.15 m AND (if both have incident dirs) min undirected
    direction angle <= 15 deg under GT rotation.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_creasepnp import common as C  # noqa: E402

CACHE = ROOT / 'output/matchanything/strict_holdout_cache_roma.pkl'
OUT = ROOT / 'output/freereg_edgecorner'


def corr_true(c, Rg, tg):
    xs = np.asarray(c[2], float)
    xt = np.asarray(c[3], float)
    if np.linalg.norm(Rg @ xs + tg - xt) > 0.15:
        return False
    if len(c) >= 6:
        ds, dt = c[4], c[5]
        if ds and dt:
            rs = np.asarray(ds, float) @ Rg.T
            tt = np.asarray(dt, float)
            ang = np.degrees(np.arccos(np.clip(np.abs(rs @ tt.T), 0, 1)))
            if float(np.min(ang)) > 15.0:
                return False
    return True


def pose_metrics(T, gt):
    if T is None:
        return None
    T = np.asarray(T, float)
    rre, rte = C.pose_err(gt, T)
    return float(rre), float(rte), bool(rre < 20.0 and rte < 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sealed', default='e0c_sealed_runs.json')
    ap.add_argument('--out', default='e0c_eval.json')
    args = ap.parse_args()
    data = pickle.load(open(CACHE, 'rb'))['scannet']
    recs = json.load(open(OUT / args.sealed))
    gt = {i: np.asarray(e['gt'], float) for i, e in enumerate(data)}
    arms = sorted({r['arm'] for r in recs})
    seeds = sorted({r['seed'] for r in recs})
    summary = {}
    for arm in arms:
        arm_rows = []
        for seed in seeds:
            rows = [r for r in recs if r['arm'] == arm and r['seed'] == seed]
            rr_final = rr_raw = 0
            n_final = n_raw = n_abstain = 0
            rre_f, rte_f, rre_r, rte_r = [], [], [], []
            true_c, out_c = 0, 0
            times = []
            per_pair = {}
            for r in rows:
                idx = r['pair']
                times.append(float(r.get('time_total', 0.0)))
                mf = pose_metrics(r.get('T'), gt[idx])
                mr = pose_metrics(r.get('raw_T'), gt[idx])
                if mf is None:
                    n_abstain += 1
                else:
                    n_final += 1; rre_f.append(mf[0]); rte_f.append(mf[1])
                    rr_final += int(mf[2])
                if mr is not None:
                    n_raw += 1; rre_r.append(mr[0]); rte_r.append(mr[1])
                    rr_raw += int(mr[2])
                # truth of output correspondences (raw corner route)
                corr = r.get('raw_corr') or []
                Rg = gt[idx][:3, :3]; tg = gt[idx][:3, 3]
                n_t = n_o = 0
                seen = set()
                for c in corr:
                    key = (c[0], c[1])
                    if key in seen:
                        continue
                    seen.add(key)
                    n_o += 1
                    if corr_true(c, Rg, tg):
                        n_t += 1
                true_c += n_t; out_c += n_o
                per_pair[idx] = dict(
                    route=r['route'], raw_route=r.get('raw_route'),
                    final=None if mf is None else dict(rre=round(mf[0], 2),
                                                       rte=round(mf[1], 3), rr=mf[2]),
                    raw=None if mr is None else dict(rre=round(mr[0], 2),
                                                     rte=round(mr[1], 3), rr=mr[2]),
                    n_out=n_o, n_true=n_t, n_inlier=r.get('n_inlier'))
            ir = (true_c / out_c) if out_c else None
            arm_rows.append(dict(
                seed=seed, n_final=n_final, n_raw=n_raw, n_abstain=n_abstain,
                RR_final=rr_final / len(rows), n_RR_final=rr_final,
                RR_raw=rr_raw / len(rows),
                RRE_final_med=float(np.median(rre_f)) if rre_f else None,
                RRE_final_mean=float(np.mean(rre_f)) if rre_f else None,
                RTE_final_med=float(np.median(rte_f)) if rte_f else None,
                RTE_final_mean=float(np.mean(rte_f)) if rte_f else None,
                RRE_raw_med=float(np.median(rre_r)) if rre_r else None,
                RTE_raw_med=float(np.median(rte_r)) if rte_r else None,
                IR=ir, true_corr=true_c, out_corr=out_c,
                mean_true_corr=true_c / len(rows),
                time_mean_s=float(np.mean(times)) if times else None,
                FPS=float(1.0 / np.mean(times)) if times else None,
                per_pair=per_pair))
        keys = ('RR_final', 'RR_raw', 'RRE_final_med', 'RRE_final_mean',
                'RTE_final_med', 'RTE_final_mean', 'RRE_raw_med', 'RTE_raw_med',
                'IR', 'mean_true_corr', 'time_mean_s', 'FPS', 'n_abstain')
        agg = {}
        for k in keys:
            vals = [x[k] for x in arm_rows if x[k] is not None]
            agg[k] = float(np.mean(vals)) if vals else None
        agg['n_final'] = float(np.mean([x['n_final'] for x in arm_rows]))
        agg['n_raw'] = float(np.mean([x['n_raw'] for x in arm_rows]))
        summary[arm] = dict(aggregate=agg, seeds=arm_rows)
        print(f"{arm:8s} RR_final={agg['RR_final']:.3f} RR_raw={agg['RR_raw']:.3f} "
              f"RRE_f/med={agg['RRE_final_med']:.2f} RTE_f/med={agg['RTE_final_med']:.3f} "
              f"IR={agg['IR']} true/pair={agg['mean_true_corr']:.2f} "
              f"time={agg['time_mean_s']:.2f}s FPS={agg['FPS']:.2f} "
              f"abstain={agg['n_abstain']:.2f}")
        for srow in arm_rows:
            pp = ' '.join(
                f"{p}:{v['route'][:3]}"
                f"({v['final']['rre'] if v['final'] else '-'},"
                f"{v['final']['rte'] if v['final'] else '-'})"
                f"[raw {v['raw']['rre'] if v['raw'] else '-'}/"
                f"{v['raw']['rte'] if v['raw'] else '-'}]"
                for p, v in srow['per_pair'].items())
            print(f"  seed {srow['seed']}: RRf={srow['RR_final']:.2f} "
                  f"RRraw={srow['RR_raw']:.2f} IR={srow['IR']} {pp}")
    json.dump(summary, open(OUT / args.out, 'w'), indent=1)
    print('saved', OUT / args.out)


if __name__ == '__main__':
    main()
