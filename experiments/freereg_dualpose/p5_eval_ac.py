"""P5 follow-up ablation: A+C without B branch (user concern: why not use B alone?).

Uses already-frozen P5 artifacts (no new GPU forward / no new solver):
- C candidates come from fit_C only (p5_candidates.json).
- B candidates come from fit_B only.
- For an architecture that excludes B, A0 and C candidates are scored using ONLY
  the fixed C verification fold (not the combined B+C verification).
- For comparison, B-only verification selection is also computed using ONLY B verif.
GT is used only for offline v2 evaluation of already-saved candidate poses.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_dualpose.p5_common import (
    get_pairs90, get_K, paths, pose_energy, valid_T, OUT, PRED,
)


def macro_metrics(rows):
    """rows: list of dict with scene, block, metrics{...}; scene macro for means."""
    out = {}
    scenes = sorted({r['scene'] for r in rows})
    def mp(res):
        vv = []
        for sc in scenes:
            q = [res(r) for r in rows if r['scene'] == sc and res(r) is not None]
            if q:
                vv.append(float(np.mean(q)))
        return float(np.mean(vv)) if vv else None

    def valid_rre(r):
        m = r['metrics']; return m['RRE'] if m.get('pose_valid') and m.get('RRE') is not None else None
    def valid_rte(r):
        m = r['metrics']; return m['RTE'] if m.get('pose_valid') and m.get('RTE') is not None else None
    def med_metric(r, key, valid=True):
        return r['metrics'][key] if (not valid or r['metrics'].get('pose_valid')) and r['metrics'].get(key) is not None else None

    # medians per scene then mean across scenes (only for RRE/RTE)
    def scene_med(key, valid=True):
        vv = []
        for sc in scenes:
            q = [r['metrics'][key] for r in rows if r['scene'] == sc and ((not valid) or r['metrics'].get('pose_valid')) and r['metrics'].get(key) is not None]
            if q:
                vv.append(float(np.median(q)))
        return float(np.mean(vv)) if vv else None

    out.update(
        n=len(rows),
        RR_macro=float(np.mean([np.mean([r['metrics']['RR'] for r in rows if r['scene'] == sc]) for sc in scenes])),
        bad_total=int(sum(bool(r['metrics']['bad_pose']) for r in rows)),
        invalid_total=int(sum(not bool(r['metrics'].get('pose_valid', False)) for r in rows)),
        RRE_mean_macro=mp(lambda r: valid_rre(r)),
        RRE_med_macro=scene_med('RRE', valid=True),
        RTE_mean_macro=mp(lambda r: valid_rte(r)),
        RTE_med_macro=scene_med('RTE', valid=True),
    )
    for blk in ('B0', 'B1'):
        mb = [r for r in rows if r['block'] == blk]
        scb = sorted({r['scene'] for r in mb})
        out[f'RR_macro_{blk}'] = float(np.mean([np.mean([r['metrics']['RR'] for r in mb if r['scene'] == sc]) for sc in scb])) if mb else None
    return out


def main():
    pairs = {(p['dataset'], p['pair_id']): p for p in get_pairs90()}
    cand_rows = {(r['dataset'], r['pair_id']): r for r in json.load(open(OUT / 'p5_candidates.json'))['rows']}
    preds = {}
    for ds in ('7scenes', 'scannet'):
        preds[ds] = {r['pair_id']: r for r in json.load(open(PRED[ds]))['records']}

    results = {k: [] for k in (
        'AC_verify_top3', 'AC_verify_top1', 'AB_verify_top3', 'AB_verify_top1',
        'B_verify_top3', 'B_verify_top1', 'oracle_AC_top3',
    )}

    for (ds, pid), pair in pairs.items():
        row = cand_rows[(ds, pid)]
        pp = paths(ds, pair); K = get_K(ds, pair)
        pcd = np.load(pp['target_cloud']).astype(np.float64)
        z = np.load(Path(OUT) / 'p5_corr' / f'{ds}__{pid}.npz')
        arr = {k: z[k] for k in z.files}
        cr = row['candidates']
        A = [c for c in cr if c['branch'] == 'A'][0]
        T_A_est = np.asarray(A['T_est'], float) if A.get('T_est') is not None else None
        if T_A_est is None:
            T_A = np.asarray(preds[ds][pid]['T'], float)
            T_A_est = np.linalg.inv(T_A) if valid_T(T_A) else None

        folds = {}
        for br in ('B', 'C'):
            m = arr[f'fold_{br}'] == 1
            u = arr[f'u0_{br}'][m].astype(np.float64)
            X = pcd[arr[f'tid_{br}'][m]].astype(np.float64)
            w = np.ones(len(u), np.float64) / max(len(u), 1)
            folds[br] = (u, X, w)

        cands = [dict(branch='A', rank=0, metrics=A['metrics'], T=T_A_est)]
        for c in cr:
            if c['branch'] in ('B', 'C'):
                cands.append(dict(branch=c['branch'], rank=c['rank'], metrics=c['metrics'],
                                  T=np.asarray(c['T_est'], float)))

        def evaluate_arch(name, branches, max_rank, verif_br):
            uV, XV, wV = folds[verif_br]
            pool = []
            for c in cands:
                if c['branch'] not in branches:
                    continue
                if c['branch'] != 'A' and c['rank'] > max_rank:
                    continue
                ve = pose_energy(c['T'], uV, XV, wV, K) if c['T'] is not None and len(uV) else float('inf')
                pool.append((ve, 0 if c['branch'] == 'A' else 1, c['rank'], c))
            if not pool:
                return
            best = min(pool, key=lambda z: (z[0], z[1], z[2]))[3]
            results[name].append(dict(ds=ds, scene=pair['scene'], block=pair['block'], pair_id=pid,
                                      selected=branch_label(best), metrics=best['metrics'],
                                      verify_energy=float(min(z[0] for z in pool))))

        def branch_label(c):
            return f"{c['branch']}{c['rank']}"

        evaluate_arch('AC_verify_top3', {'A', 'C'}, 2, 'C')
        evaluate_arch('AC_verify_top1', {'A', 'C'}, 0, 'C')
        evaluate_arch('AB_verify_top3', {'A', 'B'}, 2, 'B')
        evaluate_arch('AB_verify_top1', {'A', 'B'}, 0, 'B')
        evaluate_arch('B_verify_top3', {'B'}, 2, 'B')
        evaluate_arch('B_verify_top1', {'B'}, 0, 'B')
        # oracle over A0+C0-2 using GT only for offline upper bound
        ac = [c for c in cands if c['branch'] == 'A' or (c['branch'] == 'C' and c['rank'] <= 2)]
        good = [c for c in ac if c['metrics']['RR'] == 1]
        pick = good[0] if good else ac[0]
        results['oracle_AC_top3'].append(dict(ds=ds, scene=pair['scene'], block=pair['block'],
                                              pair_id=pid, selected=branch_label(pick),
                                              metrics=pick['metrics']))

    summary = {}
    for name, rows in results.items():
        summary[name] = {}
        for ds in ('7scenes', 'scannet'):
            sub = [r for r in rows if r['ds'] == ds]
            s = macro_metrics(sub)
            sel = {}
            for r in sub:
                k = r['selected'][0]
                sel[k] = sel.get(k, 0) + 1
            s['selected_branch_counts'] = sel
            summary[name][ds] = s
        print('\n===', name, '===')
        for ds, s in summary[name].items():
            print(ds, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})

    out_path = OUT / 'p5_ac_ablation.json'
    json.dump(dict(summary=summary, results=results), open(out_path, 'w'), indent=1)
    print('\nsaved', out_path)


if __name__ == '__main__':
    main()
