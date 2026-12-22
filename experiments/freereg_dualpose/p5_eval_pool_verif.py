"""Cross-evaluation of candidate pools x verification evidence on fixed P5 90 pairs.

No GPU forward and no new solver: uses saved candidate poses and saved P5
correspondences/folds. For each pair and each verification evidence set
(B-only, C-only, B+C equal-mass), scores all saved parent candidates
(A0, B0..2, C0..2) with the same continuous pose_energy, then reports fixed
pool/evidence combinations. GT only for offline v2 evaluation.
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


def summarize(rows):
    out = {}
    for ds in ('7scenes', 'scannet'):
        sub = [r for r in rows if r['ds'] == ds]
        scenes = sorted({r['scene'] for r in sub})
        def mac(fn):
            vv = []
            for sc in scenes:
                q = [fn(r) for r in sub if r['scene'] == sc and fn(r) is not None]
                if q:
                    vv.append(float(np.mean(q)))
            return float(np.mean(vv)) if vv else None
        out[ds] = dict(
            n=len(sub),
            RR=mac(lambda r: r['metrics']['RR']),
            bad=mac(lambda r: float(r['metrics']['bad_pose'])),
            bad_total=int(sum(bool(r['metrics']['bad_pose']) for r in sub)),
            RRE=mac(lambda r: r['metrics']['RRE'] if r['metrics'].get('pose_valid') and r['metrics'].get('RRE') is not None else None),
            RTE=mac(lambda r: r['metrics']['RTE'] if r['metrics'].get('pose_valid') and r['metrics'].get('RTE') is not None else None),
            B0=mac(lambda r: r['metrics']['RR'] if r['block'] == 'B0' else None),
            B1=mac(lambda r: r['metrics']['RR'] if r['block'] == 'B1' else None),
            selected={k: sum(1 for r in sub if r['selected'] == k) for k in ('A', 'B', 'C')},
        )
    return out


def main():
    pairs = {(p['dataset'], p['pair_id']): p for p in get_pairs90()}
    cand_rows = {(r['dataset'], r['pair_id']): r for r in json.load(open(OUT / 'p5_candidates.json'))['rows']}
    preds = {ds: {r['pair_id']: r for r in json.load(open(PRED[ds]))['records']} for ds in ('7scenes', 'scannet')}

    pools = {
        'B': {'A': False, 'B': True, 'C': False},
        'C': {'A': False, 'B': False, 'C': True},
        'BC': {'A': False, 'B': True, 'C': True},
        'AB': {'A': True, 'B': True, 'C': False},
        'AC': {'A': True, 'B': False, 'C': True},
        'ABC': {'A': True, 'B': True, 'C': True},
    }
    verifs = {
        'vB': (('B',), False),
        'vC': (('C',), False),
        'vBC': (('B', 'C'), True),
    }
    names = [f'{p}__{v}' for p in pools for v in verifs]
    results = {n: [] for n in names}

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

        cands = [dict(branch='A', rank=0, metrics=A['metrics'], T=T_A_est)]
        for c in cr:
            if c['branch'] in ('B', 'C'):
                cands.append(dict(branch=c['branch'], rank=c['rank'], metrics=c['metrics'],
                                  T=np.asarray(c['T_est'], float)))
        ver_arrays = {}
        for vname, (brs, equal) in verifs.items():
            parts = []
            for br in brs:
                m = arr[f'fold_{br}'] == 1
                u = arr[f'u0_{br}'][m].astype(np.float64)
                X = pcd[arr[f'tid_{br}'][m]].astype(np.float64)
                if len(u):
                    parts.append((u, X))
            if not parts:
                ver_arrays[vname] = (np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0))
                continue
            if len(parts) == 1 or not equal:
                # pooled equal element weights; for B+C should be equal branch mass
                if len(parts) == 1:
                    u, X = parts[0]; w = np.ones(len(u)) / len(u)
                else:
                    u = np.concatenate([p[0] for p in parts], 0)
                    X = np.concatenate([p[1] for p in parts], 0)
                    w = np.ones(len(u)) / len(u)
            else:
                u = np.concatenate([p[0] for p in parts], 0)
                X = np.concatenate([p[1] for p in parts], 0)
                w = np.concatenate([np.full(len(p[0]), 0.5 / len(p[0])) for p in parts], 0)
            ver_arrays[vname] = (u, X, w)

        energies = {}
        for vname, (uV, XV, wV) in ver_arrays.items():
            energies[vname] = {}
            for c in cands:
                ve = pose_energy(c['T'], uV, XV, wV, K) if c['T'] is not None and len(uV) else float('inf')
                energies[vname][(c['branch'], c['rank'])] = ve

        for pname, spec in pools.items():
            for vname in verifs:
                pool = []
                for c in cands:
                    if c['branch'] == 'A' and spec['A']:
                        pool.append(c)
                    elif c['branch'] == 'B' and spec['B'] and c['rank'] < 3:
                        pool.append(c)
                    elif c['branch'] == 'C' and spec['C'] and c['rank'] < 3:
                        pool.append(c)
                if not pool:
                    continue
                best = min(pool, key=lambda c: (energies[vname][(c['branch'], c['rank'])],
                                               {'A': 0, 'B': 1, 'C': 2}[c['branch']], c['rank']))
                results[f'{pname}__{vname}'].append(dict(
                    ds=ds, scene=pair['scene'], block=pair['block'], pair_id=pid,
                    selected=best['branch'], rank=best['rank'], metrics=best['metrics']))

    summary = {}
    print(f"{'combo':18s} {'7S RR':>7s} {'7S bad':>7s} {'7S RRE':>7s} {'7S RTE':>7s} {'SN RR':>7s} {'SN bad':>7s} {'SN RRE':>7s} {'SN RTE':>7s}")
    for name, rows in results.items():
        s = summarize(rows)
        summary[name] = s
        a, b = s['7scenes'], s['scannet']
        print(f"{name:18s} {a['RR']:.4f} {a['bad_total']:7d} {a['RRE']:7.2f} {a['RTE']:.4f} {b['RR']:.4f} {b['bad_total']:7d} {b['RRE']:7.2f} {b['RTE']:.4f}")
    out_path = OUT / 'p5_pool_verif.json'
    json.dump(dict(summary=summary, results=results), open(out_path, 'w'), indent=1)
    print('saved', out_path)


if __name__ == '__main__':
    main()
