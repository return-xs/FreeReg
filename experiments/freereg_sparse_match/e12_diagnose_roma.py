"""E12a on the RoMa front-end (the main E10 route): R1/R2/R3 from saved matches.

Loads experiments/freereg_sparse_match/e10_matches_pair{pi}_seed{0}_mixed.npz,
which holds per view the source pixels (r_suv) and the 3D target points (r_X).
GT is used only to label a match/candidate correct.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'idea-stage/pilots')
from experiments.freereg_sparse_match.e12_diagnose import (  # noqa: E402
    dedupe, depth_score, fit_pose, pnp_seed, pose_err, rte_t)
from cn_crossmodal_pilot import render_depth  # noqa: E402
from experiments.freereg_sparse_match.common import views  # noqa: E402


def run_pair(pi, seed=0):
    d = np.load(f'idea-stage/pilots/e5v4/{pi}.npz', allow_pickle=True)
    img = d['image']; cloud = d['cloud']; K = d['K']; T = d['T']
    H, W = img.shape[:2]
    R, t = T[:3, :3], T[:3, 3]
    da3 = np.load(f'idea-stage/pilots/da3_depth/{pi}.npy').astype(np.float64)
    mf = np.load(f'experiments/freereg_sparse_match/e10_matches_pair{pi}_seed{seed}_mixed.npz',
                 allow_pickle=True)
    rows = []
    for name, Tc in views(T):
        uv = mf[f'{name}_r_suv'].astype(np.float64)
        X = mf[f'{name}_r_X'].astype(np.float64)
        if len(uv) < 6:
            rows.append(dict(view=name, n=len(uv), fail='few'))
            continue
        Y = X @ R.T + t
        uv_gt = np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2],
                          K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
        err = np.linalg.norm(uv_gt - uv, axis=1)
        correct = err <= 8.0
        row = dict(view=name, n=len(uv), n_correct=int(correct.sum()),
                   correct_frac=round(float(correct.mean()), 3))
        # R1 oracle
        if correct.sum() >= 6:
            T1 = fit_pose(K, X[correct], uv[correct])
            if T1 is not None:
                r1 = T1[0]
                re, _ = pose_err(T, r1)
                row['R1'] = dict(rre=round(re, 2), rte_t=round(rte_t(T, r1), 3),
                                 pass_=bool(re <= 5 and rte_t(T, r1) <= 0.1))
            else:
                row['R1'] = dict(fail='fit')
        else:
            row['R1'] = dict(fail='few_correct')
        # R2 candidates: multi-seed PnP + refit
        cands = []
        for sd in range(5):
            Tp = pnp_seed(K, X, uv, sd)
            if Tp is not None:
                cands.append(Tp)
                rf = fit_pose(K, X, uv)
                if rf is not None:
                    cands.append(rf[0])
        cands = dedupe(cands)[:8]
        info = []
        for Th in cands:
            re, cen = pose_err(T, Th)
            info.append(dict(rre=float(re), rte_t=rte_t(T, Th), cen=float(cen),
                             ok=bool(re <= 5 and rte_t(T, Th) <= 0.1)))
        row['R2'] = dict(n_cand=len(cands), any_ok=bool(any(v['ok'] for v in info)),
                         best_rre=round(min((v['rre'] for v in info), default=99), 2),
                         best_rte=round(min((v['rte_t'] for v in info), default=9), 3))
        # R3 score
        scored = []
        for Th, v in zip(cands, info):
            s_, cov = depth_score(cloud, K, Th, da3, H, W)
            scored.append(dict(s=s_, cov=cov, ok=v['ok'], rre=round(v['rre'], 2),
                               rte_t=round(v['rte_t'], 3)))
        scored.sort(key=lambda x: x['s'])
        row['R3'] = dict(top=scored[0] if scored else None,
                         top_ok=bool(scored[0]['ok']) if scored else False,
                         margin=round(float(scored[1]['s'] - scored[0]['s']), 4) if len(scored) > 1 else None,
                         rank_best_ok=next((k + 1 for k, v in enumerate(scored) if v['ok']), None),
                         scores=[round(v['s'], 4) for v in scored],
                         oks=[v['ok'] for v in scored])
        rows.append(row)
        print(f"p{pi} {name:8s} n={row['n']:4d} corr={row['n_correct']:3d} "
              f"R1={int(row['R1'].get('pass_', False))} R2={int(row['R2']['any_ok'])} "
              f"R3={int(row['R3']['top_ok'])} rankOK={row['R3']['rank_best_ok']} "
              f"margin={row['R3']['margin']}", flush=True)
    json.dump(rows, open(f'experiments/freereg_sparse_match/e12_roma_pair{pi}.json', 'w'), indent=2)


if __name__ == '__main__':
    for pi in (int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else range(7):
        run_pair(pi)
