"""A/B ablation: hybrid selector with vs without cross-source support.

Same candidate pool, same score fields, same tie-break; only `support_w` changes
(0.02 vs 0.0). Missing pairs count as failures against the frozen full
denominators. GT `ok` is only used for evaluation.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.freereg_hybrid_weight.hybrid import DEFAULT, hybrid_pick  # noqa: E402
from experiments.freereg_da3.pose_fix import valid_pose  # noqa: E402

ROWS = {
    'scannet+kitti': 'output/matchanything/three_expert_rows_disp.json',
    '3dmatch': 'output/matchanything/three_expert_rows_3d_disp.json',
    'kitti_odom': 'output/matchanything/three_expert_rows_kitti_odom2_disp.json',
}
CANDS = {
    'scannet+kitti': 'output/matchanything/full_cand.json',
    '3dmatch': 'output/matchanything/full_cand_3dmatch.json',
    'kitti_odom': 'output/matchanything/full_cand_kitti_odom2.json',
}
FULL = {'scannet': 4660, 'kitti': 342, '3dmatch': 1210, 'kitti_odom': 324}
LEGACY = dict(depth_threshold=1.2, near_w_norm=0.7, near_w_plain=0.3,
              support_w=0.02, far_c=1.0, far_d=2.0, far_eps=0.05)
SUPPORT_W = LEGACY['support_w']


def load():
    rows = []
    for f in ROWS.values():
        rows += json.loads((ROOT / f).read_text())
    keys = [r['key'] for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('duplicate rows in score dumps')
    cand = {}
    for f in CANDS.values():
        cand.update(json.loads((ROOT / f).read_text()))
    return rows, cand


def filter_valid(row, rec):
    """Drop invalid poses and keep every per-candidate field aligned."""
    cands = rec['candidates']
    n = len(cands)
    ok = np.asarray(row['ok'], bool)
    ids = [[c['arm'], int(c['seed'])] for c in cands]
    if len(ok) != n or len(row.get('cand_ids', [])) != n:
        raise ValueError(f'candidate/score length mismatch: {row["key"]}')
    if ids != [list(x) for x in row['cand_ids']]:
        raise ValueError(f'candidate identity/order mismatch: {row["key"]}')
    required = ['plain', 'norm', 'sparse', 'scale', 'norm_disp', 'norm_cov',
                'norm_tiles', 'ok', 'cand_ids']
    for k in required:
        if k not in row or not isinstance(row[k], list) or len(row[k]) != n:
            raise ValueError(f'bad score field {k} in {row["key"]}: expected {n}')
    if 'sup' in row and (not isinstance(row['sup'], list) or len(row['sup']) != n):
        raise ValueError(f'bad score field sup in {row["key"]}: expected {n}')
    mask = np.asarray([valid_pose(np.asarray(c['T'], float)) for c in cands], bool)
    if mask.all():
        return row, cands, ok, ids
    keep = np.where(mask)[0]
    out = dict(row)
    for k, v in list(row.items()):
        if isinstance(v, list) and len(v) == n:
            out[k] = [v[i] for i in keep]
    out['ok'] = ok[keep].tolist()
    return out, [cands[i] for i in keep], ok[keep], [ids[i] for i in keep]


def choose(row, support_w):
    p = dict(LEGACY)
    p['support_w'] = support_w
    j, _ = hybrid_pick(row, p)
    return int(j)


def evaluate(rows, cand):
    picks = {}
    for r in rows:
        rec = cand.get(r['key'])
        if not rec or not rec['candidates']:
            continue
        r, cands, ok, ids = filter_valid(r, rec)
        jA = choose(r, SUPPORT_W)
        jB = choose(r, 0.0)
        picks[r['key']] = dict(
            ds=('kitti_odom' if str(r['ds']).startswith('kitti_odom') else r['ds']),
            scene=r['scene'], okA=bool(ok[jA]), okB=bool(ok[jB]),
            changed=bool(ids[jA] != ids[jB]), pickA=ids[jA], pickB=ids[jB],
            log_depth=float(r['log_depth']))
    return picks


def summarize(picks):
    out = {}
    for ds in ('scannet', 'kitti', '3dmatch', 'kitti_odom'):
        d = {k: v for k, v in picks.items() if v['ds'] == ds}
        n = FULL[ds]
        okA = sum(int(v['okA']) for v in d.values())
        okB = sum(int(v['okB']) for v in d.values())
        recB = sum(1 for v in d.values() if v['okB'] and not v['okA'])
        loseB = sum(1 for v in d.values() if not v['okB'] and v['okA'])
        changed = sum(1 for v in d.values() if v['changed'])
        # scene-cluster bootstrap on net (B - A)
        scenes = {}
        for v in d.values():
            scenes.setdefault(v['scene'], []).append(int(v['okB']) - int(v['okA']))
        groups = np.asarray([sum(x) for x in scenes.values()], float)
        rng = np.random.default_rng(2929)
        boot = []
        for _ in range(2000):
            take = rng.integers(0, len(groups), len(groups))
            boot.append(groups[take].sum())
        boot = np.asarray(boot)
        out[ds] = dict(
            pairs_present=len(d), pairs_full=n,
            successA=okA, successB=okB, rrA=okA / n, rrB=okB / n,
            net=okB - okA, recoverB=recB, loseB=loseB,
            selection_changed=changed,
            net_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            n_scenes=len(groups))
    # total
    n = sum(FULL.values())
    okA = sum(int(v['okA']) for v in picks.values())
    okB = sum(int(v['okB']) for v in picks.values())
    out['total'] = dict(pairs_present=len(picks), pairs_full=n,
                        successA=okA, successB=okB, rrA=okA / n, rrB=okB / n,
                        net=okB - okA,
                        recoverB=sum(1 for v in picks.values() if v['okB'] and not v['okA']),
                        loseB=sum(1 for v in picks.values() if not v['okB'] and v['okA']),
                        selection_changed=sum(1 for v in picks.values() if v['changed']))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='output/freereg_hybrid_weight/support_ablation.json')
    args = ap.parse_args()
    rows, cand = load()
    picks = evaluate(rows, cand)
    summary = summarize(picks)
    payload = dict(protocol=dict(
        A=f'support_w={SUPPORT_W}', B='support_w=0.0',
        same_candidates=True, same_scores=True, missing_as_failure=True,
        full_denominators=FULL, gt='cached ok labels, evaluation only',
        bootstrap='scene-cluster, 2000 resamples; net is success-count difference',
        input_files={k: v for k, v in ROWS.items()},
        candidate_files={k: v for k, v in CANDS.items()},
        n_rows=len(rows), n_selected=len(picks)), summary=summary,
        pairs={k: v for k, v in picks.items()})
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + '\n')
    csv_path = out.with_suffix('.csv')
    with csv_path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'pairs_present', 'pairs_full', 'successA', 'successB',
                    'rrA', 'rrB', 'net', 'recoverB', 'loseB', 'selection_changed',
                    'n_scenes', 'ci_low', 'ci_high'])
        for ds, v in summary.items():
            if ds == 'total':
                continue
            w.writerow([ds, v['pairs_present'], v['pairs_full'], v['successA'], v['successB'],
                        f"{v['rrA']:.6f}", f"{v['rrB']:.6f}", v['net'], v['recoverB'],
                        v['loseB'], v['selection_changed'], v['n_scenes'],
                        f"{v['net_ci95'][0]:.3f}", f"{v['net_ci95'][1]:.3f}"])
    print(json.dumps(summary, indent=1))
    print('wrote', out, csv_path)


if __name__ == '__main__':
    main()
