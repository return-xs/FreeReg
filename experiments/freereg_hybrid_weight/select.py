"""Apply the frozen hybrid selector to a saved candidate/score dump.

Input:
  --rows        JSON list produced by idea-stage/pilots/three_expert_dump.py
                (needs norm, plain, sparse, sup, scale, and the dispersion
                fields norm_disp / norm_cov / norm_tiles)
  --candidates  candidate JSON from experiments.freereg_renderverify/candidates.py
  --params      frozen parameter JSON (default hybrid.json)

Output:
  --out-poses   {key: {pair, dataset, T}} for freereg_renderverify/verify_selection.py
  --out-picks   {key: {arm, src, seed}} for the audit trail
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.freereg_da3.pose_fix import valid_pose
from .hybrid import DEFAULT, hybrid_pick

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--params', default=str(Path(__file__).with_name('hybrid.json')))
    ap.add_argument('--out-poses', required=True)
    ap.add_argument('--out-picks', required=True)
    args = ap.parse_args()
    p = json.loads(Path(args.params).read_text())
    params = {k: v for k, v in p.items() if k in DEFAULT}
    rows = json.loads((ROOT / args.rows).read_text())
    cand = json.loads((ROOT / args.candidates).read_text())
    poses, picks = {}, {}
    for r in rows:
        key = r['key']
        rec = cand.get(key)
        if not rec or not rec['candidates']:
            continue
        valid = [c for c in rec['candidates']
                 if valid_pose(np.asarray(c['T'], float))]
        if not valid:
            continue
        if 'cand_ids' not in r:
            raise KeyError('score dump has no candidate identity list: ' + key)
        ids = [[c['arm'], int(c['seed'])] for c in valid]
        if ids != [list(x) for x in r['cand_ids']]:
            raise ValueError('candidate identity/order mismatch: ' + key)
        n = len(ids)
        for k in ('norm', 'plain', 'sparse', 'sup', 'scale',
                  'norm_disp', 'norm_cov', 'norm_tiles'):
            if k in r and len(r[k]) != n:
                raise ValueError(f'score field {k} length {len(r[k])} != {n}: ' + key)
        if len(r['norm']) != n:
            raise ValueError('score length != candidate count: ' + key)
        j, _ = hybrid_pick(r, params)
        c = valid[j]
        ds, scene, q, t = key.split('|')
        poses[key] = dict(pair=[scene, q, t], dataset=ds,
                          T=np.asarray(c['T'], float).tolist())
        picks[key] = dict(arm=c['arm'], src=c.get('src', c['arm']),
                          seed=int(c['seed']))
    (ROOT / args.out_poses).write_text(json.dumps(poses) + '\n')
    (ROOT / args.out_picks).write_text(json.dumps(picks) + '\n')
    print('pairs', len(poses))


if __name__ == '__main__':
    main()
