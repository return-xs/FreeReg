"""Apply the frozen three-expert fusion rule and save poses for verification."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose

ROOT = Path(__file__).resolve().parents[2]


def ranks(v, lower_better):
    # average ranks so tied scores (common for the integer sparse expert) do
    # not depend on candidate order; 0 is the best rank
    x = np.asarray(v, dtype=float)
    if not lower_better:
        x = -x
    return rankdata(x, method='average') - 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows', default='output/matchanything/three_expert_rows.json')
    ap.add_argument('--candidates', default='output/matchanything/full_cand.json')
    ap.add_argument('--prefix', default='output/matchanything/three_expert')
    args = ap.parse_args()
    enable_pose_fix()
    rows = json.load(open(ROOT / args.rows))
    cand = json.loads((ROOT / args.candidates).read_text())
    out = {m: {} for m in ('fusion', 'plain', 'norm', 'sparse')}
    pick_doc = {}
    for r in rows:
        rec = cand[r['key']]
        valid = [c for c in rec['candidates'] if valid_pose(np.asarray(c['T']))]
        poses = [np.asarray(c['T']) for c in valid]
        if len(poses) != len(r['ok']):
            raise ValueError(f'candidate count mismatch {r["key"]}: {len(poses)} vs {len(r["ok"])}')
        rp = ranks(r['plain'], True)
        rn = ranks(r['norm'], True)
        rs = ranks(r['sparse'], False)
        # deterministic final tie-break: lower fused score, then more sparse
        # inliers, then smaller candidate index
        sp = np.asarray(r['sparse'], float)
        if r['log_depth'] < 1.2:
            fused = 0.7 * rn + 0.3 * rp
        else:
            fused = 0.5 * rn + 0.5 * rs - 0.02 * np.log1p(np.asarray(r['sup']))
        pick = int(np.lexsort((np.arange(len(sp)), -sp, fused))[0])
        picks = dict(fusion=pick, plain=int(np.argmin(r['plain'])),
                     norm=int(np.argmin(r['norm'])), sparse=int(np.argmax(r['sparse'])))
        ds, scene, q, t = r['key'].split('|')
        pick_doc[r['key']] = {}
        for m, i in picks.items():
            out[m][r['key']] = dict(pair=[scene, q, t], dataset=ds, T=poses[i].tolist())
            c = valid[i]
            pick_doc[r['key']][m] = dict(arm=c['arm'], src=c.get('src', c['arm']),
                                         seed=int(c['seed']))
    pick_dir = Path(args.prefix).parent / (Path(args.prefix).name + '_picks')
    pick_dir.mkdir(parents=True, exist_ok=True)
    for m, d in out.items():
        (ROOT / f'{args.prefix}_{m}.json').write_text(json.dumps(d) + '\n')
        (pick_dir / f'picks_{m}.json').write_text(json.dumps(
            {k: v[m] for k, v in pick_doc.items()}) + '\n')
        print(m, len(d))


if __name__ == '__main__':
    main()
