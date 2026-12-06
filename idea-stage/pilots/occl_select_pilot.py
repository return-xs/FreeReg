"""Pilot: does an occlusion-aware render likelihood select better candidates?

For a fixed sample of pairs (all failures plus a control sample of successes),
score every saved candidate under four variants and compare top-1 success:

  norm     the frozen scale-normalised tile score used by the current method
  blind    symmetric tile score with a global scale (recomputed here)
  robust   scale and tiles fitted only on pixels within +-15% after iterative
           re-weighting; occluded pixels are ignored
  carve    robust plus a free-space violation penalty (space-carving constraint)

Success uses the dataset RR thresholds. Ground truth is for evaluation only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import gen_config  # noqa: E402
from freereg_anchor import benchmark  # noqa: E402
from freereg_geometry_fusion.pilot import select_pairs  # noqa: E402
from freereg_renderverify.render_score import load_cloud  # noqa: E402
from utils.r_eval import compute_T_err  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    'occl_diag', Path(__file__).with_name('occl_aware_diag.py'))
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
score_variants = _m.score_variants

STAGE = {ds: f'output/freereg_da3/strict-full-{ds}'
         for ds in ('3dmatch', 'scannet', 'kitti')}
CANDS = {'3dmatch': 'output/matchanything/full_cand_3dmatch.json',
         'scannet': 'output/matchanything/full_cand.json',
         'kitti': 'output/matchanything/full_cand.json'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default='3dmatch,scannet')
    ap.add_argument('--good-sample', type=int, default=200)
    ap.add_argument('--select-errors', action='store_true',
                    help='keep only pairs where the pool has a correct candidate '
                         'but the frozen hybrid selector picks a wrong one')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cfgs, stages, pairs, cands = {}, {}, {}, {}
    for ds in args.datasets.split(','):
        cfgs[ds] = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stages[ds] = ROOT / STAGE[ds]
        cands[ds] = json.loads((ROOT / CANDS[ds]).read_text())
        for p in select_pairs(cfgs[ds], 'full'):
            pairs[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p

    rows = []
    for f in ('output/matchanything/three_expert_rows_3d_disp.json',
              'output/matchanything/three_expert_rows_disp.json'):
        rows += json.loads((ROOT / f).read_text())
    rows = [r for r in rows if r['ds'] in cfgs]
    if args.select_errors:
        from freereg_hybrid_weight.hybrid import DEFAULT, hybrid_pick
        todo = []
        for r in rows:
            if not any(r['ok']):
                continue
            try:
                i, _ = hybrid_pick(r, dict(DEFAULT, support_w=0.02))
            except Exception:
                continue
            if not r['ok'][i]:
                todo.append(r)
        print('selection errors', len(todo), flush=True)
    else:
        fail = [r for r in rows if not any(r['ok'])]
        good = [r for r in rows if any(r['ok'])]
        rng = np.random.default_rng(0)
        pick = rng.choice(len(good), min(args.good_sample, len(good)), replace=False)
        todo = fail + [good[i] for i in pick]
    if args.limit:
        todo = todo[:args.limit]

    out = []
    for n, r in enumerate(todo):
        ds, key = r['ds'], r['key']
        if key not in cands[ds] or key not in pairs:
            continue
        p, cfg = pairs[key], cfgs[ds]
        gt = benchmark.ground_truth(p, cfg)
        rr = (cfg.eval.rr.r_thres, cfg.eval.rr.t_thres)
        q = torch.load(stages[ds] / p.scene.name / 'feat' / (p.query + '.feat.pth'),
                       map_location='cpu')
        t = torch.load(stages[ds] / p.scene.name / 'feat' / (p.target + '.feat.pth'),
                       map_location='cpu')
        zs = np.load(q['zoe_fn']).astype(np.float64)
        K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
        cloud = load_cloud(t['dpt_fn'].replace('.dense.depth.png', '.depth.png'),
                           np.asarray(cfg.meta.dpt_intrinsic, np.float64),
                           cfg.meta.dpt_scale)
        rec = dict(key=key, ds=ds, group=('fail' if not any(r['ok']) else 'good'),
                   cands=[])
        for c in cands[ds][key]['candidates']:
            T = np.asarray(c['T'], float)
            v = score_variants(T, cloud, K, zs)
            rre, rte = compute_T_err(gt, T)
            ok = bool(rre < rr[0] and rte < rr[1])
            rec['cands'].append(dict(arm=c['arm'], seed=c['seed'], ok=ok,
                                     rre=float(rre), rte=float(rte), **v))
        out.append(rec)
        if (n + 1) % 100 == 0:
            print(n + 1, 'done', flush=True)
    Path(args.out).write_text(json.dumps(out) + '\n')
    print('wrote', args.out, len(out))


if __name__ == '__main__':
    main()
