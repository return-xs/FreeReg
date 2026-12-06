"""Screen the A arm (DA3 + strict + tau=0.3 + original ransacor) for control pairs.

The rows file's `ok` labels come from the three-expert selector, not from the A
arm. GPT's protocol requires control pairs that the *A arm* stably succeeds on.
This script runs A on candidate success rows and keeps the first 8 per indoor
library. It never runs B/C, so the B/C results cannot influence the freeze.

Output: freereg_unicorrn/pairs_48_screened.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.freereg_unicorrn.eval_free import (  # noqa: E402
    STAGE, a_descriptors, l2, mutual, solve, load_cached,
)
from config import gen_config  # noqa: E402
from experiments.freereg_anchor import benchmark  # noqa: E402
from experiments.freereg_unicorrn.pipeline.gen_match import pipeline_match  # noqa: E402

RGB = ['rgb_df', 'rgb_gf']
DEPTH = ['dpt_df', 'dpt_gf']
EXCLUDE_SCENE = {'3dmatch': {'7-scenes-redkitchen'}}


def prior_keys():
    keys = set()
    for rel in ['output/freereg_utonia/pilot_24_corrected.json',
                'output/freereg_utonia/pilot_60_confirm.json',
                'output/freereg_structmatch/pilot_24_final.json']:
        p = ROOT / rel
        if p.is_file():
            for r in json.loads(p.read_text()).get('rows', []):
                if 'key' in r:
                    keys.add(r['key'])
    return keys


def a_ok(rec, reps=2):
    ds, scene, q, t = rec.split('|')
    cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
    stage = STAGE[ds]
    s = load_cached(stage, scene, q)
    tt = load_cached(stage, scene, t)
    gt = benchmark.ground_truth(benchmark.Pair(ROOT / cfg.meta.base / scene, q, t), cfg)
    pm = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    smask = np.asarray(pm.match_mask('rgb', s))
    tmask = np.asarray(pm.match_mask('dpt', tt))
    a_s, a_t = a_descriptors(cfg, s, tt, smask, tmask)
    x, y = l2(a_s), l2(a_t)
    cost = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2)
    edges = mutual(cost)
    s_uv = np.asarray(s['rgb_kpts_uv'], float)[smask]
    s_xyz = np.asarray(s['rgb_kpts_xyz'], float)[smask]
    t_xyz = np.asarray(tt['dpt_kpts_xyz'], float)[tmask]
    oks = []
    for k in range(reps):
        T, _ = solve(cfg, s_uv, s_xyz, t_xyz, edges, seed=k)
        if T is None:
            oks.append(0)
            continue
        from utils.r_eval import compute_T_err
        rre, rte = compute_T_err(gt, T)
        oks.append(int(rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres))
    return all(oks)


def main():
    rows = []
    for rel in ['output/matchanything/three_expert_rows_disp.json',
                'output/matchanything/three_expert_rows_3d_disp.json']:
        rows += json.loads((ROOT / rel).read_text())
    excl = prior_keys()
    cur = json.loads((ROOT / 'experiments' / 'freereg_unicorrn/pairs_48.json').read_text())
    hard = [r for r in cur if r['label'] == 'pool_missing']
    out = list(hard)
    for ds in ['3dmatch', 'scannet']:
        pool = [r for r in rows if r['ds'] == ds and r['key'] not in excl
                and any(r['ok']) and r['key'].split('|')[1] not in EXCLUDE_SCENE.get(ds, set())]
        pool = [r for r in pool if r['key'] not in {x['key'] for x in out}]
        by_scene = {}
        for r in pool:
            by_scene.setdefault(r['key'].split('|')[1], []).append(r)
        scenes = sorted(by_scene)
        # round-robin over scenes so the 8 controls cover >=4 scenes
        cursor = {s: 0 for s in scenes}
        found, scene_hits = 0, set()
        while found < 8 and len(scene_hits) < 8:
            progress = False
            for scene in scenes:
                if found >= 8:
                    break
                lst = by_scene[scene]
                while cursor[scene] < len(lst):
                    r = lst[cursor[scene]]
                    cursor[scene] += 1
                    try:
                        if a_ok(r['key']):
                            out.append(dict(ds=ds, key=r['key'], label='baseline_success'))
                            found += 1
                            scene_hits.add(scene)
                            print('A-success', r['key'], flush=True)
                            progress = True
                            break
                    except Exception as e:
                        print('skip', r['key'], repr(e)[:80], flush=True)
            if not progress:
                break
        print(ds, 'found', found, 'scenes', sorted(scene_hits), flush=True)
    # KITTI: keep the original 16 (4 per drive)
    out += [r for r in cur if r['ds'] == 'kitti']
    (ROOT / 'experiments' / 'freereg_unicorrn/pairs_48_screened.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    from collections import Counter
    print('total', len(out), Counter((x['ds'], x['label']) for x in out))


if __name__ == '__main__':
    main()
