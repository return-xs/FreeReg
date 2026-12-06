"""Apply the dynamic router to saved candidates and write one pose file per method.

Methods written: router (dynamic), render, sparse, combo (fixed baselines).
Pose files use the same format as consensus_select --out-poses, so
freereg_renderverify/verify_selection.py evaluates them independently.
"""
import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from config import gen_config
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_dynamic.scene_profile import (candidate_stats, depth_stats,
                                          fair_sparse_scores, margin, source_stats)
from experiments.freereg_renderverify.candidates import matcher_edges
from experiments.freereg_roma_fuse.pipeline import CONFIG as TUNED
from experiments.freereg_dynamic.router import DynamicRouter
from experiments.freereg_geometry_fusion.pilot import select_pairs
from experiments.freereg_renderverify.render_score import improved_score, load_cloud

ROOT = Path(__file__).resolve().parents[2]
CAND = None
PAIRS = None
CFG = {}
ROUTER = None
CACHE = {}
INDEX = {}


def init(cand_path, split, router_cfg, datasets):
    global CAND, PAIRS, CFG, ROUTER
    enable_pose_fix()
    CAND = json.loads(Path(cand_path).read_text())
    for tag in ('roma', 'eloftr'):
        with open(ROOT / f'output/matchanything/strict_full_cache_{tag}.pkl', 'rb') as f:
            CACHE[tag] = pickle.load(f)
    INDEX.update({(ds, tuple(r['pair'])): r for ds, rows in CACHE['roma'].items() for r in rows})
    PAIRS = {}
    for ds in datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        CFG[ds] = cfg
        for p in select_pairs(cfg, split):
            PAIRS[f'{ds}|{p.scene.name}|{p.query}|{p.target}'] = p
    ROUTER = DynamicRouter(router_cfg)


def work(key):
    rec = CAND.get(key)
    if not rec or not rec['candidates']:
        return key, None
    ds, scene, q, t = key.split('|')
    p, cfg = PAIRS[key], CFG[ds]
    stage = ROOT / f'output/freereg_da3/strict-full-{ds}'
    s = torch.load(stage / scene / 'feat' / (q + '.feat.pth'), map_location='cpu')
    tt = torch.load(stage / scene / 'feat' / (t + '.feat.pth'), map_location='cpu')
    zs = np.load(s['zoe_fn']).astype(np.float64)
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    Kt = np.asarray(cfg.meta.dpt_intrinsic, np.float64)
    dpath = tt['dpt_fn'].replace('.dense.depth.png', '.depth.png')
    cloud = load_cloud(dpath, Kt, cfg.meta.dpt_scale)
    from PIL import Image
    sensor = np.array(Image.open(dpath)).astype(np.float64)
    cs = []
    for c in rec['candidates']:
        T = np.asarray(c['T'], np.float64)
        if not valid_pose(T):
            continue
        sc = improved_score(T, cloud, K, zs, grid=2, tiles=4, margin=0.10,
                            viol_w=0.0)['score']
        cs.append(dict(T=T, sparse=0.0, src=c.get('src', c['arm']),
                       arm=c['arm'], seed=int(c['seed']), render=sc))
    # unified-edge sparse inlier count, comparable across arms
    edge = INDEX.get((ds, (scene, q, t)))
    if edge is not None:
        par = TUNED['roma']
        u0, u1, Xma, _ = matcher_edges(edge, 'roma', par['conf'], par['cap'])
        fair = fair_sparse_scores([c['T'] for c in cs], edge['su'], edge['tu'],
                                  u0, u1, edge['tx'], Xma, K)
        for c, f in zip(cs, fair):
            c['sparse'] = float(f)
    if not cs:
        return key, None
    poses = [c['T'] for c in cs]
    rend = [c['render'] for c in cs]
    spars = [c['sparse'] for c in cs]
    sup = np.zeros(len(cs), int)
    for i in range(len(cs)):
        srcs = set()
        for j in range(len(cs)):
            if i == j:
                continue
            D = np.linalg.inv(poses[i]) @ poses[j]
            a = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
            if a < 5.0 and np.linalg.norm(D[:3, 3]) < 0.10:
                srcs.add(cs[j]['src'])
        srcs.discard(cs[i]['src'])
        sup[i] = 1 + len(srcs)
    st = candidate_stats(rend, spars, sup)
    prof = {}
    prof.update(depth_stats(zs))
    prof.update(source_stats(sensor))
    prof.update(st)
    prof['render_margin'] = margin(rend, st['render_pick'], poses, larger=False)
    prof['sparse_margin'] = margin(spars, st['sparse_pick'], poses, larger=True)
    combo = [rend[i] - 0.02 * np.log1p(sup[i]) for i in range(len(cs))]
    picks = dict(render=st['render_pick'], sparse=st['sparse_pick'],
                 combo=int(np.argmin(combo)),
                 router=ROUTER.choose(prof, st['render_pick'], st['sparse_pick']))
    return key, dict(pair=[scene, q, t], dataset=ds,
                     T={m: poses[i].tolist() for m, i in picks.items()},
                     pick={m: dict(arm=cs[i]['arm'], src=cs[i]['src'],
                                   seed=cs[i]['seed'])
                           for m, i in picks.items()},
                     route=ROUTER.route(prof), profile=prof)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='full')
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--router', required=True)
    ap.add_argument('--datasets', default='scannet,kitti')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = [k for k in json.loads(Path(args.candidates).read_text())
            if k.split('|')[0] in set(args.datasets.split(','))]
    with Pool(args.workers, initializer=init,
              initargs=(args.candidates, args.split,
                        json.loads(Path(args.router).read_text()),
                        args.datasets.split(','))) as pool:
        res = dict(pool.map(work, keys, chunksize=8))
    docs = {m: {} for m in ('router', 'render', 'sparse', 'combo')}
    picks = {m: {} for m in docs}
    for key, r in res.items():
        if r is None:
            continue
        for m in docs:
            docs[m][key] = dict(pair=r['pair'], dataset=r['dataset'], T=r['T'][m])
            picks[m][key] = r['pick'][m]
    for m, d in docs.items():
        (out / f'poses_{m}.json').write_text(json.dumps(d) + '\n')
        (out / f'picks_{m}.json').write_text(json.dumps(picks[m]) + '\n')
        print(m, len(d))


if __name__ == '__main__':
    main()
