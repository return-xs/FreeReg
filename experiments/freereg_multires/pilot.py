"""多分辨率源侧几何描述子：24 对困难样本 + 60 对回归小试。

只做推理并保存；真值只在 ``score.py`` 读取。所有对照共用同一批关键点、同一目标
特征、同一 τ=0.3 剪枝、同一求解器；源三维坐标不随分辨率改写。

臂：
- ``orig``：原缓存几何描述子 + 原匹配（精确基线）。
- ``fix100`` / ``fix080`` / ``fix125``：固定源侧分辨率（含 1.0），其余同原。
- ``multi``：距离表 D(i,j)=min_k d(i,k,j) 上做原互选（主规则）。
- ``randres``：每个源关键点随机选一档真实描述子，再做原互选。
- ``union``：各档分别互选后按 (i,j) 去重合并。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
import types
import importlib.machinery
if 'wandb' not in sys.modules:
    _w = types.ModuleType('wandb')
    for _n in ('init', 'log', 'finish', 'watch', 'config'):
        setattr(_w, _n, lambda *a, **k: None)
    _w.__spec__ = importlib.machinery.ModuleSpec('wandb', None)
    sys.modules['wandb'] = _w

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_da3.pose_fix import enable as enable_pose_fix, valid_pose
from experiments.freereg_multires.pipeline.gen_match import pipeline_match
from experiments.freereg_multires.multires_feat import extract_frame
from experiments.freereg_multires.multires_match import (distance_table, merged_source,
                                             random_res, top1, union)
from experiments.freereg_multires.scale_prune_ref import prune_edges
from experiments.freereg_multires.pnp_solve_ref import solve_pnp

ROOT = Path(__file__).resolve().parents[2]
RGB, DEPTH = ['rgb_df', 'rgb_gf'], ['dpt_df', 'dpt_gf']
TAU = 0.3
PNP_PX = 20.0
REPEATS = 3
ZETAS = (1.0, 0.8, 1.25)          # 顺序固定；1.0 优先
FIX_NAMES = {1.0: 'fix100', 0.8: 'fix080', 1.25: 'fix125'}


def select_pairs(cfg, split):
    pairs = list(benchmark.pairs(cfg))
    groups = {}
    for p in pairs:
        if p.scene != pairs[0].scene:
            groups.setdefault(p.scene, {}).setdefault(p.query, p)
    side = 0 if split == 'development' else 1
    selected = []
    for scene in sorted(groups)[side::2][:3]:
        queries = list(groups[scene].values())
        selected.extend(queries[i] for i in
                        np.linspace(0, len(queries) - 1, min(4, len(queries)), dtype=int))
    return selected


def pairs_from_keys(cfg, keys):
    by = {}
    for p in benchmark.pairs(cfg):
        by['|'.join([cfg.name, p.scene.name, p.query, p.target])] = p
    return [by[k] for k in keys]


def stage_for(ds, split):
    if split == '24':
        return f'output/freereg_da3/strict-full-{ds}'
    return f'output/freereg_da3/{"dev" if split == "development" else "confirmation"}-{ds}'


def feature_path(stage, pair, frame):
    return Path(stage) / pair.scene.name / 'feat' / (frame + '.feat.pth')


def _se3(base, src, tgt, edges, scaling):
    match = np.ascontiguousarray(edges, dtype=np.int32)
    if len(match) < 5:
        return None, None
    inlier, T = base.processor.run(src, tgt, match, scaling)
    return T, inlier


def _pnp(s, t, edges, cfg, seed):
    T, _ = solve_pnp(edges, s, t, cfg, seed=seed, thresh=PNP_PX)
    if T is None or not valid_pose(T):
        return None
    return T


def solve_arms(base, s, t, cfg, edges, repeats, tag):
    q = np.asarray(s['rgb_kpts_xyz'], np.float64)
    p = np.asarray(t['dpt_kpts_xyz'], np.float64)
    out = {}
    Ts, inl = [], None
    for seed in range(repeats):
        np.random.seed(seed)
        T, i = _se3(base, q, p, edges, base.scaling)
        Ts.append(T if (T is not None and valid_pose(T)) else np.full((4, 4), np.nan))
        if seed == 0:
            inl = i
    out['T_%s_3d3d' % tag] = np.stack(Ts)
    if inl is not None and len(inl):
        out['inlier_%s_3d3d' % tag] = np.asarray(inl, np.int32).reshape(-1)
    Ts = [_pnp(s, t, edges, cfg, seed) for seed in range(repeats)]
    out['T_%s_pnp' % tag] = np.stack(
        [T if T is not None else np.full((4, 4), np.nan) for T in Ts])
    return out


def run_pair(cfg, stage, pair, desc_cache, repeats, save_path):
    s, t = (torch.load(feature_path(stage, pair, f), map_location='cpu')
            for f in (pair.query, pair.target))
    for item, frame in ((s, pair.query), (t, pair.target)):
        item['to_fn'] = str(feature_path(stage, pair, frame))
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    tf_merged = base.feature_merge_on_kpts(list(tf), t, 'dpt')

    zetas, desc = extract_frame(
        cfg, np.load(s['zoe_fn']), s['rgb_kpts_xyz'],
        cache_dir=desc_cache, scene=pair.scene.name, frame=pair.query,
        zetas=ZETAS)
    order = [round(float(z), 4) for z in zetas]
    if order != [1.0, 0.8, 1.25]:
        raise RuntimeError('unexpected zeta order: %s' % order)
    out = dict(desc_zetas=zetas.astype(np.float32),
               n_keypoints=np.array([len(s['rgb_kpts_xyz'])]))
    stats = {}

    # 原臂（精确缓存描述子）
    sf_orig = base.feature_merge_on_kpts(list(sf), s, 'rgb')
    pps_orig = base.feature_match(s, t, sf_orig, tf_merged)
    kept_orig, _, st = prune_edges(pps_orig, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                   tau=TAU, seed=0)
    out['pps'] = pps_orig.astype(np.int32)
    out['kept_orig'] = kept_orig.astype(np.int32)
    stats['orig'] = st
    out.update(solve_arms(base, s, t, cfg, kept_orig, repeats, 'orig'))

    # 固定分辨率臂（三档，含 1.0）
    for k, z in enumerate(zetas):
        name = FIX_NAMES[round(float(z), 4)]
        sf_fix = merged_source(base, sf, s, desc[k])
        pps = base.feature_match(s, t, sf_fix, tf_merged)
        kept, _, st = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                  tau=TAU, seed=0)
        out['kept_' + name] = kept.astype(np.int32)
        stats[name] = st
        out.update(solve_arms(base, s, t, cfg, kept, repeats, name))

    # 主规则：距离表 + 原互选
    pps_m, ks, mstats = distance_table(base, sf, tf, s, t, desc)
    kept_m, _, st = prune_edges(pps_m, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                tau=TAU, seed=0)
    out['pps_multi'] = pps_m.astype(np.int32)
    out['kept_multi'] = kept_m.astype(np.int32)
    out['k_multi'] = ks.astype(np.int32)
    stats['multi'] = dict(mstats, prune=st)
    out.update(solve_arms(base, s, t, cfg, kept_m, repeats, 'multi'))

    # 随机档位对照
    pps_r, pick, rstats = random_res(base, sf, tf, s, t, desc)
    kept_r, _, _ = prune_edges(pps_r, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                               tau=TAU, seed=0)
    out['kept_randres'] = kept_r.astype(np.int32)
    out['pick_randres'] = pick.astype(np.int32)
    stats['randres'] = rstats
    out.update(solve_arms(base, s, t, cfg, kept_r, repeats, 'randres'))

    # 普通多分辨率并集对照
    pps_u, ustats = union(base, sf, tf, s, t, desc)
    kept_u, _, _ = prune_edges(pps_u, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                               tau=TAU, seed=0)
    out['kept_union'] = kept_u.astype(np.int32)
    stats['union'] = ustats
    out.update(solve_arms(base, s, t, cfg, kept_u, repeats, 'union'))

    # top-1 候选索引（不读真值），用于评分进程算排名指标
    for name, arr in top1(base, sf, tf, s, t, desc).items():
        out[name] = arr.astype(np.int32)

    out['stats'] = json.dumps(stats)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **out,
                            pair=np.array(pair.key, dtype='<U128'))
    return dict(pair=pair.key, n_edges=len(pps_orig), n_kept_orig=len(kept_orig),
                n_multi=len(pps_m), n_kept_multi=len(kept_m), n_union=len(kept_u),
                k_counts=mstats.get('n_after_collapse'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['24', 'development', 'confirmation'],
                    default='24')
    ap.add_argument('--datasets', nargs='+', default=['3dmatch', 'scannet'])
    ap.add_argument('--repeats', type=int, default=REPEATS)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--save-dir', type=Path, required=True)
    ap.add_argument('--desc-cache', type=Path,
                    default=ROOT / 'output/freereg_multires/desc')
    args = ap.parse_args()
    enable_pose_fix()
    args.out.mkdir(parents=True, exist_ok=True)
    keys24 = []
    if args.split == '24':
        d = json.load(open(ROOT / 'output/freereg_utonia/pilot_24_corrected.json'))
        keys24 = [r['key'] for r in d['rows']]
    rows = []
    for ds in args.datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / stage_for(ds, args.split)
        if args.split == '24':
            pairs = pairs_from_keys(cfg, [k for k in keys24 if k.startswith(ds + '|')])
        else:
            pairs = select_pairs(cfg, args.split)
        for idx, pair in enumerate(pairs):
            if args.limit and idx >= args.limit:
                break
            save = args.save_dir / args.split / f'{ds}-{idx:02d}.npz'
            r = run_pair(cfg, stage, pair, args.desc_cache, args.repeats, save)
            r.update(dataset=ds, idx=idx)
            rows.append(r)
            print('%-8s %-40s edges %3d kept %3d multi %3d kept %3d union %3d'
                  % (ds, '/'.join(pair.key[1:]), r['n_edges'], r['n_kept_orig'],
                     r['n_multi'], r['n_kept_multi'], r['n_union']), flush=True)
    (args.out / 'run.json').write_text(json.dumps(dict(
        split=args.split, datasets=args.datasets, repeats=args.repeats,
        tau=TAU, pnp_px=PNP_PX, zetas=list(ZETAS)), indent=1) + '\n')
    (args.out / 'pairs.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
