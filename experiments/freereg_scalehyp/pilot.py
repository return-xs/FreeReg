"""Ex-Sim(3)-Reg 选择器在 FreeReg 冻结 60 对上的对照小试。

只做推理并保存：每对保存原互选边、tau=0.3 剪枝边、Ex-Sim3 候选内点边，以及
各臂 3 次固定种子的 4x4 位姿。真值与评测深度只在 ``score.py`` 里读取。

臂：
- ``orig3d``：tau=0.3 剪枝边 + 原带尺度三维—三维求解（当前候选口径）。
- ``pnp``：同一批边 + 20 px PnP（已有 57/60 口径）。
- ``exsim3``：原互选边 + Ex-Sim3 尺度假设族选候选 + FreeReg 无尺度 SE(3)。
- ``exsim3_pnp``：Ex-Sim3 的 SE(3) 位姿先做 16 px 二维重投影判内点，再 PnP。
- ``shuffle``：同 ``exsim3_pnp``，但源侧深度行整体打乱（对照）。

不训练；不读目标 RGB；不改原默认；所有随机源固定。
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

# timm 会拉起 wandb，而本机 Python 3.8 的 prometheus_client 在导入期就会报错；
# 仓库内多个小试都先用空模块占位，这里沿用同一做法（不改变任何推理逻辑）。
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
from experiments.freereg_scalehyp.pipeline.gen_match import pipeline_match

from .exsim3_lite import reprojection_inliers, select_candidates
from .scale_prune_ref import prune_edges
from .pnp_solve_ref import solve_pnp

ROOT = Path(__file__).resolve().parents[2]
RGB, DEPTH = ['rgb_df', 'rgb_gf'], ['dpt_df', 'dpt_gf']
STAGES = {
    ('3dmatch', 'development'): 'output/freereg_da3/dev-3dmatch',
    ('kitti', 'development'): 'output/freereg_da3/dev-kitti',
    ('scannet', 'development'): 'output/freereg_da3/dev-scannet',
    ('3dmatch', 'confirmation'): 'output/freereg_da3/confirmation-3dmatch',
    ('kitti', 'confirmation'): 'output/freereg_da3/confirmation-kitti',
    ('scannet', 'confirmation'): 'output/freereg_da3/confirmation-scannet',
}
TAU = 0.3
REPROJ_PX = 16.0
PNP_PX = 20.0
REPEATS = 3


def select_pairs(cfg, split):
    """与 pnp_pilot 相同的历史切分，保证 60 对逐对可比。"""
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
    if not selected:
        raise ValueError(f'no pairs in {split}')
    return selected


def feature_path(stage, pair, frame):
    return Path(stage) / pair.scene.name / 'feat' / (frame + '.feat.pth')


def _match(base, s, t, pair):
    sf, tf = base.feature_pca_and_aggregate(s, t, pair.query, pair.target)
    fused = [base.feature_merge_on_kpts(sf, s, 'rgb'),
             base.feature_merge_on_kpts(tf, t, 'dpt')]
    return base.feature_match(s, t, *fused)


def _se3(base, src, tgt, edges, scaling):
    match = np.ascontiguousarray(edges, dtype=np.int32)
    if len(match) < 5:
        from utils.utils import random_se3
        return random_se3()
    return base.processor.run(src, tgt, match, scaling)[1]


def _pnp(s, t, edges, cfg, seed):
    T, _ = solve_pnp(edges, s, t, cfg, seed=seed, thresh=PNP_PX)
    if T is None or not valid_pose(T):
        from utils.utils import random_se3
        return random_se3()
    return T


def run_pair(cfg, stage, pair, repeats, save_path):
    s, t = (torch.load(feature_path(stage, pair, f), map_location='cpu')
            for f in (pair.query, pair.target))
    base = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    pps = _match(base, s, t, pair)
    kept, _, prune_stats = prune_edges(pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                                       tau=TAU, seed=0)
    q = np.asarray(s['rgb_kpts_xyz'], np.float64)
    p = np.asarray(t['dpt_kpts_xyz'], np.float64)
    uv = np.asarray(s['rgb_kpts_uv'], np.float64)
    K = np.asarray(cfg.meta.rgb_intrinsic, np.float64)
    d_thr = float(cfg.reg.ransac.zoe_ird)

    t0 = perf_counter()
    cand, cand_stats = select_candidates(uv, q, p, pps, d_thr=d_thr, seed=0)
    t_select = perf_counter() - t0

    out = dict(pps=pps.astype(np.int32), kept=kept.astype(np.int32),
               prune=json.dumps(prune_stats), cand=json.dumps(cand_stats))
    times = dict(select=t_select)

    # A/B：同一批 tau=0.3 边
    Ts3, Tsp = [], []
    for seed in range(repeats):
        t0 = perf_counter()
        Ts3.append(_se3(base, q, p, kept, base.scaling))
        times.setdefault('orig3d', []).append(perf_counter() - t0)
        t0 = perf_counter()
        Tsp.append(_pnp(s, t, kept, cfg, seed))
        times.setdefault('pnp', []).append(perf_counter() - t0)
    out['T_orig3d'] = np.stack(Ts3)
    out['T_pnp'] = np.stack(Tsp)

    # C/D：Ex-Sim3 候选
    if cand is None:
        out['exsim_inliers'] = kept.astype(np.int32)
        out['T_exsim3'] = np.stack(Ts3)
        out['T_exsim3_pnp'] = np.stack(Tsp)
        out['T_shuffle'] = np.stack(Tsp)
        out['cand_fallback'] = 1
    else:
        M = len(cand['src'])
        m = np.stack([np.arange(M), np.arange(M)], 1)
        Tex = []
        for seed in range(repeats):
            np.random.seed(seed)
            t0 = perf_counter()
            Tex.append(_se3(base, cand['src'], cand['tgt'], m, False))
            times.setdefault('exsim3', []).append(perf_counter() - t0)
        out['T_exsim3'] = np.stack(Tex)
        # 用第一次（固定种子 0）位姿判内点，再对该内点集做 PnP
        mask, err = reprojection_inliers(Tex[0], uv, p, pps, K, REPROJ_PX)
        if int(mask.sum()) >= 6:
            inl = pps[mask]
        else:
            inl = kept
        out['exsim_inliers'] = inl.astype(np.int32)
        out['reproj_err'] = err.astype(np.float32)
        # 同规模随机边对照：只改变“选了哪些边”，不改变边数
        rng_r = np.random.RandomState(20261205)
        n_rand = min(len(inl), len(pps))
        rand_idx = np.sort(rng_r.choice(len(pps), n_rand, replace=False))
        out['random_inliers'] = pps[rand_idx].astype(np.int32)
        Tr = []
        for seed in range(repeats):
            t0 = perf_counter()
            Tr.append(_pnp(s, t, pps[rand_idx], cfg, seed))
            times.setdefault('random', []).append(perf_counter() - t0)
        out['T_random'] = np.stack(Tr)
        Tep = []
        for seed in range(repeats):
            t0 = perf_counter()
            Tep.append(_pnp(s, t, inl, cfg, seed))
            times.setdefault('exsim3_pnp', []).append(perf_counter() - t0)
        out['T_exsim3_pnp'] = np.stack(Tep)

        # E：打乱源侧深度行（固定置换），其余完全相同
        rng = np.random.RandomState(20261205)
        perm = rng.permutation(len(q))
        cand_sh, _ = select_candidates(uv, q[perm], p, pps, d_thr=d_thr, seed=0)
        if cand_sh is None:
            out['T_shuffle'] = np.stack(Tep)
        else:
            Ms = len(cand_sh['src'])
            ms = np.stack([np.arange(Ms), np.arange(Ms)], 1)
            Tsh = []
            for seed in range(repeats):
                np.random.seed(seed)
                Tsh.append(_se3(base, cand_sh['src'], cand_sh['tgt'], ms, False))
            mask_sh, _ = reprojection_inliers(Tsh[0], uv, p, pps, K, REPROJ_PX)
            inl_sh = pps[mask_sh] if int(mask_sh.sum()) >= 6 else kept
            Tshp = []
            for seed in range(repeats):
                Tshp.append(_pnp(s, t, inl_sh, cfg, seed))
            out['T_shuffle'] = np.stack(Tshp)
        out['shuffle_inliers'] = inl_sh.astype(np.int32)

    out['times'] = json.dumps({k: float(np.median(v)) for k, v in times.items()})
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **out,
                            pair=np.array(pair.key, dtype='<U128'))
    return dict(pair=pair.key, n_edges=int(len(pps)), n_kept=int(len(kept)),
                n_exsim=int(len(out['exsim_inliers'])),
                s0=cand_stats.get('s0'), fallback=cand_stats.get('fallback'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['development', 'confirmation'],
                    default='development')
    ap.add_argument('--datasets', nargs='+', default=['3dmatch', 'kitti', 'scannet'])
    ap.add_argument('--repeats', type=int, default=REPEATS)
    ap.add_argument('--limit', type=int, default=0, help='smoke only: first N pairs per dataset')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--save-dir', type=Path, required=True)
    args = ap.parse_args()
    enable_pose_fix()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in args.datasets:
        cfg = gen_config(str(ROOT / 'config' / (ds + '.yaml')))
        stage = ROOT / STAGES[(ds, args.split)]
        for idx, pair in enumerate(select_pairs(cfg, args.split)):
            if args.limit and idx >= args.limit:
                break
            save = args.save_dir / args.split / f'{ds}-{idx:02d}.npz'
            r = run_pair(cfg, stage, pair, args.repeats, save)
            r['dataset'] = ds
            r['idx'] = idx
            rows.append(r)
            print('%-8s %s edges %3d kept %3d exsim %3d s0 %.3f %s'
                  % (ds, '/'.join(pair.key), r['n_edges'], r['n_kept'],
                     r['n_exsim'], r['s0'] or 0.0, r['fallback'] or ''), flush=True)
    (args.out / 'run.json').write_text(json.dumps(dict(
        split=args.split, datasets=args.datasets, repeats=args.repeats,
        tau=TAU, reproj_px=REPROJ_PX, pnp_px=PNP_PX), indent=1) + '\n')
    (args.out / 'pairs.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
