"""Paired FreeReg dg pilot. Run inference, then score in a separate process."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark  # existing dataset adapters only
from .gen_eval import pipeline_eval
from .depth_support import rgb_geometry_valid


ROOT = Path(__file__).resolve().parents[2]
MODES = ('original', 'masked')


def select_pairs(cfg, split):
    pairs = list(benchmark.pairs(cfg))
    if split == 'smoke':
        return pairs[:2]
    if split == 'full':
        return pairs
    groups = {}
    for p in pairs:
        if p.scene != pairs[0].scene:
            groups.setdefault(p.scene, {}).setdefault(p.query, p)
    if split in ('novel', 'tune', 'holdout'):
        if split == 'novel':
            from experiments.freereg_roma_fuse.novel import NOVEL_SCENES, PAIRS_PER_SCENE
            scene_map = NOVEL_SCENES
        else:
            from experiments.freereg_roma_fuse.tune import (TUNE_SCENES, HOLDOUT_SCENES,
                                                PAIRS_PER_SCENE)
            scene_map = TUNE_SCENES if split == 'tune' else HOLDOUT_SCENES
        by_name = {p.scene.name: p.scene for p in pairs}
        selected = []
        for name in scene_map.get(str(cfg.name), []):
            if name not in by_name or by_name[name] not in groups:
                raise ValueError(f'{split} scene missing: {name}')
            queries = list(groups[by_name[name]].values())
            n = min(PAIRS_PER_SCENE, len(queries))
            selected.extend(queries[i] for i in np.linspace(0, len(queries) - 1, n, dtype=int))
        if not selected:
            if split != 'novel':
                return []
            return []
        return selected
    side = 0 if split == 'development' else 1
    selected = []
    for scene in sorted(groups)[side::2][:3]:
        queries = list(groups[scene].values())
        selected.extend(queries[i] for i in np.linspace(0, len(queries)-1, min(4, len(queries)), dtype=int))
    if not selected:
        raise ValueError(f'no pairs in {split}')
    return selected
RGB, DEPTH = ['rgb_df', 'rgb_gf'], ['dpt_df', 'dpt_gf']


def metadata(cfg, chosen, out):
    metas = {}
    for p in chosen:
        scene = metas.setdefault(p.scene.name, {'frames': {}, 'pairs': []})
        for frame in (p.query, p.target):
            if frame in scene['frames']:
                continue
            dpt = p.path(frame, '.dense.depth.png' if cfg.meta.densify else '.depth.png')
            if not dpt.is_file():
                raise FileNotFoundError(dpt)
            stage = out / p.scene.name
            feature = stage / 'feat' / (frame + '.feat.pth')
            zoe = stage / 'zoe' / (frame + '.depth.gen.npy')
            feature.parent.mkdir(parents=True, exist_ok=True)
            zoe.parent.mkdir(parents=True, exist_ok=True)
            scene['frames'][frame] = dict(q_id=frame, rgb_fn=str(p.path(frame, '.color.png')),
                                          dpt_fn=str(dpt), dpt_scale=cfg.meta.dpt_scale,
                                          to_fn=str(feature), zoe_fn=str(zoe))
        scene['pairs'].append(p)
    return metas


def feature_path(run, cache, pair, frame):
    return (cache or run) / pair.scene.name / 'feat' / (frame + '.feat.pth')


def prediction_path(run, mode, pair):
    return run / mode / pair.scene.name / (pair.query + '-' + pair.target + '.trans.npz')


@torch.no_grad()
def infer(cfg, args):
    from pipeline.gen_match import pipeline_match as Original
    from .gen_match import pipeline_match as Masked

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    chosen = select_pairs(cfg, args.split)
    metas = metadata(cfg, chosen, out)
    if args.cache is None:
        from .gen_feat import pipeline_feat
        from .gen_zoe import pipeline_zoe

        hub = torch.hub.load

        def local_midas(path, *a, **kw):
            if path == '/home/data/return/MiDaS' and kw.get('source') == 'local':
                path = str(ROOT.parent / 'MiDaS')
            return hub(path, *a, **kw)

        with patch.object(torch.hub, 'load', local_midas):
            pipeline_zoe(cfg).run(metas)
        pipeline_feat(cfg).run(metas)

    runners = [Original(cfg, RGB, DEPTH, 'se3', [1, 1]),
               Masked(cfg, RGB, DEPTH, 'se3', [1, 1], support_rule=args.support_rule)]
    timings = []
    for idx, pair in enumerate(chosen):
        frames = metas[pair.scene.name]['frames']
        s, t = (torch.load(feature_path(out, args.cache, pair, frame), map_location='cpu')
                for frame in (pair.query, pair.target))
        # Keep the same run's ZoeDepth; rebase output paths for joint PCA only.
        for item, name in ((s, pair.query), (t, pair.target)):
            zoe = item['zoe_fn']
            item.update(frames[name])
            item['zoe_fn'] = zoe
        baseline = runners[0]
        sf, tf = baseline.feature_pca_and_aggregate(s, t, pair.query, pair.target)
        fused = [baseline.feature_merge_on_kpts(sf, s, 'rgb'),
                 baseline.feature_merge_on_kpts(tf, t, 'dpt')]
        secs, solved = {}, []
        order = list(zip(MODES, runners))[::1 if idx % 2 == 0 else -1]
        for mode, runner in order:
            torch.cuda.synchronize()
            start = perf_counter()
            pps = runner.feature_match(s, t, *fused)
            torch.cuda.synchronize()
            secs[mode] = perf_counter() - start
            transform = next((pose for previous, pose in solved if np.array_equal(pps, previous)), None)
            if transform is None:
                np.random.seed(args.seed + idx)  # Open3D 0.11.2 has no exposed seed.
                transform = runners[1].solve_pose(s, t, pps)
                solved.append((pps, transform))
            fn = prediction_path(out, mode, pair)
            fn.parent.mkdir(parents=True, exist_ok=True)
            np.savez(fn, pps=pps, Tpre=transform, source_type='rgb', target_type='dpt')
        timings.append(secs)
        print(pair.key, secs, flush=True)
    manifest = dict(dataset=args.dataset, cache=str(args.cache) if args.cache else None,
                    split=args.split, seed=args.seed, support_rule=args.support_rule,
                    pairs=[p.key for p in chosen], matching_seconds=timings)
    (out / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n')


def score(cfg, args):
    out = args.out
    manifest = json.loads((out / 'run.json').read_text())
    if manifest['dataset'] != args.dataset:
        raise ValueError('dataset does not match the inference run')
    cache = Path(manifest['cache']) if manifest['cache'] else None
    scorer = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    selected = select_pairs(cfg, manifest['split'])
    if [list(p.key) for p in selected] != manifest['pairs']:
        raise ValueError('inference and scoring pair lists differ')
    from utils.r_eval import compute_T_err

    result = {mode: [] for mode in MODES}
    changes = []
    for pair in selected:
        s, t = (torch.load(feature_path(out, cache, pair, frame), map_location='cpu')
                for frame in (pair.query, pair.target))
        depth_suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
        for item, frame, side, suffix in [(s, pair.query, 'rgb', '.color.gtd.png'),
                                          (t, pair.target, 'dpt', '.depth.gtd.png')]:
            fn = pair.path(frame, suffix)
            item[side + '_gtd'] = benchmark.read_depth(fn if fn.is_file() else pair.path(frame, depth_suffix),
                                                       cfg.meta.dpt_scale)
        gt = benchmark.ground_truth(pair, cfg)
        src_xyz, src_evaluable = scorer.eval_mask('rgb', s)
        dst_xyz, dst_evaluable = scorer.eval_mask('dpt', t)
        match_sets = {}
        for mode in MODES:
            with np.load(prediction_path(out, mode, pair), allow_pickle=False) as saved:
                pps, pose = saved['pps'], saved['Tpre']
                if (saved['source_type'].item(), saved['target_type'].item()) != ('rgb', 'dpt'):
                    raise ValueError('unexpected predicted pose direction')
            if pps.ndim != 2 or pps.shape[1] != 2 or not np.issubdtype(pps.dtype, np.integer):
                raise ValueError('unexpected match array shape or dtype')
            for i, size in enumerate((len(s['rgb_kpts_uv']), len(t['dpt_kpts_uv']))):
                if np.any((pps[:, i] < 0) | (pps[:, i] >= size)) or len(np.unique(pps[:, i])) != len(pps):
                    raise ValueError('invalid or non-mutual saved match indices')
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError('invalid saved transform')
            a, b = scorer.eval_pair('rgb', 'dpt', s, t, pps)
            distances = np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1)
            correct = int(np.count_nonzero(distances < cfg.eval.ir.thres))
            ir = correct / len(a) if len(a) else 0.
            rre, rte = map(float, compute_T_err(gt, pose))
            if not np.isfinite([rre, rte]).all():
                raise ValueError('invalid pose error')
            match_sets[mode] = set(map(tuple, pps.tolist()))
            result[mode].append(dict(pair=pair.key, matches=len(pps), scored=len(a), correct=correct, ir=ir,
                                     original_ir=float(np.mean(scorer.ir_cal(a, b, gt) < cfg.eval.ir.thres)),
                                     fmr=ir > 0.05, rr=rre < cfg.eval.rr.r_thres and rte < cfg.eval.rr.t_thres,
                                     solver_fallback=len(pps) < 5, rre_deg=rre, rte_m=rte))
        src_support = rgb_geometry_valid(s, cfg.proj, manifest.get('support_rule', 'distance')).numpy()
        src_valid = src_support > 0
        dst_valid = t['dpt_gf_valid'].numpy()
        depth = benchmark.read_depth(pair.path(pair.target, depth_suffix), cfg.meta.dpt_scale)
        uv = t['dpt_kpts_uv']
        target_keep = (depth[uv[:, 1], uv[:, 0]] > cfg.match.dpt_mask.min) & (
            depth[uv[:, 1], uv[:, 0]] < cfg.match.dpt_mask.max)
        coverage = dict(source_valid=int(src_valid.sum()), source_total=len(src_valid),
                        source_reduced=int((src_support < 1).sum()),
                        target_valid=int((dst_valid & target_keep).sum()), target_total=int(target_keep.sum()))
        a, b = match_sets.values()
        row = dict(pair=pair.key, coverage=coverage, counts={})
        for kind, edges in [('retained', a & b), ('removed', a - b), ('added', b - a)]:
            buckets = {str(k): dict(count=0, scored=0, correct=0) for k in range(3)}
            for i, j in edges:
                num_valid = int(src_valid[i]) + int(dst_valid[j])
                entry = buckets[str(num_valid)]
                entry['count'] += 1
                if src_evaluable[i] and dst_evaluable[j]:
                    entry['scored'] += 1
                    predicted = src_xyz[i] @ gt[:3, :3].T + gt[:3, 3]
                    entry['correct'] += int(np.linalg.norm(predicted - dst_xyz[j]) < cfg.eval.ir.thres)
            row['counts'][kind] = buckets
        changes.append(row)
    summary = {}
    for mode, rows in result.items():
        summary[mode] = dict(benchmark.aggregate(rows),
                             **{key: sum(row[key] for row in rows)
                                for key in ('matches', 'scored', 'correct', 'solver_fallback')},
                             original_ir=float(np.mean([r['original_ir'] for r in rows])),
                             original_fmr=float(np.mean([r['original_ir'] > 0.05 for r in rows])))
    with (out / 'metrics.json').open('x') as file:
        json.dump(dict(summary=summary, samples=result, edge_changes=changes), file, indent=2, allow_nan=False)
        file.write('\n')
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['infer', 'score'])
    ap.add_argument('--dataset', choices=['3dmatch', 'kitti', 'scannet'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path, help='Replay features and validity flags produced by this pipeline on the exact same split.')
    ap.add_argument('--split', choices=['smoke', 'development', 'confirmation'], default='smoke')
    ap.add_argument('--seed', type=int, default=2929)
    ap.add_argument('--support-rule', choices=['distance', 'edge', 'soft_edge'], default='edge')
    args = ap.parse_args()
    if args.seed < 0:
        ap.error('seed must be nonnegative')
    if args.command == 'score' and args.cache:
        ap.error('score reads the cache location from the run manifest')
    args.out = args.out.resolve()
    if args.cache:
        args.cache = args.cache.resolve(strict=True)
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    (infer if args.command == 'infer' else score)(cfg, args)


if __name__ == '__main__':
    main()
