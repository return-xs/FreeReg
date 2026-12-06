"""Replay three matchers on identical development features, then score independently."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark
from experiments.freereg_geometry_fusion.pilot import RGB, DEPTH, feature_path, prediction_path, select_pairs
from .gen_eval import pipeline_eval

MODES = ('original', 'equal', 'concentration', 'rank')


def load_inputs(source_run, dataset):
    run = json.loads((source_run / 'run.json').read_text())
    cfg = gen_config(f'config/{dataset}.yaml')
    pairs = select_pairs(cfg, 'development')
    if (run['dataset'] != dataset or run['split'] != 'development' or
            run['pairs'] != [list(p.key) for p in pairs]):
        raise ValueError('expected the exact predeclared development split')
    return cfg, pairs, Path(run['cache']) if run['cache'] else None


def frames(source, cache, p):
    return [torch.load(feature_path(source, cache, p, f), map_location='cpu') for f in (p.query, p.target)]


@torch.no_grad()
def infer(args, cfg, pairs, cache):
    from pipeline.gen_match import pipeline_match as Baseline
    from .gen_match import pipeline_match as Variant

    args.out.mkdir(parents=True, exist_ok=False)
    original = Baseline(cfg, RGB, DEPTH, 'se3', [1, 1])
    variants = [Variant(cfg, RGB, DEPTH, 'se3', [1, 1], evidence_mode=m) for m in MODES[1:]]
    records = []
    for index, pair in enumerate(pairs):
        s, t = frames(args.source, cache, pair)
        for item in (s, t):
            folder = args.out / pair.scene.name / 'feat'
            folder.mkdir(parents=True, exist_ok=True)
            item['to_fn'] = str(folder / (item['q_id'] + '.feat.pth'))
        torch.manual_seed(args.seed + index)
        a, b = original.feature_pca_and_aggregate(s, t, pair.query, pair.target)
        fused = (original.feature_merge_on_kpts(a, s, 'rgb'), original.feature_merge_on_kpts(b, t, 'dpt'))
        solved, timing, stats = [], {}, {}
        runners = list(zip(MODES, [original] + variants))
        for mode, runner in runners[index % 3:] + runners[:index % 3]:
            torch.cuda.synchronize()
            start = perf_counter()
            matches = runner.feature_match(s, t, *fused)
            torch.cuda.synchronize()
            timing[mode] = perf_counter() - start
            stats[mode] = getattr(runner, 'evidence_stats', None)
            pose = next((pose for old, pose in solved if np.array_equal(old, matches)), None)
            if pose is None:
                np.random.seed(args.seed + index)
                pose = variants[0].solve_pose(s, t, matches)
                solved.append((matches, pose))
            p = prediction_path(args.out, mode, pair)
            p.parent.mkdir(exist_ok=True, parents=True)
            np.savez(p, pps=matches, Tpre=pose)
        records.append(dict(pair=pair.key, seconds=timing, concentration=stats))
    (args.out/'run.json').write_text(json.dumps(dict(dataset=args.dataset, source=str(args.source),
        seed=args.seed, records=records),indent=2,allow_nan=False)+'\n')


def score(args, cfg, pairs, cache):
    from utils.r_eval import compute_T_err

    manifest = json.loads((args.out/'run.json').read_text())
    if (manifest['dataset'] != args.dataset or manifest['source'] != str(args.source) or
            [r['pair'] for r in manifest['records']] != [list(p.key) for p in pairs]):
        raise ValueError('stored predictions do not match requested dataset and pair list')
    evaluator = pipeline_eval(cfg, [RGB, DEPTH, [1,1], 'se3'])
    result = {mode: [] for mode in MODES}
    for pair in pairs:
        src, dst = frames(args.source, cache, pair)
        suffix = '.dense.depth.png' if cfg.meta.densify else '.depth.png'
        for item, frame, side, label in ((src,pair.query,'rgb','.color.gtd.png'),(dst,pair.target,'dpt','.depth.gtd.png')):
            path = pair.path(frame,label)
            item[side+'_gtd'] = benchmark.read_depth(path if path.is_file() else pair.path(frame,suffix),cfg.meta.dpt_scale)
        gt = benchmark.ground_truth(pair,cfg)
        for mode in MODES:
            with np.load(prediction_path(args.out,mode,pair),allow_pickle=False) as saved:
                matches, pose = saved['pps'], saved['Tpre']
            if matches.ndim != 2 or matches.shape[1] != 2 or not np.issubdtype(matches.dtype,np.integer):
                raise ValueError('bad match format')
            for ids, limit in zip(matches.T,(len(src['rgb_kpts_uv']),len(dst['dpt_kpts_uv']))):
                if np.any((ids<0)|(ids>=limit)) or len(np.unique(ids))!=len(ids):
                    raise ValueError('invalid saved correspondence')
            if pose.shape != (4,4) or not np.isfinite(pose).all():
                raise ValueError('invalid saved pose')
            a,b = evaluator.eval_pair('rgb','dpt',src,dst,matches)
            true = int(np.count_nonzero(np.linalg.norm(a @ gt[:3,:3].T + gt[:3,3] - b,axis=1)<cfg.eval.ir.thres))
            ir = true/len(a) if len(a) else 0.
            re,te = map(float,compute_T_err(gt,pose))
            result[mode].append(dict(pair=pair.key,ir=ir,fmr=ir>0.05,rr=re<cfg.eval.rr.r_thres and te<cfg.eval.rr.t_thres,
                                     rre_deg=re,rte_m=te,correct=true,matches=len(matches),evaluable=len(a)))
    summary = {mode:dict(benchmark.aggregate(rows),correct=sum(r['correct'] for r in rows),
                        matches=sum(r['matches'] for r in rows)) for mode,rows in result.items()}
    with (args.out/'metrics.json').open('x') as f:
        json.dump(dict(summary=summary, samples=result),f,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=('infer','score'))
    ap.add_argument('--dataset',required=True,choices=('3dmatch','kitti','scannet'))
    ap.add_argument('--source',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--seed',type=int,default=2929)
    args=ap.parse_args()
    args.source,args.out=args.source.resolve(strict=True),args.out.resolve()
    (infer if args.command=='infer' else score)(args,*load_inputs(args.source,args.dataset))
