"""Run original run.py --type dg stages on selected pairs, with isolated outputs."""
import argparse
import json
import os
import sys
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image

from config import gen_config
from freereg_anchor import benchmark
from pipeline.gen_eval import pipeline_eval
from pipeline.gen_feat import pipeline_feat
from pipeline.gen_match import pipeline_match
from pipeline.gen_zoe import pipeline_zoe
from tools.dense.depth_map_utils import name2densefunc
from utils.r_eval import compute_T_err


def original_metas(cfg, pairs, out):
    metas = {}
    reused_dense = 0
    for p in pairs:
        scene = p.scene.name
        data = metas.setdefault(scene, {'frames': {}, 'pairs': []})
        stage = out / scene
        for d in ('feat', 'match', 'zoe', 'dense'):
            (stage / d).mkdir(parents=True, exist_ok=True)
        for i in (p.query, p.target):
            if i in data['frames']:
                continue
            raw = p.path(i, '.depth.png')
            dpt = p.path(i, '.dense.depth.png') if cfg.meta.densify else raw
            if cfg.meta.densify and dpt.is_file():
                reused_dense += 1
            if not dpt.is_file():
                if not cfg.meta.densify:
                    raise FileNotFoundError(dpt)
                dpt = stage / 'dense' / (i + '.dense.depth.png')
                dense = name2densefunc[cfg.meta.densefunc](benchmark.read_depth(raw, cfg.meta.dpt_scale))
                Image.fromarray((dense * cfg.meta.dpt_scale).astype(np.uint16)).save(dpt)
            record = {'q_id': i, 'rgb_fn': str(p.path(i, '.color.png')), 'dpt_fn': str(dpt),
                      'dpt_scale': cfg.meta.dpt_scale, 'to_fn': str(stage / 'feat' / (i+'.feat.pth')),
                      'zoe_fn': str(stage / 'zoe' / (i+'.depth.gen.npy'))}
            for tag, suffix in [('rgb_gtd', '.color.gtd.png'), ('dpt_gtd', '.depth.gtd.png')]:
                fn = p.path(i, suffix)
                record[tag] = benchmark.read_depth(fn if fn.is_file() else dpt, cfg.meta.dpt_scale)
            data['frames'][i] = record
        data['pairs'].append({'q_id': p.query, 'd_id': p.target, 'gt': benchmark.ground_truth(p, cfg),
                              'to_fn': str(stage/'match'/(p.query+'-'+p.target+'.trans.npz'))})
    return metas, reused_dense


def clean_scores(cfg, scorer, metas):
    result = []
    for scene, x in metas.items():
        for p in x['pairs']:
            with np.load(p['to_fn'], allow_pickle=False) as f:
                pps, T, gt = f['pps'], f['Tpre'], f['gt']
                source = x['frames'][p['q_id']]
                target = x['frames'][p['d_id']]
                # Only keypoint fields are needed; the source and target are
                # trusted artifacts written by this same run.
                s = torch.load(source['to_fn'], map_location='cpu')
                # Source frames recur for all target frames in the protocol.
                t = s if source is target else torch.load(target['to_fn'], map_location='cpu')
                a,b = scorer.eval_pair('rgb','dpt',s,t,pps)
                dist = np.linalg.norm(a @ gt[:3, :3].T + gt[:3, 3] - b, axis=1)
                exact_inlier = float(np.mean(dist < cfg.eval.ir.thres)) if len(dist) else 0.
                orig_inlier = float(np.mean(scorer.ir_cal(a,b,gt) < cfg.eval.ir.thres))
                re,te = map(float, compute_T_err(gt,T))
                result.append({'pair': [scene,p['q_id'],p['d_id']], 'ir': exact_inlier, 'original_ir': orig_inlier,
                               'fmr': exact_inlier > .05, 'rr': re < cfg.eval.rr.r_thres and te < cfg.eval.rr.t_thres,
                               'rre_deg': re,'rte_m': te, 'valid_gt_matches': len(dist),'matches': len(pps)})
    summary = benchmark.aggregate(result)
    summary['original_ir'] = float(np.mean([r['original_ir'] for r in result]))
    summary['original_fmr'] = float(np.mean([r['original_ir'] > .05 for r in result]))
    return summary, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['3dmatch','kitti','scannet'],required=True)
    ap.add_argument('--out',type=Path, required=True)
    ap.add_argument('--limit',type=int)
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error('--limit must be positive')
    os.chdir(ROOT)
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cfg = gen_config(f'config/{args.dataset}.yaml')
    cfg.logfile = str(out/'official.txt')
    chosen = list(islice(benchmark.pairs(cfg), args.limit)) if args.limit else list(benchmark.pairs(cfg))
    sync = torch.cuda.synchronize
    phases = {}
    def stage(name, fun):
        sync()
        start = perf_counter()
        obj = fun()
        sync()
        phases[name] = perf_counter()-start
        print(f'{name}: {phases[name]:.3f}s',flush=True)
        return obj
    def load_hub(path,*a,**kw):
        if path == '/home/data/return/MiDaS' and kw.get('source') == 'local':
            path = str(ROOT.parent / 'MiDaS')
        return hub(path,*a,**kw)
    hub = torch.hub.load
    metas, dense_cache = stage('metadata_including_disk_and_optional_depth_completion', lambda: original_metas(cfg, chosen, out))
    with patch.object(torch.hub,'load',load_hub):
        model = stage('zoe_init',lambda: pipeline_zoe(cfg))
        stage('zoe_frames_including_io',lambda: model.run(metas))
        del model
    model = stage('feature_init',lambda: pipeline_feat(cfg))
    stage('feature_frames_including_io',lambda: model.run(metas))
    del model
    rgb, dpt = ['rgb_df','rgb_gf'], ['dpt_df','dpt_gf']
    runner = pipeline_match(cfg,rgb,dpt,'se3',[1,1])
    stage('matching_pca_pose_including_io',lambda: runner.run(metas))
    scorer = pipeline_eval(cfg,[rgb,dpt,[1,1],'se3'])
    stage('official_scoring',lambda: scorer.run(metas))
    summary, rows = clean_scores(cfg,scorer,metas)
    result = dict(dataset=args.dataset, method='local_original_run.py_dg',
                  depth_input='original_completed' if cfg.meta.densify else 'original_raw',
                  reused_completed_depth_frames=dense_cache, num_frames=sum(len(x['frames']) for x in metas.values()),
                  stages_seconds=phases, summary=summary,samples=rows)
    (out/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result['summary']),flush=True)


if __name__ == '__main__':
    main()
