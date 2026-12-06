"""Fresh-input FreeReg comparison: one inference process per arm, then CPU scoring."""
import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from config import gen_config
from experiments.freereg_anchor import benchmark  # only the dataset pairing/label adapter
from .gen_eval import pipeline_eval

ROOT = Path(__file__).resolve().parents[2]
RGB, DEPTH = ['rgb_df', 'rgb_gf'], ['dpt_df', 'dpt_gf']


def pairs(cfg, start, limit):
    chosen = list(islice(benchmark.pairs(cfg), start, start + limit))
    if len(chosen) != limit:
        raise ValueError('requested slice is not available')
    return chosen


def frame_record(out, cfg, pair, frame):
    root = out / pair.scene.name
    dpt = pair.path(frame, '.dense.depth.png' if cfg.meta.densify else '.depth.png')
    if not dpt.is_file():
        raise FileNotFoundError(dpt)
    return dict(q_id=frame, rgb_fn=str(pair.path(frame, '.color.png')), dpt_fn=str(dpt),
                dpt_scale=cfg.meta.dpt_scale, to_fn=str(root / 'feat' / (frame + '.feat.pth')),
                zoe_fn=str(root / 'zoe' / (frame + '.depth.gen.npy')))


def prediction(out, pair):
    return out / pair.scene.name / 'match' / (pair.query + '-' + pair.target + '.trans.npz')


def frame_seed(scene, frame):
    return int.from_bytes(hashlib.sha256(f'{scene}/{frame}'.encode()).digest()[:4], 'big')


@torch.no_grad()
def infer(cfg, args, chosen):
    from .gen_match import pipeline_match
    from .gen_zoe import pipeline_zoe
    if args.arm == 'direct':
        from .gen_feat import pipeline_feat
    else:
        from pipeline.gen_feat import pipeline_feat

    args.out.mkdir(parents=True, exist_ok=False)
    metas = {}
    for pair in chosen:
        scene = metas.setdefault(pair.scene.name, {'frames': {}, 'pairs': []})
        for frame in (pair.query, pair.target):
            record = frame_record(args.out, cfg, pair, frame)
            for path in (record['to_fn'], record['zoe_fn']):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            scene['frames'][frame] = record
    hub = torch.hub.load

    def local_midas(path, *a, **kw):
        if path == '/home/data/return/MiDaS' and kw.get('source') == 'local':
            path = str(ROOT.parent / 'MiDaS')
        return hub(path, *a, **kw)

    if args.shared_zoe:
        manifest = json.loads((args.shared_zoe / 'manifest.json').read_text())
        if (manifest['arm'] != 'original' or manifest['dataset'] != args.dataset or
                manifest['pairs'] != [list(p.key) for p in chosen]):
            raise ValueError('shared Zoe predictions do not match the original arm and selected pairs')
        for scene in metas.values():
            for record in scene['frames'].values():
                relative = Path(record['zoe_fn']).relative_to(args.out)
                record['zoe_fn'] = str((args.shared_zoe / relative).resolve(strict=True))
    else:
        with patch.object(torch.hub, 'load', local_midas):
            pipeline_zoe(cfg).run(metas)
    extractor = pipeline_feat(cfg)
    depth_times = []
    raw_depth = extractor.control.dpt_feature

    def timed_depth(*a, **kw):
        torch.cuda.synchronize()
        t0 = perf_counter()
        result = raw_depth(*a, **kw)
        torch.cuda.synchronize()
        depth_times.append(perf_counter() - t0)
        return result

    with patch.object(extractor.control, 'dpt_feature', side_effect=timed_depth):
        for name, scene in metas.items():
            for frame, record in scene['frames'].items():
                seed = frame_seed(name, frame)
                torch.manual_seed(seed)
                np.random.seed(seed)
                extractor.process_frame(record)
    del extractor
    runner = pipeline_match(cfg, RGB, DEPTH, 'se3', [1, 1])
    for p in chosen:
        frames = metas[p.scene.name]['frames']
        a, b = (torch.load(frames[frame]['to_fn'], map_location='cpu') for frame in (p.query, p.target))
        np.random.seed(frame_seed(p.scene.name, p.query + '-' + p.target))
        match, pose = runner.match(a, b, p.query, p.target)
        path = prediction(args.out, p)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, pps=match, Tpre=pose, source_type='rgb', target_type='dpt')
    manifest = dict(arm=args.arm, dataset=args.dataset, pairs=[p.key for p in chosen],
                    shared_zoe=str(args.shared_zoe) if args.shared_zoe else None,
                    depth_feature_seconds=depth_times)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def load_frame(out, cfg, p, frame):
    return torch.load(frame_record(out, cfg, p, frame)['to_fn'], map_location='cpu')


def verify_compare(base, direct):
    for tag in ('rgb_df_f', 'dpt_df_f'):
        if base[tag].keys() != direct[tag].keys():
            raise ValueError('feature layers differ')
        for layer in base[tag]:
            a, b = base[tag][layer], direct[tag][layer]
            if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError(f'invalid shape, dtype or finite values for {tag}/{layer}')
            if tag == 'rgb_df_f':
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    for tag in ('rgb_kpts_uv', 'dpt_kpts_uv', 'rgb_kpts_xyz', 'dpt_kpts_xyz', 'rgb_gf_f', 'dpt_gf_f'):
        try:
            torch.testing.assert_close(torch.as_tensor(base[tag]), torch.as_tensor(direct[tag]), rtol=1e-5, atol=1e-6)
        except AssertionError as error:
            raise AssertionError(f'unchanged feature differs: {tag} at {base["rgb_fn"]}') from error


def score(cfg, args, chosen):
    from utils.r_eval import compute_T_err

    runs = {'original': args.baseline, 'direct': args.out}
    manifests = {k: json.loads((p / 'manifest.json').read_text()) for k, p in runs.items()}
    for arm, manifest in manifests.items():
        if manifest['arm'] != arm or manifest['dataset'] != args.dataset or manifest['pairs'] != [list(p.key) for p in chosen]:
            raise ValueError('dataset, arm or pair list mismatch')
    scorer = pipeline_eval(cfg, [RGB, DEPTH, [1, 1], 'se3'])
    rows = {arm: [] for arm in runs}
    seen = set()
    for p in chosen:
        for frame in (p.query, p.target):
            key = (p.scene.name, frame)
            if key not in seen:
                verify_compare(*(load_frame(root, cfg, p, frame) for root in runs.values()))
                seen.add(key)
        gt = benchmark.ground_truth(p, cfg)
        for arm, root in runs.items():
            a, b = (load_frame(root, cfg, p, frame) for frame in (p.query, p.target))
            for item, frame, side, suffix in ((a, p.query, 'rgb', '.color.gtd.png'),
                                              (b, p.target, 'dpt', '.depth.gtd.png')):
                path = p.path(frame, suffix)
                if not path.is_file():
                    path = Path(item['dpt_fn'])
                item[side + '_gtd'] = benchmark.read_depth(path, cfg.meta.dpt_scale)
            with np.load(prediction(root, p), allow_pickle=False) as data:
                match, pose = data['pps'], data['Tpre']
                if (data['source_type'].item(), data['target_type'].item()) != ('rgb', 'dpt'):
                    raise ValueError('unexpected pose direction')
            if match.ndim != 2 or match.shape[1] != 2 or not np.issubdtype(match.dtype, np.integer):
                raise ValueError('misformed correspondence array')
            for i, count in enumerate((len(a['rgb_kpts_uv']), len(b['dpt_kpts_uv']))):
                ids = match[:, i]
                if np.any((ids < 0) | (ids >= count)) or len(np.unique(ids)) != len(ids):
                    raise ValueError('invalid or non-mutual saved correspondence')
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError('invalid saved pose')
            sa, tb = scorer.eval_pair('rgb', 'dpt', a, b, match)
            d = np.linalg.norm(sa @ gt[:3, :3].T + gt[:3, 3] - tb, axis=1)
            correct = int(np.count_nonzero(d < cfg.eval.ir.thres))
            exact_ir = correct / len(d) if len(d) else 0.
            ir = float(np.mean(scorer.ir_cal(sa, tb, gt) < cfg.eval.ir.thres))
            re, te = map(float, compute_T_err(gt, pose))
            if not np.isfinite([re, te]).all():
                raise ValueError('invalid pose error')
            rows[arm].append(dict(pair=p.key, matches=len(match), scored=len(d), correct=correct, ir=ir,
                                  exact_ir=exact_ir, fmr=ir > 0.05, rre_deg=re, rte_m=te,
                                  rr=re < cfg.eval.rr.r_thres and te < cfg.eval.rr.t_thres))
    summary = {arm: dict(benchmark.aggregate(data), correct=sum(r['correct'] for r in data),
                         exact_ir=float(np.mean([r['exact_ir'] for r in data])),
                         depth_feature_median_s=float(np.median(manifests[arm]['depth_feature_seconds'])))
               for arm, data in rows.items()}
    with (args.out / 'metrics.json').open('x') as f:
        json.dump(dict(dataset=args.dataset, checked_frames=len(seen), summary=summary, samples=rows),
                  f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cmd', choices=('infer', 'score'))
    ap.add_argument('--dataset', required=True, choices=('3dmatch', 'kitti', 'scannet'))
    ap.add_argument('--arm', choices=('original', 'direct'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--baseline', type=Path)
    ap.add_argument('--shared-zoe', type=Path, help='Use the original arm’s freshly generated ZoeDepth outputs for the same pairs.')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int, default=2)
    args = ap.parse_args()
    if args.start < 0 or args.limit < 1 or (args.cmd == 'infer' and not args.arm) or (args.cmd == 'score' and not args.baseline):
        ap.error('infer needs --arm; score needs --baseline; require start >= 0, limit >= 1')
    if args.shared_zoe and (args.cmd != 'infer' or args.arm != 'direct'):
        ap.error('--shared-zoe requires infer --arm direct')
    args.out = args.out.resolve()
    cfg = gen_config(str(ROOT / 'config' / (args.dataset + '.yaml')))
    (infer if args.cmd == 'infer' else score)(cfg, args, pairs(cfg, args.start, args.limit))


if __name__ == '__main__':
    main()
