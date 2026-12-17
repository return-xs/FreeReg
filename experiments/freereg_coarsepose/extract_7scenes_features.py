"""Extract FreeReg features for 7Scenes curated test pairs.

Source: RGB diffusion features (shared) + FCGF geometric features from either
  - raw: ZoeDepth metric depth
  - da3: DA3 metric depth
Target: rendered target-cloud depth -> depth diffusion + FCGF features.
Saves full feature dict per frame under feat_raw/, feat_da3/, feat_target/.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from config import gen_config
from pipeline.gen_feat import pipeline_feat

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--split-start', type=int, default=0)
    ap.add_argument('--part', choices=['all','source','target'], default='all')
    a = ap.parse_args()
    cfg = gen_config(str(ROOT / 'config/7scenes.yaml'))
    man = json.load(open(ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))
    imgs, clouds = {}, {}
    for p in man['pairs']:
        imgs[p['image_file']] = p['source_rgb']
        clouds[p['cloud_file']] = p['cloud_file']
    base = ROOT / 'output/freereg_coarsepose/7scenes'
    pf = pipeline_feat(cfg)
    print('models loaded', flush=True)

    def zoe_path(rel):
        return str(base / 'zoe' / rel.replace('.png', '.npy'))

    def da3_path(rel):
        return str(base / 'da3' / rel.replace('.png', '.npy'))

    def target_png(rel):
        return str(base / 'target_depth' / rel.replace('.npy', '.depth16.png'))

    src_items = sorted(imgs.items())
    tgt_items = sorted(clouds.items())
    if a.limit:
        src_items = src_items[a.split_start:a.split_start+a.limit]
        tgt_items = tgt_items[a.split_start:a.split_start+a.limit]

    if a.part in ('all', 'source'):
        for i, (rel, rgb) in enumerate(src_items):
            raw_out = base / 'feat_raw' / rel.replace('.png', '.feat.pth')
            da3_out = base / 'feat_da3' / rel.replace('.png', '.feat.pth')
            raw_out.parent.mkdir(parents=True, exist_ok=True)
            da3_out.parent.mkdir(parents=True, exist_ok=True)
            need_raw = not raw_out.is_file()
            need_da3 = not da3_out.is_file()
            if not (need_raw or need_da3):
                continue
            # shared RGB diffusion feature
            t0 = time.perf_counter()
            base_item = dict(q_id=Path(rel).stem, rgb_fn=rgb, to_fn=str(raw_out), dpt_scale=1000.0)
            pf.frame_cn(base_item)
            t_cn = time.perf_counter() - t0
            if need_raw:
                it = dict(base_item); it['zoe_fn'] = zoe_path(rel); it['to_fn'] = str(raw_out)
                pf.frame_fcgf(it)
                torch.save(it, raw_out)
            if need_da3:
                it = dict(base_item); it['zoe_fn'] = da3_path(rel); it['to_fn'] = str(da3_out)
                pf.frame_fcgf(it)
                torch.save(it, da3_out)
            print('SRC', i, rel, f'diff={t_cn:.2f}s', flush=True)
        print('DONE source', flush=True)

    if a.part in ('all', 'target'):
        for i, (rel, _) in enumerate(tgt_items):
            out = base / 'feat_target' / rel.replace('.npy', '.feat.pth')
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.is_file():
                continue
            t0 = time.perf_counter()
            it = dict(q_id=Path(rel).stem, dpt_fn=target_png(rel), to_fn=str(out), dpt_scale=1000.0)
            pf.frame_cn(it)
            pf.frame_fcgf(it)
            torch.save(it, out)
            print('TGT', i, rel, f'{time.perf_counter()-t0:.2f}s', flush=True)
        print('DONE target', flush=True)

if __name__ == '__main__':
    main()
