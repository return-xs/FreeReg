"""Extract FreeReg features for ScanNet 2d3d curated test pairs (640x480, per-scene K)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from config import gen_config
from pipeline.gen_feat import pipeline_feat

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['all','source','target'], default='all')
    ap.add_argument('--split-start', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = gen_config(str(ROOT / 'config/scannet_2d3d.yaml'))
    man = json.load(open(ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json'))
    imgs, clouds = {}, {}
    for p in man['pairs']:
        imgs[p['image_file']] = (p['source_rgb'], p['intrinsics'])
        clouds[p['cloud_file']] = p['intrinsics']
    base = ROOT / 'output/freereg_coarsepose/scannet_2d3d'
    pf = pipeline_feat(cfg)
    print('models loaded', flush=True)
    src_items = sorted(imgs.items()); tgt_items = sorted(clouds.items())
    if a.limit:
        src_items = src_items[a.split_start:a.split_start+a.limit]
        tgt_items = tgt_items[a.split_start:a.split_start+a.limit]
    if a.part in ('all', 'source'):
        for i, (rel, (rgb, kp)) in enumerate(src_items):
            raw_out = base / 'feat_raw' / rel.replace('.png', '.feat.pth')
            da3_out = base / 'feat_da3' / rel.replace('.png', '.feat.pth')
            raw_out.parent.mkdir(parents=True, exist_ok=True); da3_out.parent.mkdir(parents=True, exist_ok=True)
            need_raw = not raw_out.is_file(); need_da3 = not da3_out.is_file()
            if not (need_raw or need_da3): continue
            K = np.loadtxt(kp).reshape(3, 3).astype(np.float64)
            pf.rgb_intrinsic = K; pf.dpt_intrinsic = K
            base_item = dict(q_id=Path(rel).stem, rgb_fn=rgb, to_fn=str(raw_out), dpt_scale=1000.0)
            t0 = time.perf_counter(); pf.frame_cn(base_item); tcn = time.perf_counter() - t0
            if need_raw:
                it = dict(base_item); it['zoe_fn'] = str(base / 'zoe' / rel.replace('.png', '.npy')); it['to_fn'] = str(raw_out)
                pf.frame_fcgf(it); torch.save(it, raw_out)
            if need_da3:
                it = dict(base_item); it['zoe_fn'] = str(base / 'da3' / rel.replace('.png', '.npy')); it['to_fn'] = str(da3_out)
                pf.frame_fcgf(it); torch.save(it, da3_out)
            print('SRC', i, rel, f'diff={tcn:.2f}s', flush=True)
        print('DONE source', flush=True)
    if a.part in ('all', 'target'):
        for i, (rel, kp) in enumerate(tgt_items):
            out = base / 'feat_target' / rel.replace('.npy', '.feat.pth')
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.is_file(): continue
            K = np.loadtxt(kp).reshape(3, 3).astype(np.float64)
            pf.rgb_intrinsic = K; pf.dpt_intrinsic = K
            png = base / 'target_depth' / rel.replace('.npy', '.depth16.png')
            t0 = time.perf_counter()
            it = dict(q_id=Path(rel).stem, dpt_fn=str(png), to_fn=str(out), dpt_scale=1000.0)
            pf.frame_cn(it); pf.frame_fcgf(it); torch.save(it, out)
            print('TGT', i, rel, f'{time.perf_counter()-t0:.2f}s', flush=True)
        print('DONE target', flush=True)
if __name__ == '__main__': main()
