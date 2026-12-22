"""Phase-1 (GT-free) FreeReg feature extraction on RGBDScenesV2 test.

Uses the copied original pipeline_feat with the shared 7Scenes-style config:
- source: RGB ControlNet diffusion features + FCGF features on frozen DA3 depth
- target: rendered target-depth ControlNet diffusion + FCGF features
One forward saves union layers [0,2,4,6]; matching later selects exact official
layer lists [2,4,6] or [0,4,6] without changing inference. Reads only the
whitelist inference manifest + GT-free inputs meta. No GT pose/sensor depth.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, platform, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))
from common import (
    OUT, INPUTS_META, EXTRACT_CONFIG, EXTRACT_LAYERS, INFERENCE_MANIFEST,
    H, W, sha256_file, read_json, write_json, to_builtin, setup_import_paths,
    ensure_output_path,
)
setup_import_paths()
from experiments.freereg_rgbdv2.rgbdv2_common import load_inference_manifest, N_EXPECTED
from config import gen_config
from pipeline.gen_feat import pipeline_feat


def _verify_inputs_meta(rows, meta_path):
    meta = read_json(meta_path)
    if meta.get('stage') != 'phase1_inputs' or meta.get('complete') is not True:
        raise ValueError('phase1_inputs meta incomplete')
    if meta.get('manifest_sha256') != sha256_file(INFERENCE_MANIFEST):
        raise ValueError('phase1_inputs manifest SHA mismatch')
    if int(meta.get('n_pairs', -1)) != N_EXPECTED:
        raise ValueError('phase1_inputs n_pairs mismatch')
    src = {r['image_file']: r for r in meta.get('sources', [])}
    tgt = {r['cloud_file']: r for r in meta.get('targets', [])}
    if len(src) != 82 or len(tgt) != 82:
        raise ValueError('phase1_inputs coverage mismatch')
    for rel, r in src.items():
        p = Path(r['source_rgb'])
        if not p.is_file() or sha256_file(p) != r['source_rgb_sha256']:
            raise ValueError(f'source RGB content mismatch {rel}')
        d = Path(r['da3_path'])
        if not d.is_file() or sha256_file(d) != r['da3_sha256']:
            raise ValueError(f'source DA3 content mismatch {rel}')
    for rel, r in tgt.items():
        p = Path(r['png_path'])
        if not p.is_file() or sha256_file(p) != r['png_sha256']:
            raise ValueError(f'target rendered PNG mismatch {rel}')
    return meta, src, tgt


def _check_required_source(it):
    for k in ('rgb_kpts_uv', 'rgb_kpts_xyz', 'rgb_gf_f', 'rgb_df_f'):
        if k not in it:
            raise ValueError(f'source feature missing {k}')
    if list(it['rgb_df_f'].keys()) != EXTRACT_LAYERS:
        raise ValueError(f'source feature layers mismatch: {list(it["rgb_df_f"].keys())}')
    if it['rgb_kpts_uv'].shape[1] != 2 or it['rgb_kpts_xyz'].shape[1] != 3:
        raise ValueError('source kpts shape mismatch')


def _check_required_target(it):
    for k in ('dpt_kpts_uv', 'dpt_kpts_xyz', 'dpt_gf_f', 'dpt_df_f'):
        if k not in it:
            raise ValueError(f'target feature missing {k}')
    if list(it['dpt_df_f'].keys()) != EXTRACT_LAYERS:
        raise ValueError(f'target feature layers mismatch: {list(it["dpt_df_f"].keys())}')
    if it['dpt_kpts_uv'].shape[1] != 2 or it['dpt_kpts_xyz'].shape[1] != 3:
        raise ValueError('target kpts shape mismatch')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs-meta', default=str(INPUTS_META))
    ap.add_argument('--out-dir', default=str(OUT))
    ap.add_argument('--part', choices=['all', 'source', 'target'], default='all')
    ap.add_argument('--limit-pairs', type=int, default=0)
    a = ap.parse_args()
    if a.limit_pairs < 0:
        raise SystemExit('negative limit-pairs')
    out_dir = ensure_output_path(a.out_dir)
    if a.limit_pairs > 0 and out_dir == OUT.resolve():
        raise SystemExit('smoke/subset extraction must use a separate --out-dir')
    t_start = time.time()
    rows = load_inference_manifest(INFERENCE_MANIFEST)
    if len(rows) != N_EXPECTED:
        raise ValueError('inference manifest size mismatch')
    meta_path = Path(a.inputs_meta)
    inputs_meta, src_rec, tgt_rec = _verify_inputs_meta(rows, meta_path)
    subset = a.limit_pairs > 0
    t_validate_end = time.time()
    sel_rows = rows[:a.limit_pairs] if subset else rows
    pair_ids = [r['pair_id'] for r in sel_rows]
    src_items = sorted({r['image_file']: src_rec[r['image_file']] for r in sel_rows}.items())
    tgt_items = sorted({r['cloud_file']: tgt_rec[r['cloud_file']] for r in sel_rows}.items())

    cfg = gen_config(str(EXTRACT_CONFIG))
    cfg_sha = sha256_file(EXTRACT_CONFIG)
    t_model0 = time.time()
    pf = pipeline_feat(cfg)
    model_load_s = time.time() - t_model0
    print('models loaded', flush=True)

    def src_out(rel):
        return out_dir / 'features' / 'feat_da3' / rel.replace('.png', '.feat.pth')

    def tgt_out(rel):
        return out_dir / 'features' / 'feat_target' / rel.replace('.npy', '.feat.pth')

    src_meta = []
    tgt_meta = []
    t_src0 = time.time()
    if a.part in ('source', 'all'):
        for i, (rel, rec) in enumerate(src_items):
            p = src_out(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            base = dict(q_id=Path(rel).stem, rgb_fn=rec['source_rgb'],
                        to_fn=str(p), dpt_scale=1000.0)
            pf.frame_cn(base)
            it = dict(base)
            it['zoe_fn'] = rec['da3_path']
            it['to_fn'] = str(p)
            pf.frame_fcgf(it)
            _check_required_source(it)
            tmp = p.with_name(p.name + f'.tmp{os.getpid()}.pth')
            torch.save(it, str(tmp))
            os.replace(tmp, p)
            dt = time.time() - t0
            src_meta.append(dict(image_file=rel, path=str(p), sha256=sha256_file(p),
                                 source_rgb_sha256=rec['source_rgb_sha256'],
                                 da3_sha256=rec['da3_sha256'],
                                 da3_path=rec['da3_path'], K=rec['K'],
                                 sec=float(dt)))
            print('SRC', i, rel, 'sec=%.2f' % dt, 'sha=%s' % src_meta[-1]['sha256'][:12], flush=True)
    src_sec = time.time() - t_src0 if a.part in ('source', 'all') else 0.0
    t_tgt0 = time.time()
    if a.part in ('target', 'all'):
        for i, (rel, rec) in enumerate(tgt_items):
            p = tgt_out(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            it = dict(q_id=Path(rel).stem, dpt_fn=rec['png_path'],
                      to_fn=str(p), dpt_scale=1000.0)
            pf.frame_cn(it)
            pf.frame_fcgf(it)
            _check_required_target(it)
            tmp = p.with_name(p.name + f'.tmp{os.getpid()}.pth')
            torch.save(it, str(tmp))
            os.replace(tmp, p)
            dt = time.time() - t0
            tgt_meta.append(dict(cloud_file=rel, path=str(p), sha256=sha256_file(p),
                                 png_path=rec['png_path'], png_sha256=rec['png_sha256'],
                                 cloud_sha256=rec['cloud_sha256'], K=rec['K'],
                                 sec=float(dt)))
            print('TGT', i, rel, 'sec=%.2f' % dt, 'sha=%s' % tgt_meta[-1]['sha256'][:12], flush=True)
    tgt_sec = time.time() - t_tgt0 if a.part in ('target', 'all') else 0.0

    complete = (not subset) and (a.part == 'all') and len(src_meta) == 82 and len(tgt_meta) == 82
    out_meta = dict(
        stage='features', complete=bool(complete), subset=bool(subset),
        limit_pairs=int(a.limit_pairs), pair_ids=pair_ids,
        manifest=str(INFERENCE_MANIFEST), manifest_sha256=sha256_file(INFERENCE_MANIFEST),
        inputs_meta=str(meta_path), inputs_meta_sha256=sha256_file(meta_path),
        extract_config=str(EXTRACT_CONFIG.resolve()), extract_config_sha256=cfg_sha,
        extract_layers=EXTRACT_LAYERS, H=H, W=W,
        validation_s=float(t_validate_end - t_start),
        model_load_s=float(model_load_s),
        source_total_s=float(src_sec), target_total_s=float(tgt_sec),
        source_mean_s=float(np.mean([x['sec'] for x in src_meta])) if src_meta else None,
        target_mean_s=float(np.mean([x['sec'] for x in tgt_meta])) if tgt_meta else None,
        wall_s=float(time.time() - t_start),
        sources=src_meta, targets=tgt_meta,
        env=dict(platform=platform.platform(), cpu_count=os.cpu_count(),
                 CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES')),
    )
    if out_dir == OUT.resolve():
        out_meta_path = OUT / 'features' / 'features_meta.json'
    else:
        out_meta_path = out_dir / 'features' / 'features_meta.json'
    write_json(out_meta_path, to_builtin(out_meta))
    print('DONE features complete=%s src=%d tgt=%d src_s=%.1f tgt_s=%.1f wall=%.1f meta=%s' %
          (complete, len(src_meta), len(tgt_meta), src_sec, tgt_sec, out_meta['wall_s'], out_meta_path),
          flush=True)


if __name__ == '__main__':
    main()
