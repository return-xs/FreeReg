"""Phase-1 (GT-free) FreeReg DA3 matching + scale-consistency prune B.

Runs original pipeline_match (PCA -> feature fusion -> mutual NN) for one
pre-registered layer variant, then exact prune_edges(tau=0.3, grid=9,
min_edges=6, seed=2929). Only feature_pca_and_aggregate/feature_match/prune
are called (no SE3 solve, no GT). PCA cache key includes variant + config SHA.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, platform, sys, time, traceback
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))
from common import (
    OUT, INPUTS_META, FEATURES, MATCHES, MATCH_CONFIGS, VARIANT_LAYERS,
    PRUNE_TAU, PRUNE_GRID, PRUNE_MIN_EDGES, PRUNE_SEED, INFERENCE_MANIFEST,
    sha256_file, read_json, write_json, to_builtin, setup_import_paths,
    ensure_output_path,
)
setup_import_paths()
from experiments.freereg_rgbdv2.rgbdv2_common import load_inference_manifest, N_EXPECTED
from config import gen_config
from pipeline.gen_match import pipeline_match
from experiments.freereg_scale_prune.scale_prune import prune_edges
from binding import verify_inputs_meta_full, verify_features_meta_full


def _load_feat(path):
    it = torch.load(str(path), map_location='cpu')
    it['to_fn'] = str(path)
    return it


def _safe_fuse(pm, feats, item, typ):
    return pm.feature_merge_on_kpts(
        [x.clone() if torch.is_tensor(x) else x for x in feats], item, typ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['l246', 'l046'], required=True)
    ap.add_argument('--inputs-meta', default=str(INPUTS_META))
    ap.add_argument('--features-dir', default=str(FEATURES))
    ap.add_argument('--out-dir', default=str(MATCHES))
    ap.add_argument('--limit-pairs', type=int, default=0)
    a = ap.parse_args()
    if a.limit_pairs < 0:
        raise SystemExit('negative limit-pairs')
    subset = a.limit_pairs > 0
    rows_all = load_inference_manifest(INFERENCE_MANIFEST)
    if len(rows_all) != N_EXPECTED:
        raise ValueError('inference manifest size mismatch')
    rows = rows_all[:a.limit_pairs] if subset else rows_all
    out_dir = ensure_output_path(a.out_dir)
    if subset and out_dir == MATCHES.resolve():
        raise SystemExit('smoke/subset matching must use a separate --out-dir')
    features_dir = Path(a.features_dir).resolve()
    ensure_output_path(features_dir)
    features_meta_path = features_dir / 'features_meta.json'
    inputs_meta_path = Path(a.inputs_meta)
    im, _, tgt_im = verify_inputs_meta_full(rows_all, inputs_meta_path, rerender_check=True)
    fm, src_meta, tgt_meta = verify_features_meta_full(
        rows_all, im, inputs_meta_path, features_meta_path,
        expected_image_files={r['image_file'] for r in rows},
        expected_cloud_files={r['cloud_file'] for r in rows},
        require_complete=(not subset), check_file_hashes=True)
    fm_sha8 = sha256_file(features_meta_path)[:8]
    cfg_path = MATCH_CONFIGS[a.variant]
    cfg = gen_config(str(cfg_path))
    cfg_sha = sha256_file(cfg_path)
    check_layers = list(cfg.feat.cn.check_layers)
    if check_layers != VARIANT_LAYERS[a.variant]:
        raise ValueError(f'variant layer config mismatch {check_layers}')
    pm = pipeline_match(cfg, ['rgb_df', 'rgb_gf'], ['dpt_df', 'dpt_gf'], 'se3', [1, 1])
    # Frozen reference run: never read stale PCA; write PCA under this run directory.
    pm.update_pca_feat = True
    manifest_sha = sha256_file(INFERENCE_MANIFEST)
    t0 = time.time()
    records = []
    errors = 0
    for idx, r in enumerate(rows):
        pid = r['pair_id']
        tp0 = time.time()
        rec = dict(pair_id=pid, scene=r['scene'], idx=idx, pps=None, kept=None,
                   n_pps=0, n_kept=0, prune=None, sec=0.0,
                   timing=dict(load_sec=0.0, pca_sec=0.0, fuse_sec=0.0,
                               match_sec=0.0, prune_sec=0.0), error=None)
        try:
            sp = Path(src_meta[r['image_file']]['path'])
            tp = Path(tgt_meta[r['cloud_file']]['path'])
            tt0 = time.perf_counter()
            s = _load_feat(sp)
            t = _load_feat(tp)
            # verify target feature points at the validated frozen render PNG
            if Path(t.get('dpt_fn', '')).resolve() != Path(tgt_im[r['cloud_file']]['png_path']).resolve():
                raise ValueError(f'target dpt_fn mismatch source of truth for {pid}')
            rec['timing']['load_sec'] = time.perf_counter() - tt0
            # PCA cache is fresh (update_pca_feat=True) and located in run out_dir.
            pca_src = out_dir / 'pca_cache' / f'{a.variant}_{cfg_sha[:8]}' / 'feat_da3' / r['image_file'].replace('.png', '.feat.pth')
            s_pca = dict(s); s_pca['to_fn'] = str(pca_src)
            sid = f'{a.variant}_{cfg_sha[:8]}_{fm_sha8}_{pid}'
            tt0 = time.perf_counter()
            sf, tf = pm.feature_pca_and_aggregate(s_pca, t, sid, 'x')
            rec['timing']['pca_sec'] = time.perf_counter() - tt0
            tt0 = time.perf_counter()
            sfv = _safe_fuse(pm, [sf[0], s['rgb_gf_f']], s, 'rgb')
            tfv = _safe_fuse(pm, tf, t, 'dpt')
            rec['timing']['fuse_sec'] = time.perf_counter() - tt0
            tt0 = time.perf_counter()
            pps = pm.feature_match(s, t, sfv, tfv)
            pps = np.asarray(pps, dtype=np.int64)
            rec['timing']['match_sec'] = time.perf_counter() - tt0
            tt0 = time.perf_counter()
            kept, scale, stats = prune_edges(
                pps, s['rgb_kpts_xyz'], t['dpt_kpts_xyz'],
                tau=PRUNE_TAU, grid=PRUNE_GRID, min_edges=PRUNE_MIN_EDGES, seed=PRUNE_SEED)
            kept = np.asarray(kept, dtype=np.int64)
            rec['timing']['prune_sec'] = time.perf_counter() - tt0
            rec.update(pps=pps.tolist(), kept=kept.tolist(),
                       n_pps=int(len(pps)), n_kept=int(len(kept)),
                       prune=to_builtin(stats))
        except Exception:
            errors += 1
            rec['error'] = traceback.format_exc()
            print('ERR', pid, rec['error'], flush=True)
        rec['sec'] = float(time.time() - tp0)
        records.append(rec)
        if (idx + 1) % 20 == 0 or (idx + 1) == len(rows):
            print(a.variant, idx + 1, len(rows), pid, 'n_pps', rec['n_pps'], 'n_kept', rec['n_kept'],
                  'err', rec['error'] is not None, 'sec', round(rec['sec'], 3),
                  'wall', round(time.time() - t0, 1), flush=True)

    complete = (not subset) and len(records) == N_EXPECTED and errors == 0
    out_doc = dict(
        meta=dict(
            stage='match_prune', variant=a.variant, complete=bool(complete),
            subset=bool(subset), limit_pairs=int(a.limit_pairs), n=len(records),
            n_manifest=len(rows_all), n_errors=int(errors),
            manifest=str(INFERENCE_MANIFEST), manifest_sha256=manifest_sha,
            inputs_meta=str(inputs_meta_path), inputs_meta_sha256=sha256_file(inputs_meta_path),
            features_meta=str(features_meta_path),
            features_meta_sha256=sha256_file(features_meta_path),
            config=str(cfg_path), config_sha256=cfg_sha, check_layers=check_layers,
            prune=dict(tau=PRUNE_TAU, grid=PRUNE_GRID, min_edges=PRUNE_MIN_EDGES, seed=PRUNE_SEED),
            pca_key='variant+config_sha8+pair_id',
            wall_s=float(time.time() - t0),
            mean_pair_sec=float(np.mean([x['sec'] for x in records])) if records else None,
            mean_timing={k: float(np.mean([x['timing'][k] for x in records])) for k in ('load_sec','pca_sec','fuse_sec','match_sec','prune_sec')} if records else None,
            pca_cache_dir=str(out_dir / 'pca_cache'),
            env=dict(platform=platform.platform(), cpu_count=os.cpu_count(),
                     CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                     torch=torch.__version__, gpu=(torch.cuda.get_device_name(0)
                                                   if torch.cuda.is_available() else None)),
        ),
        pairs=records,
    )
    out_p = out_dir / f'matches_{a.variant}.json'
    write_json(out_p, to_builtin(out_doc))
    print('DONE', a.variant, 'complete=%s n=%d errors=%d wall=%.1fs out=%s' %
          (complete, len(records), errors, out_doc['meta']['wall_s'], out_p), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
