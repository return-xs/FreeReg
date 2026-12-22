"""Shared DA3/source-cache provenance validation for RGBD-v2 R0 (GT-free)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from experiments.freereg_rgbdv2.rgbdv2_common import (
    BASE, DA3_JOBS, INFERENCE_MANIFEST, sha256_file, hash_inputs,
)

FROZEN_DA3_MODEL = 'depth-anything/DA3METRIC-LARGE'
PIPELINE_VERSION = 'rgbdv2_r0_20261221'
DA3_META = BASE / 'da3_meta.json'
TARGET_H, TARGET_W = 480, 640


def verify_da3_provenance(rows, da3_meta_path=None):
    """Validate DA3 meta binds job manifest, frozen snapshot/hashes, RGB/K/out hashes."""
    meta_path = Path(da3_meta_path) if da3_meta_path is not None else DA3_META
    if not meta_path.is_file():
        raise FileNotFoundError(f'missing DA3 provenance {meta_path}; run run_rgbdv2_da3.py first')
    meta = json.load(open(meta_path))
    if meta.get('stage') != 'da3_precompute' or meta.get('model') != FROZEN_DA3_MODEL:
        raise ValueError('DA3 meta model/stage mismatch')
    if meta.get('complete') is not True or meta.get('subset') is not False:
        raise ValueError('DA3 meta is not complete official output')
    if meta.get('job_manifest_sha256') != sha256_file(DA3_JOBS):
        raise ValueError('DA3 job manifest digest mismatch')
    snap_path = meta.get('model_snapshot_path')
    if not snap_path or str(Path(snap_path).resolve()) != str(Path(snap_path)) or not Path(snap_path).is_dir():
        raise ValueError('DA3 meta missing/relative model snapshot path')
    if meta.get('model_loaded_from') != snap_path:
        raise ValueError('DA3 model_loaded_from != frozen snapshot path')
    if meta.get('model_snapshot') != Path(snap_path).name:
        raise ValueError('DA3 snapshot name/path mismatch')
    cfg_p = Path(snap_path) / 'config.json'; w_p = Path(snap_path) / 'model.safetensors'
    if not cfg_p.is_file() or not w_p.is_file():
        raise ValueError('DA3 snapshot missing config/weights files')
    if sha256_file(cfg_p) != meta.get('model_config_sha256'):
        raise ValueError('DA3 config SHA256 mismatch')
    if sha256_file(w_p) != meta.get('model_weights_sha256'):
        raise ValueError('DA3 weights SHA256 mismatch')
    jobs = meta.get('jobs')
    if not isinstance(jobs, list) or len(jobs) != 82:
        raise ValueError('DA3 meta jobs must contain 82 unique images')
    by_out = {}
    for j in jobs:
        if j.get('model') != FROZEN_DA3_MODEL or j.get('model_commit') != meta.get('model_snapshot'):
            raise ValueError('DA3 job model identity mismatch')
        if j.get('model_config_sha256') != meta.get('model_config_sha256') or \
                j.get('model_weights_sha256') != meta.get('model_weights_sha256'):
            raise ValueError('DA3 job model weight/config hash mismatch')
        if j.get('loaded_from') != snap_path:
            raise ValueError('DA3 job loaded_from mismatch')
        if j.get('job_manifest_sha256') != meta.get('job_manifest_sha256'):
            raise ValueError('DA3 job manifest binding mismatch')
        o = str(Path(j['out']).resolve())
        if o in by_out:
            raise ValueError('duplicate DA3 job out')
        by_out[o] = j
    if len(by_out) != 82:
        raise ValueError('DA3 outputs not unique')
    meta_sha = sha256_file(meta_path)
    prov = {}
    seen_img = set()
    for r in rows:
        img = r['image_file']
        da3_p = (BASE / 'da3' / img.replace('.png', '.npy')).resolve()
        key = str(da3_p)
        if key in prov:
            continue
        if key not in by_out:
            raise ValueError(f'DA3 meta missing output {key}')
        j = by_out[key]
        if Path(j['rgb']).resolve() != Path(r['source_rgb']).resolve():
            raise ValueError(f'DA3 RGB path mismatch for {img}')
        if j.get('rgb_sha256') != sha256_file(r['source_rgb']):
            raise ValueError(f'DA3 RGB hash mismatch for {img}')
        if not da3_p.is_file() or j.get('out_sha256') != sha256_file(da3_p):
            raise ValueError(f'DA3 depth hash mismatch for {img}')
        K = np.loadtxt(r['intrinsics'], dtype=np.float64).reshape(3, 3)
        if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f'invalid K for {img}')
        if not np.allclose(K, np.asarray(j['intrinsics'], float), atol=1e-6):
            raise ValueError(f'DA3 K mismatch for {img}')
        shape = [int(TARGET_H), int(TARGET_W)]
        if list(j.get('shape', [])) != shape:
            raise ValueError(f'DA3 shape mismatch for {img}: {j.get("shape")}')
        prov[key] = dict(da3_model=FROZEN_DA3_MODEL, model_commit=meta['model_snapshot'],
                         model_snapshot_path=snap_path,
                         model_config_sha256=meta['model_config_sha256'],
                         model_weights_sha256=meta['model_weights_sha256'],
                         rgb_sha256=j['rgb_sha256'], out_sha256=j['out_sha256'],
                         intrinsics=j['intrinsics'],
                         job_manifest_sha256=meta['job_manifest_sha256'],
                         da3_meta_sha256=meta_sha)
        seen_img.add(img)
    if len(prov) != 82 or len(seen_img) != 82:
        raise ValueError(f'DA3 provenance coverage mismatch: {len(prov)}/{len(seen_img)}')
    return prov, meta_sha


def expected_src_cache_meta(prov, K):
    """Exact meta stored by prep src caches for a given DA3 provenance/K."""
    return dict(kind='src', builder='build_structural_cloud', stride=4,
                maxpts=2500, seed=1, input_sha256=prov['out_sha256'],
                K=np.asarray(K, float).tolist(), shape=[int(TARGET_H), int(TARGET_W)],
                dtype='float32', da3_model=prov['da3_model'],
                da3_model_commit=prov['model_commit'],
                da3_model_snapshot_path=prov['model_snapshot_path'],
                da3_model_config_sha256=prov['model_config_sha256'],
                da3_model_weights_sha256=prov['model_weights_sha256'],
                da3_rgb_sha256=prov['rgb_sha256'],
                da3_job_manifest_sha256=prov['job_manifest_sha256'],
                da3_meta_sha256=prov['da3_meta_sha256'],
                pipeline_version=PIPELINE_VERSION)


def verify_src_cache_meta(path, prov, K):
    """Check a structural_cache/src npz meta_json matches current DA3 provenance + K."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'missing src cache {p}')
    try:
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z['meta_json'].item()))
        if 'P' not in z.files or 'NP' not in z.files or 'wP' not in z.files:
            raise ValueError('missing arrays')
    except Exception as e:
        raise ValueError(f'invalid src cache {p}: {e}')
    desired = expected_src_cache_meta(prov, K)
    if meta != desired:
        raise ValueError(f'src cache meta does not match current DA3 provenance/K {p}')
    P = z['P']; NP = z['NP']; wP = z['wP']
    if P.dtype != np.float32 or NP.dtype != np.float32 or wP.dtype != np.float32:
        raise ValueError(f'src cache dtype mismatch {p}')
    if P.ndim != 2 or P.shape[1] != 3 or len(P) == 0 or NP.shape != P.shape or wP.shape != (len(P),):
        raise ValueError(f'src cache shape mismatch {p}')
    if not (np.isfinite(P).all() and np.isfinite(NP).all() and np.isfinite(wP).all()):
        raise ValueError(f'src cache nonfinite {p}')
    return True


def verify_src_caches_for_rows(rows, prov_map, base=None):
    b = Path(base) if base is not None else BASE
    seen = set()
    for r in rows:
        img = r['image_file']
        if img in seen:
            continue
        seen.add(img)
        da3_p = (b / 'da3' / img.replace('.png', '.npy')).resolve()
        if str(da3_p) not in prov_map:
            raise ValueError(f'DA3 provenance missing for {img}')
        K = np.loadtxt(r['intrinsics'], dtype=np.float64).reshape(3, 3)
        verify_src_cache_meta(b / 'structural_cache/src' / img.replace('.png', '.npz'),
                              prov_map[str(da3_p)], K)
    return True

def target_inputs_sha256(rows):
    """Canonical target-side input identity: unique clouds (+ content SHA) and K files (+ SHA)."""
    uniq = sorted({r['cloud_file']: r for r in rows}.items())
    items = []
    for _, r in uniq:
        items.append([r['target_cloud'], sha256_file(r['target_cloud']),
                      r['intrinsics'], sha256_file(r['intrinsics'])])
    return hash_inputs(items)


def expected_tgt_cache_meta(cloud_path, K):
    return dict(kind='tgt', builder='build_rendered_target_field', radius=None,
                conf_ratio=3.5, conf_floor=0.5, stride=4, maxpts=2500, seed=1,
                input_sha256=sha256_file(cloud_path), K=np.asarray(K, float).tolist(),
                H=int(TARGET_H), W=int(TARGET_W), dtype='float32',
                pipeline_version=PIPELINE_VERSION)


def verify_tgt_cache_meta(path, cloud_path, K):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'missing target cache {p}')
    try:
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z['meta_json'].item()))
        if not {'P', 'NP', 'wP'}.issubset(set(z.files)):
            raise ValueError('missing arrays')
    except Exception as e:
        raise ValueError(f'invalid target cache {p}: {e}')
    desired = expected_tgt_cache_meta(cloud_path, K)
    if meta != desired:
        raise ValueError(f'target cache meta does not match current cloud/K/builder {p}')
    P, NP, wP = z['P'], z['NP'], z['wP']
    if P.dtype != np.float32 or NP.dtype != np.float32 or wP.dtype != np.float32:
        raise ValueError(f'target cache dtype mismatch {p}')
    if P.ndim != 2 or P.shape[1] != 3 or len(P) == 0 or NP.shape != P.shape or wP.shape != (len(P),):
        raise ValueError(f'target cache shape mismatch {p}')
    if not (np.isfinite(P).all() and np.isfinite(NP).all() and np.isfinite(wP).all()):
        raise ValueError(f'target cache nonfinite {p}')
    return True


def verify_tgt_caches_for_rows(rows, base=None):
    b = Path(base) if base is not None else BASE
    seen = set()
    for r in rows:
        cf = r['cloud_file']
        if cf in seen:
            continue
        seen.add(cf)
        K = np.loadtxt(r['intrinsics'], dtype=np.float64).reshape(3, 3)
        verify_tgt_cache_meta(b / 'structural_cache/tgt_conf_adap_v2' / cf.replace('.npy', '.npz'),
                              r['target_cloud'], K)
    return True

