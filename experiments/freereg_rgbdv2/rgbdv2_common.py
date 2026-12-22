"""GT-free helpers for RGBDScenesV2 curated test evaluation (AGENTS v2).

Phase-1 (inference/selection/cache prep) must load only the whitelist
inference manifest. The GT manifest is read only by Phase-2 evaluator/diag
after selections are frozen and bound.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
DSROOT = Path('/home/data/return/paper_exam/datasets/RGBDScenesV2')
DATA = DSROOT / 'data'
META_ROOT = DSROOT / 'metadata'
CURATED = Path('/home/data/return/paper_exam/UniCorrn/research/curated_eval/metadata/matchable_20261021')
MANIFEST = ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50.json'
INFERENCE_MANIFEST = ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50_inference.json'
BASE = ROOT / 'output/freereg_coarsepose/rgbdv2'
DA3_JOBS = BASE / 'da3_jobs.json'
N_EXPECTED = 231
WHITELIST = ('pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud',
             'intrinsics', 'source_rgb')
FORBIDDEN = ('source_pose', 'target_pose', 'overlap', 'source_depth_gt',
             'depth_file', 'T_gt', 'T_gt_c2i', 'T_gt_i2c', 'cloud_to_image', 'notes')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def hash_records(items):
    """Order-independent hash of [(path, sha256)] records."""
    import json as _json
    recs = sorted([[str(Path(p).resolve()), str(h)] for p, h in items])
    return hashlib.sha256(_json.dumps(recs, separators=(',', ':')).encode('utf-8')).hexdigest()


def hash_inputs(items):
    """Order-independent hash of multi-field input records (list of lists)."""
    recs = sorted([[str(x) for x in row] for row in items])
    return hashlib.sha256(json.dumps(recs, separators=(',', ':')).encode('utf-8')).hexdigest()


def pose_sha256(T):
    a = np.ascontiguousarray(np.asarray(T, dtype=np.float64))
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError('invalid pose for hashing')
    return hashlib.sha256(a.tobytes()).hexdigest()


def _validate_rows(pairs, n_expected, label, whitelist=False):
    if not isinstance(pairs, list) or len(pairs) != n_expected:
        raise ValueError(f'{label}: expected {n_expected} pairs, got {len(pairs) if isinstance(pairs, list) else None}')
    ids = [r.get('pair_id') for r in pairs]
    if any(not isinstance(x, str) for x in ids) or len(set(ids)) != len(ids):
        raise ValueError(f'{label}: missing/duplicate pair_id')
    if whitelist:
        for i, r in enumerate(pairs):
            keys = set(r.keys())
            if keys != set(WHITELIST):
                raise ValueError(f'{label}[{i}]: whitelist key mismatch {sorted(keys)}')
            for k in FORBIDDEN:
                if k in r:
                    raise ValueError(f'{label}[{i}]: forbidden GT field {k}')
    return pairs


def load_gt_manifest(path=MANIFEST):
    """Phase-2 only: load full GT manifest (poses/depth/target clouds)."""
    d = json.load(open(path))
    return _validate_rows(d.get('pairs'), N_EXPECTED, 'GT manifest')


def load_inference_manifest(path=INFERENCE_MANIFEST):
    """Phase-1 only: strict whitelist manifest, no GT/depth/overlap fields."""
    d = json.load(open(path))
    if d.get('n_pairs') != N_EXPECTED:
        raise ValueError('inference manifest n_pairs mismatch')
    for k in FORBIDDEN:
        if k in d.get('meta', {}) or k in d:
            raise ValueError(f'inference manifest top-level forbidden field {k}')
    return _validate_rows(d.get('pairs'), N_EXPECTED, 'inference manifest', whitelist=True)


def get_K(row):
    K = np.loadtxt(row['intrinsics'], dtype=np.float64).reshape(3, 3)
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError('invalid RGBD-v2 camera intrinsics')
    return K


def paths(row, base=None):
    b = Path(base) if base is not None else BASE
    return dict(
        base=b,
        source_rgb=Path(row['source_rgb']),
        source_da3=b / 'da3' / row['image_file'].replace('.png', '.npy'),
        target_cloud=Path(row['target_cloud']),
        target_rendered_depth=b / 'target_depth' / row['cloud_file'].replace('.npy', '.depth.npy'),
    )


def T_gt_c2i(row):
    ip = np.asarray(row['source_pose'], dtype=np.float64)
    cp = np.asarray(row['target_pose'], dtype=np.float64)
    return np.linalg.inv(ip) @ cp


def T_gt_i2c(row):
    """GT image->cloud pose (inverse of cloud->image T_gt_c2i)."""
    return np.linalg.inv(T_gt_c2i(row))


def sanitized_row(row):
    """Inference-only whitelist (no GT poses / sensor depth / overlap)."""
    return {k: row[k] for k in WHITELIST}
