"""Phase-1 input/feature contract validation shared before matching/eval.

All validations read only inference-side artifacts (no GT manifest, no sensor
depth). Used by match_prune before GPU work and by eval before loading GT.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import cv2

from common import (
    ROOT, OUT, INFERENCE_MANIFEST, EXTRACT_CONFIG, EXTRACT_LAYERS, H, W,
    R0_BASE, R0_TARGET_DEPTH, sha256_file, read_json,
)
from experiments.freereg_rgbdv2.rgbdv2_common import get_K
from experiments.freereg_rgbdv2.rgbdv2_provenance import verify_da3_provenance
from experiments.freereg_coarsepose.build_target_field_variants import render_variant


def _unique_map(items, key, label):
    out = {}
    for i, it in enumerate(items):
        if not isinstance(it, dict) or key not in it:
            raise ValueError(f'{label}[{i}] missing {key}')
        k = it[key]
        if k in out:
            raise ValueError(f'{label} duplicate {key} {k}')
        out[k] = it
    return out


def verify_inputs_meta_full(inf_rows, inputs_meta_path, rerender_check=True):
    """Full Phase-1 input provenance + current file content + render parity check."""
    meta_path = Path(inputs_meta_path)
    im = read_json(meta_path)
    if im.get('stage') != 'phase1_inputs' or im.get('complete') is not True:
        raise ValueError('phase1_inputs meta not complete stage')
    inf_sha = sha256_file(INFERENCE_MANIFEST)
    if im.get('manifest_sha256') != inf_sha:
        raise ValueError('phase1_inputs manifest SHA mismatch')
    if int(im.get('n_pairs', -1)) != len(inf_rows):
        raise ValueError('phase1_inputs n_pairs mismatch')
    if int(im.get('n_unique_images', -1)) != 82 or int(im.get('n_unique_clouds', -1)) != 82:
        raise ValueError('phase1_inputs unique image/cloud count mismatch')
    mrows = im.get('rows')
    if not isinstance(mrows, list) or len(mrows) != len(inf_rows):
        raise ValueError('phase1_inputs rows length mismatch')
    for i, (a, b) in enumerate(zip(mrows, inf_rows)):
        if not isinstance(a, dict):
            raise ValueError(f'phase1_inputs rows[{i}] malformed')
        for k in ('pair_id', 'scene', 'image_file', 'cloud_file'):
            if a.get(k) != b[k]:
                raise ValueError(f'phase1_inputs rows[{i}] field {k} mismatch')
    if 'source_pose' in im or 'T_gt_c2i' in im:
        raise ValueError('phase1_inputs contains GT fields')

    src_list = im.get('sources'); tgt_list = im.get('targets')
    if not isinstance(src_list, list) or not isinstance(tgt_list, list):
        raise ValueError('phase1_inputs sources/targets missing')
    src = _unique_map(src_list, 'image_file', 'phase1_inputs.sources')
    tgt = _unique_map(tgt_list, 'cloud_file', 'phase1_inputs.targets')
    exp_src = sorted({r['image_file'] for r in inf_rows})
    exp_tgt = sorted({r['cloud_file'] for r in inf_rows})
    if sorted(src.keys()) != exp_src or sorted(tgt.keys()) != exp_tgt:
        raise ValueError('phase1_inputs source/target sets mismatch inference manifest')

    # DA3 provenance is recomputed from the frozen meta and current outputs.
    prov, da3_meta_sha = verify_da3_provenance(inf_rows)
    if im.get('da3_meta_sha256') != da3_meta_sha:
        raise ValueError('phase1_inputs da3_meta_sha256 mismatch')
    row_by_img = {}
    for r in inf_rows:
        row_by_img.setdefault(r['image_file'], r)
    for rel in exp_src:
        rec = src[rel]; row = row_by_img[rel]
        K = get_K(row)
        if not np.allclose(np.asarray(rec['K'], float), K, atol=1e-9):
            raise ValueError(f'source K record mismatch {rel}')
        rgb_p = Path(rec['source_rgb'])
        if not rgb_p.is_file() or sha256_file(rgb_p) != rec['source_rgb_sha256']:
            raise ValueError(f'current source RGB mismatch {rel}')
        if str(rgb_p) != str(rec['source_rgb']) or str(rgb_p) != str(row['source_rgb']):
            raise ValueError(f'source RGB path mismatch {rel}')
        ip = Path(rec['intrinsics'])
        if not ip.is_file() or str(ip) != str(row['intrinsics']) or sha256_file(ip) != rec['intrinsics_sha256']:
            raise ValueError(f'source intrinsics file mismatch {rel}')
        da3_p = (R0_BASE / 'da3' / rel.replace('.png', '.npy')).resolve()
        if Path(rec['da3_path']).resolve() != da3_p or not da3_p.is_file():
            raise ValueError(f'source DA3 path mismatch {rel}')
        if sha256_file(da3_p) != rec['da3_sha256'] or str(da3_p) not in prov:
            raise ValueError(f'source DA3 content/provenance mismatch {rel}')
        p = prov[str(da3_p)]
        if rec['da3_sha256'] != p['out_sha256'] or rec['da3_model'] != p['da3_model'] or \
                rec['da3_model_commit'] != p['model_commit'] or \
                rec['da3_model_config_sha256'] != p['model_config_sha256'] or \
                rec['da3_model_weights_sha256'] != p['model_weights_sha256']:
            raise ValueError(f'source DA3 provenance fields mismatch {rel}')

    row_by_cloud = {}
    for r in inf_rows:
        row_by_cloud.setdefault(r['cloud_file'], r)
    r0_max_npy = 0.0; r0_max_png = 0
    for rel in exp_tgt:
        rec = tgt[rel]; row = row_by_cloud[rel]
        K = get_K(row)
        if not np.allclose(np.asarray(rec['K'], float), K, atol=1e-9):
            raise ValueError(f'target K record mismatch {rel}')
        cp = Path(rec['target_cloud'])
        if str(cp) != str(rec['target_cloud']) or str(cp) != str(row['target_cloud']) or not cp.is_file() or sha256_file(cp) != rec['cloud_sha256']:
            raise ValueError(f'target cloud mismatch {rel}')
        ip = Path(rec['intrinsics'])
        if not ip.is_file() or str(ip) != str(row['intrinsics']) or sha256_file(ip) != rec['intrinsics_sha256']:
            raise ValueError(f'target intrinsics mismatch {rel}')
        npyp = Path(rec['npy_path']); pngp = Path(rec['png_path'])
        if not npyp.is_file() or not pngp.is_file():
            raise ValueError(f'target render files missing {rel}')
        if sha256_file(npyp) != rec['npy_sha256'] or sha256_file(pngp) != rec['png_sha256']:
            raise ValueError(f'target render file hash mismatch {rel}')
        if rerender_check:
            C = np.load(cp).astype(np.float64)
            D, _, _ = render_variant(C, K, radius=2, fill=True, mode='rc')
            D = np.asarray(D, np.float32)
            P = np.clip(np.asarray(D, np.float64) * 1000.0, 1, 65535).astype(np.uint16)
            if D.shape != (H, W) or not np.isfinite(D).all() or not (D > 0).all():
                raise ValueError(f'render shape check failed {rel}')
            SD = np.load(npyp); SP = cv2.imread(str(pngp), cv2.IMREAD_UNCHANGED)
            if SD.shape != D.shape or SP is None or SP.shape != P.shape:
                raise ValueError(f'render shape mismatch {rel}')
            if not np.array_equal(np.asarray(SD, np.float32), D) or not np.array_equal(SP, P):
                raise ValueError(f'render content differs from cloud+K {rel}')
            rn = R0_TARGET_DEPTH / rel.replace('.npy', '.depth.npy')
            rp = R0_TARGET_DEPTH / rel.replace('.npy', '.depth16.png')
            if not rn.is_file() or not rp.is_file():
                raise ValueError(f'R0 reference target depth missing {rel}')
            OD = np.load(rn); OP = cv2.imread(str(rp), cv2.IMREAD_UNCHANGED)
            if OD.shape != D.shape or OP is None or OP.shape != P.shape:
                raise ValueError(f'R0 target parity shape mismatch {rel}')
            nd = float(np.max(np.abs(D.astype(np.float64) - OD.astype(np.float64))))
            pd = int(np.max(np.abs(P.astype(np.int64) - OP.astype(np.int64))))
            r0_max_npy = max(r0_max_npy, nd); r0_max_png = max(r0_max_png, pd)
            if nd != 0.0 or pd != 0:
                raise ValueError(f'R0 target parity mismatch {rel}: npy={nd}, png={pd}')
    return im, src, tgt


def verify_features_meta_full(inf_rows, im, inputs_meta_path, features_meta_path,
                              expected_image_files=None, expected_cloud_files=None,
                              require_complete=True, check_file_hashes=True):
    """Validate features_meta bindings, exact record sets/duplicates, file hashes."""
    fm_path = Path(features_meta_path)
    fm = read_json(fm_path)
    if fm.get('stage') != 'features':
        raise ValueError('features meta stage mismatch')
    inf_sha = sha256_file(INFERENCE_MANIFEST)
    if fm.get('manifest_sha256') != inf_sha:
        raise ValueError('features meta manifest SHA mismatch')
    if fm.get('inputs_meta_sha256') != sha256_file(inputs_meta_path):
        raise ValueError('features meta inputs_meta_sha256 mismatch')
    if fm.get('extract_layers') != EXTRACT_LAYERS:
        raise ValueError('features meta extract_layers mismatch')
    if Path(fm.get('extract_config', '')).resolve() != EXTRACT_CONFIG.resolve():
        raise ValueError('features meta extract_config path mismatch')
    if fm.get('extract_config_sha256') != sha256_file(EXTRACT_CONFIG):
        raise ValueError('features meta extract_config_sha256 mismatch')
    if require_complete:
        if fm.get('complete') is not True or fm.get('subset') is not False:
            raise ValueError('features meta is not complete official 82/82')
    else:
        if fm.get('complete') is True:
            raise ValueError('unexpected complete features meta in subset mode')
    if int(fm.get('H', -1)) != H or int(fm.get('W', -1)) != W:
        raise ValueError('features meta H/W mismatch')
    sl = fm.get('sources'); tl = fm.get('targets')
    if not isinstance(sl, list) or not isinstance(tl, list):
        raise ValueError('features meta sources/targets missing')
    smap = _unique_map(sl, 'image_file', 'features.sources')
    tmap = _unique_map(tl, 'cloud_file', 'features.targets')
    if expected_image_files is None:
        expected_image_files = {r['image_file'] for r in inf_rows}
    if expected_cloud_files is None:
        expected_cloud_files = {r['cloud_file'] for r in inf_rows}
    if set(smap.keys()) != set(expected_image_files):
        raise ValueError('features source record set mismatch')
    if set(tmap.keys()) != set(expected_cloud_files):
        raise ValueError('features target record set mismatch')
    src_im = _unique_map(im.get('sources', []), 'image_file', 'inputs.sources')
    tgt_im = _unique_map(im.get('targets', []), 'cloud_file', 'inputs.targets')
    for rel, rec in smap.items():
        if rel not in src_im:
            raise ValueError(f'feature source missing inputs meta {rel}')
        b = src_im[rel]
        for k in ('source_rgb_sha256', 'da3_sha256', 'K'):
            if rec.get(k) != b.get(k):
                raise ValueError(f'feature source {k} mismatch {rel}')
        p = Path(rec['path'])
        if check_file_hashes:
            if not p.is_file() or sha256_file(p) != rec.get('sha256'):
                raise ValueError(f'source feature file hash mismatch {rel}')
    for rel, rec in tmap.items():
        if rel not in tgt_im:
            raise ValueError(f'feature target missing inputs meta {rel}')
        b = tgt_im[rel]
        for k in ('png_sha256', 'cloud_sha256', 'K'):
            if rec.get(k) != b.get(k):
                raise ValueError(f'feature target {k} mismatch {rel}')
        pngp = Path(rec.get('png_path', ''))
        if str(pngp) != str(b.get('png_path')) or not pngp.is_file() or sha256_file(pngp) != rec.get('png_sha256'):
            raise ValueError(f'feature target PNG binding mismatch {rel}')
        p = Path(rec['path'])
        if check_file_hashes:
            if not p.is_file() or sha256_file(p) != rec.get('sha256'):
                raise ValueError(f'target feature file hash mismatch {rel}')
    return fm, smap, tmap


def validate_idx_pairs_json(x, label):
    """Validate JSON index-pair list: empty [] -> (0,2); else strict int [i,j]."""
    if not isinstance(x, list):
        raise ValueError(f'{label} must be a list')
    if len(x) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    rows = []
    seen = set()
    for i, p in enumerate(x):
        if not isinstance(p, list) or len(p) != 2:
            raise ValueError(f'{label}[{i}] must be a 2-list')
        for v in p:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f'{label}[{i}] must contain JSON integers')
        t = (p[0], p[1])
        if t in seen:
            raise ValueError(f'{label} duplicate index pair {t}')
        seen.add(t)
        rows.append(t)
    return np.asarray(rows, dtype=np.int64)
