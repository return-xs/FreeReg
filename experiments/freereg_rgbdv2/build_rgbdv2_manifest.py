"""Build RGBDScenesV2 test manifests from curated matchable_20261021 CSV.

Protocol: 468 curated pairs (exclusions applied) filtered by overlap>=0.5 ->
231 pairs. Outputs (1) strict whitelist inference manifest (no GT/depth/
overlap fields; Phase-1 reads only this), and (2) full GT manifest (Phase-2
evaluator/diagnosis only) with T_gt_c2i=cloud->image and T_gt_i2c=inv.
"""
from __future__ import annotations
import csv, hashlib, json, os, pickle, re, sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    DATA, META_ROOT, CURATED, MANIFEST, INFERENCE_MANIFEST, N_EXPECTED, WHITELIST,
)

EXPECTED_SCENES = {11: 20, 12: 41, 13: 73, 14: 97}
EXPECTED_UNIQUE_IMAGES = 82
EXPECTED_UNIQUE_CLOUDS = 82


def _atomic_write_bytes(path, payload_bytes):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_bytes(payload_bytes)
    os.replace(tmp, path)


def _scene_num(scene):
    m = re.search(r'scene_(\d+)', str(scene))
    if not m:
        raise ValueError(f'unrecognized scene name {scene!r}')
    return int(m.group(1))


def build():
    csvp = CURATED / 'matchable_pair_rgbdv2_test.csv'
    rows = list(csv.DictReader(open(csvp, newline='')))
    if len(rows) != 468:
        raise ValueError(f'unexpected curated CSV row count {len(rows)} != 468')
    all_ids = [r['pair_id'] for r in rows]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError('duplicate pair_id in curated CSV')
    sel = [r for r in rows if float(r['overlap']) >= 0.5]
    if len(sel) != N_EXPECTED:
        raise ValueError(f'overlap>=0.5 count {len(sel)} != {N_EXPECTED}')
    meta = pickle.load(open(META_ROOT / 'test.pkl', 'rb'))
    if len(meta) != 497:
        raise ValueError(f'unexpected metadata test.pkl rows {len(meta)} != 497')
    idx = {}
    for e in meta:
        key = (str(e['scene_name']), str(e['image_file']), str(e['cloud_file']))
        if key in idx:
            raise ValueError(f'duplicate metadata key {key}')
        idx[key] = e

    out_pairs = []
    K_by_scene = {}
    file_checked = set()
    for r in sel:
        key = (r['scene_name'], r['image_file'], r['cloud_file'])
        if key not in idx:
            raise KeyError(key)
        e = idx[key]
        overlap = float(r['overlap'])
        if abs(overlap - float(e['overlap'])) > 1e-9:
            raise ValueError(f'overlap mismatch {key}: {overlap} vs {e["overlap"]}')
        img_pose = np.asarray(e['image_pose'], dtype=np.float64)
        cld_pose = np.asarray(e['cloud_pose'], dtype=np.float64)
        for nm, P in (('image_pose', img_pose), ('cloud_pose', cld_pose)):
            if P.shape != (4, 4) or not np.isfinite(P).all():
                raise ValueError(f'invalid {nm} {key}')
            if not np.allclose(P[3], [0, 0, 0, 1], atol=1e-6):
                raise ValueError(f'non-affine {nm} {key}')
        c2i = np.asarray(e['cloud_to_image'], dtype=np.float64)
        if c2i.shape != (4, 4) or not np.isfinite(c2i).all():
            raise ValueError(f'invalid cloud_to_image {key}')
        c2i_calc = np.linalg.inv(img_pose) @ cld_pose
        if np.abs(c2i - c2i_calc).max() > 1e-6:
            raise ValueError(f'cloud_to_image convention mismatch {key}: {np.abs(c2i-c2i_calc).max()}')
        img_p = DATA / r['image_file']
        dep_p = DATA / r['depth_file']
        cld_p = DATA / r['cloud_file']
        kp = DATA / r['scene_name'] / 'camera-intrinsics.txt'
        for p in (img_p, dep_p, cld_p, kp):
            if not p.is_file():
                raise FileNotFoundError(p)
        if str(img_p) not in file_checked:
            im = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
            if im is None or im.shape[:2] != (480, 640):
                raise ValueError(f'unreadable/bad image shape {img_p}: {None if im is None else im.shape}')
            file_checked.add(str(img_p))
        if str(dep_p) not in file_checked:
            dm = cv2.imread(str(dep_p), cv2.IMREAD_UNCHANGED)
            if dm is None or dm.shape[:2] != (480, 640) or dm.dtype != np.uint16:
                raise ValueError(f'unreadable/bad depth {dep_p}: {None if dm is None else (dm.shape, dm.dtype)}')
            file_checked.add(str(dep_p))
        if str(cld_p) not in file_checked:
            Q = np.load(cld_p)
            if Q.ndim != 2 or Q.shape[1] != 3 or len(Q) < 4 or not np.isfinite(Q).all():
                raise ValueError(f'bad cloud {cld_p}: {Q.shape}')
            file_checked.add(str(cld_p))
        if str(kp) not in K_by_scene:
            K = np.loadtxt(kp, dtype=np.float64).reshape(3, 3)
            if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
                raise ValueError(f'invalid K {kp}')
            K_by_scene[str(kp)] = K
        out_pairs.append(dict(
            pair_id=str(r['pair_id']), scene=str(r['scene_name']),
            image_file=str(r['image_file']), depth_file=str(r['depth_file']),
            cloud_file=str(r['cloud_file']),
            source_rgb=str(img_p), source_depth_gt=str(dep_p),
            target_cloud=str(cld_p), intrinsics=str(kp),
            overlap=float(e['overlap']), img_overlap=float(e['img_overlap']),
            pcd_overlap=float(e['pcd_overlap']),
            source_pose=img_pose.tolist(), target_pose=cld_pose.tolist(),
            T_gt_c2i=c2i.tolist(), T_gt_i2c=np.linalg.inv(c2i).tolist(),
            curated_repeat_type=r.get('repeat_type'),
            curated_repeat_level=r.get('repeat_level'),
        ))
    if len(out_pairs) != N_EXPECTED:
        raise ValueError('output pair count mismatch')
    out_pairs.sort(key=lambda z: z['pair_id'])
    scene_counts = Counter(_scene_num(p['scene']) for p in out_pairs)
    if dict(scene_counts) != EXPECTED_SCENES:
        raise ValueError(f'scene counts mismatch {dict(scene_counts)} != {EXPECTED_SCENES}')
    if len({p['image_file'] for p in out_pairs}) != EXPECTED_UNIQUE_IMAGES:
        raise ValueError('unique source image count mismatch')
    if len({p['cloud_file'] for p in out_pairs}) != EXPECTED_UNIQUE_CLOUDS:
        raise ValueError('unique target cloud count mismatch')
    Ks = [K_by_scene[k] for k in sorted(K_by_scene)]
    for K in Ks[1:]:
        if not np.allclose(K, Ks[0], atol=1e-6):
            raise ValueError('per-scene intrinsics differ')
    K_map = {Path(k).parent.name: K.tolist() for k, K in sorted(K_by_scene.items())}

    # strict whitelist inference manifest first
    inf_pairs = [{k: p[k] for k in WHITELIST} for p in out_pairs]
    inf_payload = dict(
        name='rgbdv2_test_matchable_overlap50_inference', dataset='rgbdv2', split='test',
        protocol='curated matchable_20261021 + AGENTS overlap>=0.5; strict inference whitelist',
        n_pairs=len(inf_pairs), n_scenes=len(scene_counts),
        n_unique_images=EXPECTED_UNIQUE_IMAGES, n_unique_clouds=EXPECTED_UNIQUE_CLOUDS,
        scenes={f'scene_{k:02d}': int(v) for k, v in sorted(scene_counts.items())},
        whitelist=list(WHITELIST), pairs=inf_pairs,
    )
    inf_bytes = json.dumps(inf_payload, indent=1).encode('utf-8')
    inf_sha = hashlib.sha256(inf_bytes).hexdigest()
    _atomic_write_bytes(INFERENCE_MANIFEST, inf_bytes)
    if hashlib.sha256(Path(INFERENCE_MANIFEST).read_bytes()).hexdigest() != inf_sha:
        raise ValueError('inference manifest write verification failed')

    # full GT manifest (Phase-2 only)
    payload = dict(
        name='rgbdv2_test_matchable_overlap50', dataset='rgbdv2', split='test',
        protocol='curated matchable_20261021 + AGENTS overlap>=0.5',
        source_csv=str(csvp), curated_csv_rows=len(rows),
        curated_csv_sha256=hashlib.sha256(open(csvp, 'rb').read()).hexdigest(),
        source_metadata=str(META_ROOT / 'test.pkl'),
        source_metadata_sha256=hashlib.sha256(open(META_ROOT / 'test.pkl', 'rb').read()).hexdigest(),
        inference_manifest=str(INFERENCE_MANIFEST),
        inference_manifest_sha256=inf_sha,
        n_pairs=len(out_pairs), n_scenes=len(scene_counts),
        n_unique_images=EXPECTED_UNIQUE_IMAGES, n_unique_clouds=EXPECTED_UNIQUE_CLOUDS,
        overlap_policy='source metadata overlap (bidirectional 3D NN r=0.0375, min) filtered >=0.5; curated exclusions already applied by matchable CSV',
        scenes={f'scene_{k:02d}': int(v) for k, v in sorted(scene_counts.items())},
        intrinsics=K_map, pairs=out_pairs,
    )
    gt_bytes = json.dumps(payload, indent=1).encode('utf-8')
    _atomic_write_bytes(MANIFEST, gt_bytes)
    print(json.dumps({k: payload[k] for k in ('n_pairs', 'n_scenes', 'n_unique_images', 'n_unique_clouds', 'scenes', 'curated_csv_rows', 'inference_manifest_sha256')}, indent=1))
    print('wrote', INFERENCE_MANIFEST)
    print('wrote', MANIFEST)


if __name__ == '__main__':
    build()
