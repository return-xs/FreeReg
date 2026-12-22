"""Prepare RGBDScenesV2 test inference caches (GT-free; inference manifest only).

Stages:
  jobs          : write DA3METRIC-LARGE job manifest (82 unique RGB + K)
  target_depth  : z-buffer radius2 + nearest fill target depth npy/png
  caches        : structural_cache/src + structural_cache/tgt_conf_adap_v2
  all           : jobs + target_depth + caches
DA3 inference is run separately by run_rgbdv2_da3.py in the DA3 environment.
Reuse validates dtype/shape/finite/source metadata; writes are atomic; runtime
history is append-only and bound to current inputs/content digests.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, platform, sys, time
import multiprocessing as mp
from pathlib import Path
import numpy as np
import cv2
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_inference_manifest, get_K, BASE, DA3_JOBS, INFERENCE_MANIFEST, sha256_file, hash_inputs,
)
from experiments.freereg_rgbdv2.rgbdv2_provenance import (
    FROZEN_DA3_MODEL, PIPELINE_VERSION, DA3_META, verify_da3_provenance,
    expected_src_cache_meta, expected_tgt_cache_meta, target_inputs_sha256,
)
from experiments.freereg_coarsepose.continuous_global import build_structural_cloud
from experiments.freereg_coarsepose.target_rendered_field import build_rendered_target_field
from experiments.freereg_coarsepose.build_target_field_variants import render_variant, H, W


def _atomic_npz(path, arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _valid_arrays(P, NP, wP, tr, label):
    P = np.asarray(P); NP = np.asarray(NP); wP = np.asarray(wP); tr = np.asarray(tr)
    if any(a.dtype != np.float32 for a in (P, NP, wP, tr)):
        raise ValueError(f'{label}: dtype must be float32')
    if P.ndim != 2 or P.shape[1] != 3 or len(P) == 0:
        raise ValueError(f'{label}: bad P shape {P.shape}')
    if NP.shape != P.shape or wP.shape != (len(P),) or tr.shape != (len(P),):
        raise ValueError(f'{label}: shape mismatch')
    if not all(np.isfinite(a).all() for a in (P, NP, wP, tr)):
        raise ValueError(f'{label}: nonfinite arrays')
    return True


def _check_cache(path, desired_meta):
    path = Path(path)
    if not path.is_file():
        return False, 'missing'
    try:
        z = np.load(path, allow_pickle=False)
        if not {'P', 'NP', 'wP', 'tr', 'meta_json'}.issubset(set(z.files)):
            return False, 'missing_keys'
        meta = json.loads(str(z['meta_json'].item()))
        if meta != desired_meta:
            return False, 'meta_mismatch'
        _valid_arrays(z['P'], z['NP'], z['wP'], z['tr'], str(path))
        return True, 'hit'
    except Exception:
        return False, 'invalid'


def src_one(task):
    da3_path, out_path, K, prov = task
    outp = Path(out_path)
    actual_sha = sha256_file(da3_path)
    if actual_sha != prov['out_sha256']:
        raise ValueError(f'DA3 depth content does not match provenance for {da3_path}')
    if not np.allclose(np.asarray(K, float), np.asarray(prov['intrinsics'], float), atol=1e-6):
        raise ValueError(f'DA3 job K mismatch for {da3_path}')
    desired = expected_src_cache_meta(prov, K)
    ok, _ = _check_cache(outp, desired)
    if ok:
        return 'src', outp.name, 'hit'
    D = np.load(da3_path).astype(np.float32)
    if D.shape != (H, W) or not np.isfinite(D).all() or not (D > 0).any():
        raise ValueError(f'bad DA3 depth {da3_path}: shape={D.shape}')
    P, NP, wP, tr = build_structural_cloud(D, K, stride=4, maxpts=2500, seed=1)
    P = P.astype(np.float32); NP = NP.astype(np.float32)
    wP = wP.astype(np.float32); tr = tr.astype(np.float32)
    _valid_arrays(P, NP, wP, tr, 'src')
    _atomic_npz(outp, dict(P=P, NP=NP, wP=wP, tr=tr,
                           meta_json=np.array(json.dumps(desired, sort_keys=True))))
    return 'src', outp.name, len(P)


def tgt_one(task):
    cloud_path, out_path, K = task
    outp = Path(out_path)
    desired = expected_tgt_cache_meta(cloud_path, K)
    ok, _ = _check_cache(outp, desired)
    if ok:
        return 'tgt', outp.name, 'hit'
    Q = np.load(cloud_path).astype(np.float64)
    P, NP, wP, tr, bmeta = build_rendered_target_field(
        Q, K, H, W, radius=None, conf_ratio=3.5, conf_floor=0.5,
        stride=4, maxpts=2500, seed=1)
    P = P.astype(np.float32); NP = NP.astype(np.float32)
    wP = wP.astype(np.float32); tr = tr.astype(np.float32)
    _valid_arrays(P, NP, wP, tr, 'tgt')
    _atomic_npz(outp, dict(P=P, NP=NP, wP=wP, tr=tr,
                           meta_json=np.array(json.dumps(desired, sort_keys=True))))
    return 'tgt', outp.name, len(P)


def _render_contract_ok(npy_p, png_p):
    try:
        if not (npy_p.is_file() and png_p.is_file()):
            return False
        D = np.load(npy_p)
        P = cv2.imread(str(png_p), cv2.IMREAD_UNCHANGED)
        if D.shape != (H, W) or D.dtype != np.float32 or not np.isfinite(D).all() or not (D > 0).all():
            return False
        if P is None or P.shape != (H, W) or P.dtype != np.uint16:
            return False
        exp = np.clip(np.asarray(D, np.float64) * 1000.0, 1, 65535).astype(np.uint16)
        return bool(np.max(np.abs(P.astype(np.int64) - exp.astype(np.int64))) <= 1)
    except Exception:
        return False


def render_one(task):
    cloud_path, npy_path, png_path, K = task
    npy_p = Path(npy_path); png_p = Path(png_path)
    if _render_contract_ok(npy_p, png_p):
        return 'render', npy_p.name, 'hit'
    C = np.load(cloud_path).astype(np.float64)
    D, valid, dist = render_variant(C, K, radius=2, fill=True, mode='rc')
    D = np.asarray(D, np.float32)
    if D.shape != (H, W) or not np.isfinite(D).all() or not (D > 0).all():
        raise ValueError(f'bad rendered depth for {cloud_path}')
    npy_p.parent.mkdir(parents=True, exist_ok=True); png_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = npy_p.with_name(npy_p.name + f'.tmp{os.getpid()}.npy')
    tmp_png = png_p.with_name(png_p.name + f'.tmp{os.getpid()}.png')
    np.save(tmp_npy, D)
    P = np.clip(np.asarray(D, np.float64) * 1000.0, 1, 65535).astype(np.uint16)
    if not cv2.imwrite(str(tmp_png), P):
        raise RuntimeError(f'cv2.imwrite failed {tmp_png}')
    D2 = np.load(tmp_npy); P2 = cv2.imread(str(tmp_png), cv2.IMREAD_UNCHANGED)
    if D2.shape != (H, W) or P2 is None or P2.shape != (H, W):
        raise RuntimeError(f'render temp verification failed {tmp_npy}')
    os.replace(tmp_npy, npy_p)
    os.replace(tmp_png, png_p)
    return 'render', npy_p.name, int(valid.sum())


def make_jobs(rows):
    jobs = []
    for p in rows:
        K = get_K(p)
        out = (BASE / 'da3' / p['image_file'].replace('.png', '.npy')).resolve()
        jobs.append(dict(rgb=p['source_rgb'], intrinsics=K.tolist(), out=str(out),
                         pair_id=p['pair_id']))
    uniq = {}
    for j in jobs:
        uniq.setdefault(j['out'], j)
    jobs = list(uniq.values())
    DA3_JOBS.parent.mkdir(parents=True, exist_ok=True)
    tmp = DA3_JOBS.with_name(DA3_JOBS.name + '.tmp')
    json.dump(jobs, open(tmp, 'w'), indent=1); os.replace(tmp, DA3_JOBS)
    print('wrote DA3 jobs', len(jobs), DA3_JOBS)
    return jobs


def _write_runtime(stage, data):
    p = BASE / 'runtime' / f'{stage}.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(data); rec['timestamp'] = time.time()
    runs = []
    if p.is_file():
        try:
            old = json.load(open(p))
            runs = old if isinstance(old, list) else old.get('runs', [])
        except Exception:
            runs = []
    runs.append(rec)
    tmp = p.with_name(p.name + '.tmp')
    json.dump(runs, open(tmp, 'w'), indent=1); os.replace(tmp, p)
    return runs


def _env_info():
    return dict(platform=platform.platform(), cpu_count=os.cpu_count(),
                OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),
                OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
                MKL_NUM_THREADS=os.environ.get('MKL_NUM_THREADS'))


def _run_tasks(fn, tasks, jobs):
    hits = built = 0
    with mp.get_context('spawn').Pool(max(1, min(int(jobs), len(tasks)))) as pool:
        for res in pool.imap_unordered(fn, tasks, chunksize=1):
            if res[2] == 'hit':
                hits += 1
            else:
                built += 1
    return hits, built


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['jobs', 'target_depth', 'caches', 'all'], default='all')
    ap.add_argument('--jobs', type=int, default=12)
    a = ap.parse_args()
    rows = load_inference_manifest()
    manifest_sha = sha256_file(INFERENCE_MANIFEST)
    if a.stage in ('jobs', 'all'):
        t0 = time.time(); jobs = make_jobs(rows)
        _write_runtime('jobs', dict(stage='jobs', wall_s=time.time() - t0,
                                    n_jobs=len(jobs), n_pairs=len(rows), env=_env_info(),
                                    complete=True, inference_manifest_sha256=manifest_sha,
                                    job_manifest_sha256=sha256_file(DA3_JOBS)))
    uniq_img = sorted({p['image_file'] for p in rows})
    uniq_cloud = sorted({p['cloud_file']: p for p in rows}.items())
    if a.stage in ('target_depth', 'all'):
        tasks = []
        for cloud_rel, p in uniq_cloud:
            K = get_K(p)
            npy = BASE / 'target_depth' / cloud_rel.replace('.npy', '.depth.npy')
            png = BASE / 'target_depth' / cloud_rel.replace('.npy', '.depth16.png')
            tasks.append((p['target_cloud'], str(npy.resolve()), str(png.resolve()), K))
        inputs_sha = target_inputs_sha256(rows)
        t0 = time.time(); hits, built = _run_tasks(render_one, tasks, a.jobs)
        wall = time.time() - t0
        rt = dict(stage='target_depth', wall_s=wall, jobs=min(int(a.jobs), len(tasks)),
                  n_tasks=len(tasks), unique_clouds=len(uniq_cloud), hits=hits, built=built,
                  env=_env_info(), complete=bool(hits + built == len(tasks)),
                  inference_manifest_sha256=manifest_sha, inputs_sha256=inputs_sha)
        _write_runtime('target_depth', rt)
        print('target_depth hit=%d built=%d wall=%.1fs' % (hits, built, wall), flush=True)
    if a.stage in ('caches', 'all'):
        prov_map, da3_meta_sha = verify_da3_provenance(rows)
        src_tasks = []
        for img_rel in uniq_img:
            row = next(p for p in rows if p['image_file'] == img_rel)
            K = get_K(row)
            da3 = BASE / 'da3' / img_rel.replace('.png', '.npy')
            out = BASE / 'structural_cache/src' / img_rel.replace('.png', '.npz')
            src_tasks.append((str(da3.resolve()), str(out), K, prov_map[str(da3.resolve())]))
        K_by_da3 = {str((BASE / 'da3' / r['image_file'].replace('.png', '.npy')).resolve()): r['intrinsics']
                    for r in rows}
        src_inputs_sha = hash_inputs([[t[0], prov_map[t[0]]['out_sha256'],
                                       K_by_da3[t[0]], sha256_file(K_by_da3[t[0]])]
                                      for t in src_tasks])
        t0 = time.time(); s_hits, s_built = _run_tasks(src_one, src_tasks, a.jobs)
        s_wall = time.time() - t0
        _write_runtime('cache_src', dict(stage='cache_src', wall_s=s_wall,
                                        jobs=min(int(a.jobs), len(src_tasks)),
                                        n_tasks=len(src_tasks), unique_images=len(uniq_img),
                                        hits=s_hits, built=s_built, env=_env_info(),
                                        complete=bool(s_hits + s_built == len(src_tasks)),
                                        inference_manifest_sha256=manifest_sha,
                                        da3_meta_sha256=da3_meta_sha,
                                        inputs_sha256=src_inputs_sha))
        print('src caches hit=%d built=%d wall=%.1fs' % (s_hits, s_built, s_wall), flush=True)
        tgt_tasks = []
        for cloud_rel, p in uniq_cloud:
            K = get_K(p)
            out = BASE / 'structural_cache/tgt_conf_adap_v2' / cloud_rel.replace('.npy', '.npz')
            tgt_tasks.append((p['target_cloud'], str(out), K))
        tgt_inputs_sha = target_inputs_sha256(rows)
        t0 = time.time(); t_hits, t_built = _run_tasks(tgt_one, tgt_tasks, a.jobs)
        t_wall = time.time() - t0
        _write_runtime('cache_tgt', dict(stage='cache_tgt', wall_s=t_wall,
                                        jobs=min(int(a.jobs), len(tgt_tasks)),
                                        n_tasks=len(tgt_tasks), unique_clouds=len(uniq_cloud),
                                        hits=t_hits, built=t_built, env=_env_info(),
                                        complete=bool(t_hits + t_built == len(tgt_tasks)),
                                        inference_manifest_sha256=manifest_sha,
                                        inputs_sha256=tgt_inputs_sha))
        print('tgt caches hit=%d built=%d wall=%.1fs' % (t_hits, t_built, t_wall), flush=True)
    print('DONE stage', a.stage)


if __name__ == '__main__':
    main()
