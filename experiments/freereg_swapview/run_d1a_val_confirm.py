"""GT-free artifact builder for independent D1-A confirmation on 7Scenes val 322.

Stages:
  caches : build canonical source/target structural caches under an independent base
  anchor : run frozen TF-Global V2 default solver on val (no GT)
  sp     : run frozen Structural-prior v2 (dense_source_grid+raw_target_field)
No GT is read in any stage; the method/selector constants are frozen.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, sys, time, traceback
from pathlib import Path
import multiprocessing as mp
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import get_K
from experiments.freereg_swapview.structure_representations import (
    environment_fingerprint, REP_SYSTEM_VERSION,
)
from experiments.freereg_swapview import run_structural_prior as RSP
from experiments.freereg_coarsepose.continuous_global import (
    build_structural_cloud, solve_continuous,
)
from experiments.freereg_coarsepose.target_rendered_field import build_rendered_target_field

MANIFEST = 'output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json'
DA3_ROOT = 'output/freereg_coarsepose/tfopt_dev/da3'
BASE = 'output/freereg_swapview/d1a_val_confirm/base'
ANCHOR_OUT = 'output/freereg_swapview/d1a_val_confirm/anchor_tf_global_v2_val.json'
SP_OUT = 'output/freereg_swapview/val_confirm_sp_rep_dense_grid_raw.json'
CACHE_MANIFEST = 'output/freereg_swapview/d1a_val_confirm/cache_manifest.json'
_G = {}


def _load_val():
    d = json.load(open(ROOT / MANIFEST))
    return d['pairs']


def _cache_one_src(task):
    rel, out_rel, da3_rel = task
    outp = ROOT / BASE / 'structural_cache/src' / out_rel
    if outp.is_file():
        try:
            z = np.load(outp)
            if (set(('P', 'NP', 'wP', 'tr')).issubset(set(z.files)) and
                    z['P'].shape[1] == 3 and np.isfinite(z['P']).all() and
                    np.isfinite(z['NP']).all() and np.isfinite(z['wP']).all()):
                return 'src', rel, 'skip_validated'
        except Exception:
            pass
    K = np.array([[585., 0., 320.], [0., 585., 240.], [0., 0., 1.]])
    D = np.load(ROOT / da3_rel).astype(np.float32)
    P, NP, wP, tr = build_structural_cloud(D, K, stride=4, maxpts=2500, seed=1)
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp.npz')
    np.savez(tmp, P=P.astype(np.float32), NP=NP.astype(np.float32),
             wP=wP.astype(np.float32), tr=tr.astype(np.float32))
    os.replace(tmp, outp)
    return 'src', rel, len(P)


def _cache_one_tgt(task):
    rel, cloud_rel, out_rel = task
    outp = ROOT / BASE / 'structural_cache/tgt_conf_adap_v2' / out_rel
    if outp.is_file():
        try:
            z = np.load(outp)
            if (set(('P', 'NP', 'wP', 'tr')).issubset(set(z.files)) and
                    z['P'].shape[1] == 3 and np.isfinite(z['P']).all() and
                    np.isfinite(z['NP']).all() and np.isfinite(z['wP']).all()):
                return 'tgt', rel, 'skip_validated'
        except Exception:
            pass
    K = np.array([[585., 0., 320.], [0., 585., 240.], [0., 0., 1.]])
    Q = np.load(cloud_rel).astype(np.float64)
    P, NP, wP, tr, meta = build_rendered_target_field(
        Q, K, 480, 640, radius=None, conf_ratio=3.5, conf_floor=0.5,
        stride=4, maxpts=2500, seed=1)
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp.npz')
    np.savez(tmp, P=P.astype(np.float32), NP=NP.astype(np.float32),
             wP=wP.astype(np.float32), tr=tr.astype(np.float32))
    os.replace(tmp, outp)
    return 'tgt', rel, len(P)


def build_caches(jobs):
    pairs = _load_val()
    imgs = sorted({p['image_file'] for p in pairs})
    clouds = sorted({p['cloud_file']: p['target_cloud'] for p in pairs}.items())
    src_tasks = [(im, im.replace('.png', '.npz'),
                  str((ROOT / DA3_ROOT / im.replace('.png', '.npy')).relative_to(ROOT)))
                 for im in imgs]
    tgt_tasks = [(cl, cr, cl.replace('.npy', '.npz')) for cl, cr in clouds]
    t0 = time.time(); done = 0
    with mp.get_context('spawn').Pool(jobs) as pool:
        for side, rel, n in pool.imap_unordered(_cache_one_src, src_tasks):
            done += 1
            if done % 100 == 0 or done == len(src_tasks):
                print('src caches', done, '/', len(src_tasks), rel, n, f'{time.time()-t0:.1f}s', flush=True)
        for side, rel, n in pool.imap_unordered(_cache_one_tgt, tgt_tasks):
            done += 1
            if done % 100 == 0:
                print('tgt caches progress', done - len(src_tasks), '/', len(tgt_tasks), rel, n, f'{time.time()-t0:.1f}s', flush=True)
    # write manifest of cache files+sizes (no GT)
    files = []
    import hashlib
    for side, sub in [('src', 'structural_cache/src'), ('tgt', 'structural_cache/tgt_conf_adap_v2')]:
        for p in sorted((ROOT / BASE / sub).rglob('*.npz')):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            files.append(dict(side=side, path=str(p.relative_to(ROOT)), sha256=h, bytes=p.stat().st_size))
    cm = dict(stage='caches', n_src=len(src_tasks), n_tgt=len(tgt_tasks),
              manifest=MANIFEST, base=BASE, da3_root=DA3_ROOT,
              builder='source build_structural_cloud(seed=1,stride=4,maxpts=2500); target build_rendered_target_field(radius=None,conf_ratio=3.5,conf_floor=0.5,stride=4,maxpts=2500,seed=1)',
              builder_args=dict(source=dict(stride=4, maxpts=2500, seed=1),
                                target=dict(height=480, width=640, radius=None, conf_ratio=3.5,
                                            conf_floor=0.5, stride=4, maxpts=2500, seed=1),
                                K=[[585., 0., 320.], [0., 585., 240.], [0., 0., 1.]]),
              environment=environment_fingerprint(),
              skip_existing='validated keys/shapes/finite only; invalid existing triggers rebuild',
              no_GT_read=True, files=files, wall_sec=float(time.time() - t0))
    out = ROOT / CACHE_MANIFEST; out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.tmp')
    json.dump(cm, open(tmp, 'w'), indent=1); os.replace(tmp, out)
    print('caches done', len(files), 'files', f'{time.time()-t0:.1f}s', out, flush=True)


def _anchor_one(task):
    pid, row, base = task
    t0 = time.time()
    try:
        basep = ROOT / base
        sp = basep / 'structural_cache/src' / row['image_file'].replace('.png', '.npz')
        tp = basep / 'structural_cache/tgt_conf_adap_v2' / row['cloud_file'].replace('.npy', '.npz')
        zs = np.load(sp); P, NP, wP = zs['P'], zs['NP'], zs['wP']
        zt = np.load(tp); Q, NQ, wQ = zt['P'], zt['NP'], zt['wP']
        T, sc, cands = solve_continuous(P, NP, wP, Q, NQ, wQ, seeds=(0, 1), stage2_top=4)
        return dict(pair_id=pid, scene=row['scene'], idx=int(row.get('idx', 0)),
                    T=np.asarray(T).tolist(), score=float(sc),
                    time_s=float(time.time() - t0), error=None)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), T=None, error=traceback.format_exc(),
                    time_s=float(time.time() - t0))


def build_anchor(jobs):
    pairs = _load_val()
    tasks = [(p['pair_id'], p, BASE) for p in pairs]
    t0 = time.time(); recs = {}
    with mp.get_context('spawn').Pool(jobs) as pool:
        for rec in pool.imap_unordered(_anchor_one, tasks):
            recs[rec['pair_id']] = rec
            if len(recs) % 50 == 0 or len(recs) == len(tasks) or rec.get('error'):
                print('anchor', len(recs), '/', len(tasks), rec['pair_id'], 'err', rec.get('error') is not None,
                      't', round(rec['time_s'], 1), flush=True)
    ordered = [recs[p['pair_id']] for p in pairs]
    out = dict(dataset='7scenes_val_overlap50', config='TF_GLOBAL',
               solve_config={'seeds': [0, 1], 'stage2_top': 4},
               target_dir='structural_cache/tgt_conf_adap_v2',
               n_pairs=len(pairs), n_jobs=len(pairs), complete=len(recs) == len(pairs),
               wall_s=float(time.time() - t0), seeds=[0, 1], stage2_top=4,
               provenance='newly generated on val split from frozen GT-free caches; not historical archive; not GT',
               records=ordered)
    path = ROOT / ANCHOR_OUT; path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    json.dump(out, open(tmp, 'w'), indent=1); os.replace(tmp, path)
    print('anchor saved', path, 'n', len(ordered), 'err', sum(1 for r in ordered if r.get('error')),
          'wall', round(out['wall_s'], 1), flush=True)


def _sp_init(da3_root):
    _G['da3_root'] = da3_root
    def _paths(ds, row):
        return dict(base=ROOT / BASE,
                    source_da3=ROOT / da3_root / row['image_file'].replace('.png', '.npy'),
                    target_cloud=Path(row['target_cloud']))
    RSP.paths = _paths


def _sp_one(task):
    pid, row, opt = task
    try:
        rec = RSP.run_one((pid, row, opt))
        return rec
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    candidates=[], refined_candidates=[])


def build_sp(jobs):
    pairs = _load_val()
    opt = dict(dataset='7scenes', trajectory=False, trajectory_dir='', tag='structural',
               rotation_opt=True, translation_prior='corr', control='none',
               input_mode='fixed', source_rep='dense_source_grid',
               target_rep='raw_target_field', source_proxy_contract='representation',
               rng_mode='independent')
    tasks = [(p['pair_id'], p, opt) for p in pairs]
    t0 = time.time(); recs = {}
    with mp.get_context('spawn').Pool(jobs, initializer=_sp_init, initargs=(DA3_ROOT,)) as pool:
        for rec in pool.imap_unordered(_sp_one, tasks, chunksize=1):
            recs[rec['pair_id']] = rec
            if len(recs) % 20 == 0 or len(recs) == len(tasks) or rec.get('error'):
                print('sp', len(recs), '/', len(tasks), rec['pair_id'], 'err', rec.get('error') is not None,
                      't', round(rec.get('sec', 0), 1), flush=True)
    ordered = [recs[p['pair_id']] for p in pairs]
    top = dict(meta=dict(
        dataset='7scenes', n=len(ordered), algorithm_version=RSP.REP_ALG_VERSION,
        input_mode='representation_split:dense_source_grid+raw_target_field:proxy=representation:rng=independent',
        representation_system=REP_SYSTEM_VERSION,
        source_representation='dense_source_grid', target_representation='raw_target_field',
        source_proxy_contract='representation', rng_mode='independent',
        jobs=int(jobs), environment=environment_fingerprint(), trajectory=False,
        tag='structural', note='structural-prior proposal on independent val split; D4/D5-independent; GT never read by proposal'),
        rows=ordered)
    path = ROOT / SP_OUT; path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    json.dump(top, open(tmp, 'w'), indent=1); os.replace(tmp, path)
    print('sp saved', path, 'n', len(ordered), 'err', sum(1 for r in ordered if r.get('error')),
          'n_cands_minmax', min(len(r.get('candidates') or []) for r in ordered),
          max(len(r.get('candidates') or []) for r in ordered), 'wall', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['caches', 'anchor', 'sp'], required=True)
    ap.add_argument('--jobs', type=int, default=32)
    a = ap.parse_args()
    if a.stage == 'caches':
        build_caches(a.jobs)
    elif a.stage == 'anchor':
        build_anchor(a.jobs)
    else:
        build_sp(a.jobs)
