"""Formal EdgePX runner: edge-point correspondence + gates (no GT read).

Contract:
- inference workers receive an allowlist row (no GT paths/poses) via
  multiprocessing spawn with maxtasksperchild=1 (one fresh process per pair);
- per-pair exceptions are captured into error records, batch continues and
  partial sealed output is still written;
- sealed output stores config values, manifest md5, code hashes, input hashes,
  worker pids, timings, hypotheses and selections;
- gate decision is frozen: G0 observation gate + explicit edge support >=8;
  accepted is selected only among passing hypotheses; top_gate/top_inl are
  separate diagnostic fields.
"""
from __future__ import annotations

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))

from experiments.freereg_edgepx.configs import CONFIGS, ORDER, split_source_match_cfg

ALLOW_KEYS = (
    'pair_id', 'scene', 'src', 'tgt', 'source_rgb', 'source_depth_da3',
    'target_raw_depth', 'source_pix_calib', 'target_pix_calib', 'hashes',
    'source_depth_model', 'source_depth_precompute',
)
MIN_SUPPORT = 8
MAX_EVAL_HYPS = 25


def _sha256(path: Path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _md5(path: Path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _safe_row(row):
    return {k: row[k] for k in ALLOW_KEYS if k in row}


def _summary_obs(obs):
    keys = ['n_inview', 'visible_frac', 'nn08', 'nn10', 'nn15', 'nn25',
            'nn_med', 'geom_support', 'n_raw_hits', 'n_raw_unique',
            'raw_strict', 'raw_wide', 'raw_med_diff', 'rev_inview',
            'rev_n_unique', 'rev_strict', 'rev_wide', 'rev_med_diff', 'score']
    return {k: obs.get(k) for k in keys if k in obs}


def run_one(args):
    cfg_name, row, idx = args
    t_start = time.time()
    pid_label = row.get('pair_id', f'idx{idx}')
    try:
        from experiments.freereg_edgepx.configs import CONFIGS, split_source_match_cfg
        from experiments.freereg_edgepx import edge_points as EP
        from experiments.freereg_edgepx import pair_match as PM
        from experiments.freereg_arch import data_io, state_clean as SC, acceptance as AC
        cfg = CONFIGS[cfg_name]
        ep_cfg, pm_cfg = split_source_match_cfg(cfg)
        rowh = row.get('hashes', {})
        input_hashes = {}
        for k, path_key in (('source_rgb', 'source_rgb'),
                            ('source_depth_da3', 'source_depth_da3'),
                            ('target_raw_depth', 'target_raw_depth')):
            p = Path(row[path_key])
            input_hashes[k] = _md5(p)
            if rowh.get(k) and input_hashes[k] != rowh[k]:
                raise ValueError(f'input hash mismatch {k}: {p}')
        t0 = time.time()
        assets = data_io.load_pair_assets(row, view_ns='edgepx')
        t_load = time.time() - t0
        src, s_info = EP.build_source_cloud(assets, ep_cfg)
        tgt, t_info = EP.build_target_cloud(assets, ep_cfg)
        # budget contract: source cloud must respect source_budget
        if len(src['P']) > int(cfg.get('source_budget', 500)):
            raise RuntimeError(f"source budget exceeded {len(src['P'])}")
        tw0 = time.time()
        inst = SC.select_instances(assets['meta'], assets['masks'])
        obj = [x for x in inst if x['prompt'] in SC.SOURCE_OBJECTS]
        P_src = SC.source_boundary_points(
            assets['meta'], assets['masks'], assets['Ds'], assets['Ks'],
            instances=obj, max_points=12000, per_mask_cap=2000)
        base_skel = assets['base']['edge_info']['skeleton']
        witness = AC.prepare_witness(P_src, assets['raw_holdout'], base_skel,
                                     assets['Kt'], Ds=assets['Ds'], Ks=assets['Ks'])
        t_witness = time.time() - tw0
        tm0 = time.time()
        mres = PM.match_clouds(src, tgt, pm_cfg)
        t_match = time.time() - tm0
        tg0 = time.time()
        hyps = mres.get('hypotheses', [])[:MAX_EVAL_HYPS]
        evals = []
        for hi, h in enumerate(hyps):
            T = h['T']
            obs = AC.evaluate_pose_observation(T, witness, assets['Kt'])
            gate_obs = AC.evaluate_gate(obs, variant='full', cv=None,
                                        require_cv=False)
            n_support = int(h['n_pairs'])
            support_ok = bool(n_support >= MIN_SUPPORT)
            gate_pass = bool(gate_obs['pass_'] and support_ok)
            reasons = list(gate_obs['reasons'])
            if not support_ok:
                reasons.append('low_edge_support')
            evals.append(dict(
                idx=hi, T=T, s=float(h['s']), n_pairs=n_support,
                median_d=float(h['median_d']),
                mean_dir_deg=float(h['mean_dir_deg']),
                quick_score=int(h.get('quick_score', 0)),
                gate_score=float(gate_obs['score']),
                gate_pass=gate_pass, pass_obs=bool(gate_obs['pass_']),
                support_ok=support_ok, reasons=reasons,
                obs=_summary_obs(obs), matches=h['matches'],
            ))
        t_gate = time.time() - tg0
        passing = [e for e in evals if e['gate_pass']]
        accepted = max(passing, key=lambda e: (e['gate_score'], e['n_pairs'])) \
            if passing else None
        top_gate = max(evals, key=lambda e: (e['gate_score'], e['n_pairs'])) \
            if evals else None
        top_inl = max(evals, key=lambda e: (e['n_pairs'], -e['mean_dir_deg'],
                                            -e['median_d'])) if evals else None

        def _pack_sel(e):
            if e is None:
                return None
            return dict(T=e['T'].tolist(), s=e['s'], n_pairs=e['n_pairs'],
                        median_d=e['median_d'],
                        mean_dir_deg=e['mean_dir_deg'],
                        gate_score=e['gate_score'], gate_pass=e['gate_pass'],
                        reasons=e['reasons'], obs=e['obs'],
                        correspondences=e['matches'])

        selections = dict(accepted=_pack_sel(accepted),
                          top_gate=_pack_sel(top_gate),
                          top_inl=_pack_sel(top_inl))
        hyp_log = [dict(idx=e['idx'], n_pairs=e['n_pairs'],
                        median_d=e['median_d'], mean_dir_deg=e['mean_dir_deg'],
                        quick_score=e['quick_score'], gate_score=e['gate_score'],
                        gate_pass=e['gate_pass'], pass_obs=e['pass_obs'],
                        support_ok=e['support_ok'], reasons=e['reasons'],
                        obs=e['obs']) for e in evals]
        t_total = time.time() - t_start
        return dict(
            pair_id=pid_label, scene=row['scene'], config=cfg_name,
            idx=int(idx), worker_pid=int(os.getpid()),
            has_pose=bool(accepted is not None),
            accepted_selection=('accepted' if accepted is not None else None),
            selections=selections, hypotheses=hyp_log,
            n_hyp_evaluated=len(evals), n_gate_pass=len(passing),
            input_hashes=input_hashes,
            match_stats=mres.get('stats', {}),
            source_info=dict(s_info), target_info=dict(t_info),
            timings=dict(
                input_load_time_s=float(t_load),
                base_time_s=float(assets.get('base_time_s', 0.0)),
                source_total_time_s=float(s_info['source_total_time_s']),
                source_structure_time_s=float(s_info['source_structure_time_s']),
                source_sampling_time_s=float(s_info['source_sampling_time_s']),
                target_sampling_time_s=float(t_info['target_sampling_time_s']),
                witness_time_s=float(t_witness),
                match_time_s=float(t_match),
                gate_eval_time_s=float(t_gate),
                worker_total_time_s=float(t_total),
            ),
            pair_total_time_s=float(t_total),
            gate_version='G0_obs_full+G_support%d' % MIN_SUPPORT,
            min_support=MIN_SUPPORT,
            error=None,
        )
    except Exception as e:
        return dict(
            pair_id=pid_label, scene=row.get('scene', '?'), config=cfg_name,
            idx=int(idx), worker_pid=int(os.getpid()),
            has_pose=False, accepted_selection=None, selections=dict(
                accepted=None, top_gate=None, top_inl=None),
            hypotheses=[], n_hyp_evaluated=0, n_gate_pass=0,
            input_hashes={}, match_stats={},
            source_info={}, target_info={},
            timings=dict(worker_total_time_s=float(time.time() - t_start)),
            pair_total_time_s=float(time.time() - t_start),
            gate_version='G0_obs_full+G_support%d' % MIN_SUPPORT,
            min_support=MIN_SUPPORT,
            error=f'{type(e).__name__}: {e}\n{traceback.format_exc()}',
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='scannet')
    ap.add_argument('--split', default='dev24')
    ap.add_argument('--config', default='EDGEPX_MAIN')
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--indices', default=None)
    args = ap.parse_args()
    if args.manifest is None:
        args.manifest = str(ROOT / f'output/freereg_arch/manifests/scannet_{args.split}.json')
    manifest = json.load(open(args.manifest))
    pairs = manifest['pairs']
    idxs = ([int(x) for x in args.indices.split(',')] if args.indices
            else list(range(len(pairs))))
    cfg = CONFIGS[args.config]
    code_files = [Path(__file__).resolve(),
                  ROOT / 'experiments/freereg_edgepx/configs.py',
                  ROOT / 'experiments/freereg_edgepx/edge_points.py',
                  ROOT / 'experiments/freereg_edgepx/pair_match.py',
                  ROOT / 'experiments/freereg_arch/acceptance.py',
                  ROOT / 'experiments/freereg_arch/state_clean.py',
                  ROOT / 'experiments/freereg_arch/data_io.py',
                  ROOT / 'experiments/freereg_biedge/depth_plane_target.py',
                  ROOT / 'experiments/freereg_biedge/edge_depth_v2.py']
    code_hashes = {str(p.relative_to(ROOT)): _sha256(p) for p in code_files}
    t0 = time.time()
    jobs = [(args.config, _safe_row(pairs[i]), i) for i in idxs]
    records = {}
    ctx = mp.get_context('spawn')
    out_path = args.out
    if out_path is None:
        out_path = str(ROOT / f'output/freereg_edgepx/{args.split}_{args.config}.json')
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    def _write(complete):
        ordered = [records[k] for k in sorted(records)]
        sealed = dict(
            dataset=args.dataset, split=args.split, config=args.config,
            config_values=cfg, manifest_path=args.manifest,
            manifest_md5=hashlib.md5(Path(args.manifest).read_bytes()).hexdigest(),
            code_hashes=code_hashes,
            min_support=MIN_SUPPORT,
            gate_version='G0_obs_full+G_support%d' % MIN_SUPPORT,
            created_ns=time.time_ns(), wall_time_s=time.time() - t0,
            n_pairs=len(pairs), n_jobs_requested=len(idxs),
            complete=bool(complete), isolation='spawn+maxtasksperchild=1',
            env_threads={k: os.environ.get(k) for k in
                         ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                          'MKL_NUM_THREADS')},
            records=ordered,
        )
        with open(out_path, 'w') as f:
            json.dump(sealed, f)
        return sealed

    try:
        if args.jobs == 1:
            pool = ctx.Pool(1, maxtasksperchild=1)
        else:
            pool = ctx.Pool(args.jobs, maxtasksperchild=1)
        try:
            for rec in pool.imap_unordered(run_one, jobs):
                records[rec['pair_id']] = rec
                print(rec['pair_id'], 'pose', rec['has_pose'],
                      'npass', rec['n_gate_pass'],
                      'err', bool(rec.get('error')),
                      'pid', rec.get('worker_pid'),
                      't', round(rec['pair_total_time_s'], 2), flush=True)
                _write(False)
        finally:
            pool.close(); pool.join()
    finally:
        sealed = _write(len(records) == len(idxs))
        print('saved', out_path, 'n', len(records), 'complete', sealed['complete'],
              'wall', round(time.time() - t0, 2))


if __name__ == '__main__':
    main()
