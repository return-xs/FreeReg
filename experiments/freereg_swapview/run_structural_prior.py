"""Run structural-prior multi-start proposal (rotation normal prior + FFT density translation + proxy refine)."""
from __future__ import annotations
import argparse, json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K
from experiments.freereg_swapview.fixed_field_proposal import (
    build_fixed_source_data, make_objective_from_data,
)
from experiments.freereg_swapview.d3cache_proposal import build_d3cache_source_data
from experiments.freereg_swapview.structural_prior_proposal import propose_structural_prior
from experiments.freereg_swapview.structure_representations import (
    build_representation_inputs, environment_fingerprint, REP_SYSTEM_VERSION,
    SOURCE_REPS, TARGET_REPS, SOURCE_PROXY_CONTRACTS,
)
ALG_VERSION = 'structural_prior_v2_fixed_20261219'
REP_ALG_VERSION = 'structural_prior_v2_representation_split_20261219'


def _pair_seed(pid):
    return int(str(pid).split('_')[-1][-8:], 16) % 100000


def run_one(args):
    pid, row, opt = args
    t0 = time.time()
    try:
        ds = opt.get('dataset', '7scenes')
        K = get_K(ds, row); pp = paths(ds, row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        input_mode = opt.get('input_mode', 'fixed')
        src_rep = opt.get('source_rep')
        tgt_rep = opt.get('target_rep')
        rep_mode = bool(src_rep or tgt_rep)
        if rep_mode:
            if not (src_rep and tgt_rep):
                raise ValueError('both source_rep and target_rep are required in representation mode')
            obj, data = build_representation_inputs(
                Ds, Q, K, H, W, source_rep=src_rep, target_rep=tgt_rep,
                source_proxy_contract=opt.get('source_proxy_contract', 'representation'))
        else:
            # True legacy replay paths (unmodified historical behavior):
            # fixed = dense+raw old builder; d3cache = frozen cache loader.
            if input_mode == 'd3cache':
                if opt.get('rng_mode', 'legacy') != 'legacy':
                    raise ValueError('legacy d3cache path requires rng_mode=legacy')
                obj, data = build_d3cache_source_data(Ds, Q, K, H, W, row, ds)
            elif input_mode == 'fixed':
                if opt.get('rng_mode', 'legacy') != 'legacy':
                    raise ValueError('legacy fixed path requires rng_mode=legacy')
                obj, data = build_fixed_source_data(Ds, Q, K, K, H, W)
            else:
                raise ValueError('unknown input_mode: %r' % (input_mode,))
        control = opt.get('control', 'none')
        if control == 'weight_perm':
            rng = np.random.RandomState(_pair_seed(pid) + 17)
            w_perm = data['w_t'][rng.permutation(len(data['w_t']))]
            data = dict(data); data['w_t'] = w_perm
            obj = make_objective_from_data(data, K, H, W,
                                           source_fields=data.get('proxy_source'))
        elif control not in ('none', '', None):
            raise ValueError('unknown control: %r' % (control,))
        t1 = time.time()
        res = propose_structural_prior(
            obj, data, record_trajectory=opt['trajectory'],
            rotation_opt=opt.get('rotation_opt', True),
            translation_prior=opt.get('translation_prior', 'corr'),
            rng_mode=opt.get('rng_mode', 'legacy'))
        wall_prior = time.time() - t1
        traj_path = None
        if opt['trajectory'] and opt.get('trajectory_dir'):
            tdir = ROOT / opt['trajectory_dir'] / opt['tag']
            tdir.mkdir(parents=True, exist_ok=True)
            save = {}
            if res.get('init_x') is not None:
                save['init_x'] = np.asarray(res['init_x'], np.float32)
                save['init_proxy'] = np.asarray(res['init_proxy'], np.float32)
                save['init_corr'] = np.asarray(res['init_corr'], np.float32)
                save['init_rot'] = np.asarray(res['init_rot'], np.int32)
                save['init_peak'] = np.asarray(res['init_peak'], np.int32)
                save['refine_start_indices'] = np.asarray(
                    res['refine_start_indices'], np.int32)
            trs = res.get('refine_traj') or []
            n_traj = int(len(res.get('init_x') or []))
            for k, tr in enumerate(trs):
                if not tr: continue
                save[f'ref{k}_x'] = np.stack([z['x'] for z in tr], 0).astype(np.float32)
                save[f'ref{k}_s'] = np.asarray([z['score'] for z in tr], np.float32)
                n_traj += int(len(tr))
            if n_traj != int(res['n_eval']['total']):
                raise AssertionError('trajectory count %d != n_eval.total %d' %
                                     (n_traj, int(res['n_eval']['total'])))
            if len(trs) != len(res.get('refine_start_indices') or []):
                raise AssertionError('refine trajectory count != start count')
            save['n_eval_total'] = np.asarray([int(res['n_eval']['total'])], np.int64)
            traj_path = str(tdir / f'{pid}.npz'); np.savez_compressed(traj_path, **save)
        if rep_mode:
            alg_ver = REP_ALG_VERSION
            input_label = 'representation_split:' + src_rep + '+' + tgt_rep
        elif input_mode == 'd3cache':
            alg_ver = 'structural_prior_v3_d3cache_20261219'
            input_label = input_mode
        else:
            alg_ver = ALG_VERSION
            input_label = input_mode
        dmeta = data.get('meta', {}) if isinstance(data.get('meta', {}), dict) else {}
        meta = dict(res['meta'], algorithm_version=alg_ver,
                    input_mode=input_label,
                    representation_system=dmeta.get('representation_system'),
                    source_representation=dmeta.get('source_representation', src_rep),
                    proposal_source_representation=dmeta.get('proposal_source_representation', src_rep),
                    target_representation=dmeta.get('target_representation', tgt_rep),
                    proxy_source_representation=dmeta.get('proxy_source_representation'),
                    proxy_source_weight_convention=dmeta.get('proxy_source_weight_convention'),
                    source_proxy_contract=dmeta.get('source_proxy_contract'),
                    d1d3_impl=dmeta.get('d1d3_impl'),
                    trajectory=traj_path,
                    data_meta=data['meta'],
                    rotation_opt=bool(opt.get('rotation_opt', True)),
                    translation_prior=opt.get('translation_prior', 'corr'),
                    control=control,
                    pool_counts=res.get('pool_counts'),
                    timing=res.get('timing'),
                    note='structural prior multi-start; GT never read by proposal')
        return dict(pair_id=pid, scene=row['scene'], error=None,
                    candidates=res['candidates'],
                    refined_candidates=res['refined_candidates'],
                    n_init=res['n_init'], n_starts=res['n_starts'],
                    n_eval=res['n_eval'], meta=meta,
                    timing=res.get('timing'), pool_counts=res.get('pool_counts'),
                    sec=time.time() - t0, sec_prior=wall_prior,
                    sec_prep=t1 - t0)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(),
                    candidates=[], refined_candidates=[], sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--trajectory', type=int, default=0)
    ap.add_argument('--trajectory-dir', default='output/freereg_swapview/trajectories')
    ap.add_argument('--tag', default='structural')
    ap.add_argument('--rotation-opt', type=int, default=1)
    ap.add_argument('--translation-prior', default='corr', choices=['corr', 'random'])
    ap.add_argument('--control', default='none', choices=['none', 'weight_perm'])
    ap.add_argument('--input-mode', default='fixed', choices=['fixed', 'd3cache'],
                    help='legacy mode mapped onto representation layer')
    ap.add_argument('--source-rep', default=None, choices=list(SOURCE_REPS))
    ap.add_argument('--target-rep', default=None, choices=list(TARGET_REPS))
    ap.add_argument('--source-proxy-contract', default='representation',
                    choices=list(SOURCE_PROXY_CONTRACTS))
    ap.add_argument('--rng-mode', default='legacy', choices=['legacy', 'independent'])
    a = ap.parse_args()
    if bool(a.source_rep) != bool(a.target_rep):
        ap.error('--source-rep and --target-rep must be given together')
    man = load_manifest(a.dataset)
    pf = json.load(open(ROOT / a.pairs_file))
    ids = [r['pair_id'] for r in pf['pairs']]
    opt = dict(dataset=a.dataset, trajectory=bool(a.trajectory),
               trajectory_dir=a.trajectory_dir, tag=a.tag,
               rotation_opt=bool(a.rotation_opt),
               translation_prior=a.translation_prior,
               control=a.control,
               input_mode=a.input_mode,
               source_rep=a.source_rep, target_rep=a.target_rep,
               source_proxy_contract=a.source_proxy_contract,
               rng_mode=a.rng_mode)
    tasks = [(pid, man[pid], opt) for pid in ids]
    rows = []
    with mp.get_context('spawn').Pool(min(a.jobs, max(len(tasks), 1))) as pool:
        for rec in pool.imap_unordered(run_one, tasks):
            rows.append(rec)
            if len(rows) % 4 == 0 or len(rows) == len(tasks):
                print(len(rows), '/', len(tasks), 'err', sum(r.get('error') is not None for r in rows),
                      'last', rec['pair_id'], 'sec', round(rec.get('sec', 0), 1), flush=True)
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    if a.source_rep and a.target_rep:
        top_alg = REP_ALG_VERSION
        top_input = ('representation_split:' + a.source_rep + '+' + a.target_rep
                     + ':proxy=' + a.source_proxy_contract + ':rng=' + a.rng_mode)
    elif a.input_mode == 'd3cache':
        top_alg = 'structural_prior_v3_d3cache_20261219'
        top_input = a.input_mode
    else:
        top_alg = ALG_VERSION
        top_input = a.input_mode
    rep_mode = bool(a.source_rep and a.target_rep)
    json.dump(dict(meta=dict(dataset=a.dataset, n=len(rows), algorithm_version=top_alg,
                             input_mode=top_input,
                             representation_system=(REP_SYSTEM_VERSION if rep_mode else None),
                             source_representation=a.source_rep,
                             target_representation=a.target_rep,
                             source_proxy_contract=(a.source_proxy_contract if rep_mode else None),
                             rng_mode=a.rng_mode,
                             jobs=int(a.jobs),
                             environment=environment_fingerprint(),
                             trajectory=bool(a.trajectory), tag=a.tag,
                             note='structural-prior proposal; D4/D5-independent; GT offline only'),
                   rows=rows), open(outp, 'w'), indent=1)
    print('saved', outp)


if __name__ == '__main__':
    main()
