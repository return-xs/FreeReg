"""Phase-1 GT-free evidence + frozen selectors on RGBDScenesV2 test proposals.

Reads ONLY the strict whitelist inference manifest and validated proposal
files (anchor/D4/SP) bound by digests. Workers receive whitelist rows and
proposal candidate poses only. No GT poses/depth/overlap are read or stored.
Selections/evidence are written and frozen before any Phase-2 GT evaluator.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, platform, sys, time, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_inference_manifest, get_K, paths, BASE, INFERENCE_MANIFEST,
    sha256_file, pose_sha256,
)
from experiments.freereg_rgbdv2.rgbdv2_binding import (
    R0_FORMULAS, R0_SETS, EXPECTED_METHODS, COMP_KEYS, load_proposal_bundle,
)
from experiments.freereg_rgbdv2.rgbdv2_provenance import (
    verify_da3_provenance, verify_src_caches_for_rows, verify_tgt_caches_for_rows,
    target_inputs_sha256,
)
from experiments.freereg_swapview.anchor_d5_selector import (
    make_d5_objectives, candidate_rotvec_translation, D5_SG, D5_ST, D5_SEARCH_WEIGHT, _valid_se3,
)
from experiments.freereg_swapview.d1a_rotation_selector import (
    load_rotation_normals, rotation_evidence_scores,
)
from experiments.freereg_d1d.d1d_multievidence_selector import (
    load_nn_sample, _nn_scores_with_tree, build_fixed_budget_bank,
)
from experiments.freereg_swapview.structure_representations import build_representation_inputs
from experiments.freereg_multirep.multirep_diag import (
    pose_dedup_lists, build_roundrobin_bank, formula_score, select_candidate,
)

_G = {}
FORMULAS = R0_FORMULAS


def _init(base, rows, bundle_Ts, bundle_specs):
    _G['base'] = Path(base); _G['rows'] = rows
    _G['Ts'] = bundle_Ts; _G['specs'] = bundle_specs


def _one(pid):
    t_all = time.perf_counter()
    timing = {}
    try:
        row = _G['rows'][pid]; base = _G['base']
        K = get_K(row)
        pp = paths(row, base=base)
        t0 = time.perf_counter(); Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        timing['load_inputs_sec'] = time.perf_counter() - t0
        Ts = [np.asarray(T, dtype=np.float64) for T in _G['Ts'][pid]]
        specs = [tuple(s) for s in _G['specs'][pid]]
        if len(specs) != len(Ts) or not Ts:
            raise ValueError('candidate spec/T mismatch')
        for i, T in enumerate(Ts):
            if not _valid_se3(T):
                raise ValueError(f'invalid candidate T at {i}')
        candidate_ids = [f'{pid}|{s}|r{int(r)}' for s, r in specs]

        # evidence channels on full raw pool
        t0 = time.perf_counter()
        obj_search, obj_sel = make_d5_objectives('7scenes', row, base=base)
        X = candidate_rotvec_translation(Ts)
        s_search = np.asarray(obj_search.score_batch(X, sg=D5_SG, st=D5_ST), float).reshape(-1)
        s_sel = np.asarray(obj_sel.score_batch(X, sg=D5_SG, st=D5_ST), float).reshape(-1)
        d5 = s_sel + float(D5_SEARCH_WEIGHT) * s_search
        timing['d5_score_full_sec'] = time.perf_counter() - t0
        if not np.isfinite(d5).all():
            raise ValueError('nonfinite D5')
        t0 = time.perf_counter()
        normals = load_rotation_normals('7scenes', row, base=base)
        rot = np.asarray(rotation_evidence_scores(Ts, normals['ns'], normals['ws'], normals['nt'], normals['wt']), float).reshape(-1)
        timing['rot_score_full_sec'] = time.perf_counter() - t0
        if not np.isfinite(rot).all():
            raise ValueError('nonfinite rot')
        t0 = time.perf_counter()
        nsamp = load_nn_sample('7scenes', row, base=base)
        tree = cKDTree(nsamp['Qt'])
        nn = np.asarray(_nn_scores_with_tree(Ts, nsamp, tree), float).reshape(-1)
        timing['nn_score_full_sec'] = time.perf_counter() - t0
        if not np.isfinite(nn).all():
            raise ValueError('nonfinite nn')
        t0 = time.perf_counter()
        obj_raw, _ = build_representation_inputs(Ds, Q, K, H, W, source_rep='dense_source_grid', target_rep='raw_target_field')
        c_raw = obj_raw.score_components(Ts)
        timing['raw_field_full_sec'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        obj_fill, _ = build_representation_inputs(Ds, Q, K, H, W, source_rep='dense_source_grid', target_rep='filled_target_field')
        c_fill = obj_fill.score_components(Ts)
        timing['fill_field_full_sec'] = time.perf_counter() - t0
        raw = {k: [float(x) for x in np.asarray(c_raw[k], float).reshape(-1)] for k in COMP_KEYS}
        fill = {k: [float(x) for x in np.asarray(c_fill[k], float).reshape(-1)] for k in COMP_KEYS}
        for comp in (raw, fill):
            for k, v in comp.items():
                if len(v) != len(Ts) or not np.isfinite(v).all():
                    raise ValueError(f'bad component {k}')
        rec = dict(d5=[float(x) for x in d5], rot=[float(x) for x in rot],
                   nn=[float(x) for x in nn], raw=raw, fill=fill)

        # candidate sets
        anchor_T = Ts[0]
        # global pool order: anchor, d4..., sp_raw..., sp_filled..., sp_point...
        d4_idx = [i for i, (s, _) in enumerate(specs) if s == 'd4']
        sp_raw_idx = [i for i, (s, _) in enumerate(specs) if s == 'sp_raw']
        d4_Ts = [Ts[i] for i in d4_idx]
        sp_raw_Ts = [Ts[i] for i in sp_raw_idx]
        if d4_idx != list(range(1, 1 + len(d4_idx))):
            raise ValueError('d4 candidates must immediately follow anchor')
        if sp_raw_idx != list(range(1 + len(d4_idx), 1 + len(d4_idx) + len(sp_raw_idx))):
            raise ValueError('sp_raw candidates must follow d4')
        bank = build_fixed_budget_bank(anchor_T, d4_Ts, sp_raw_Ts)
        cur_idx = [int(i) for i in bank['bank_pool_indices']]
        for i in cur_idx:
            if i < 0 or i >= len(Ts):
                raise ValueError('current bank index outside raw pool')
        # contract: bank function indices are directly global for anchor+d4+sp_raw prefix
        pool_idx, dup_of = pose_dedup_lists(specs, Ts)
        # required RR bank: construction failure is a contract error (not swallowed)
        rr_meta = build_roundrobin_bank(specs, Ts, candidate_ids=candidate_ids)
        rr_idx = [int(i) for i in rr_meta['retained_indices']]
        sets = {'current_bank14': cur_idx, 'bank_b14_rr4': rr_idx,
                'pool_unique': [int(i) for i in pool_idx]}
        selections = {}
        for set_name, idx in sets.items():
            selections[set_name] = {}
            for f in FORMULAS:
                j = select_candidate(rec, idx, f)
                sc_vec = formula_score(rec, idx, f)
                selections[set_name][f] = dict(
                    pool_index=int(j), candidate_id=candidate_ids[int(j)],
                    T=np.asarray(Ts[int(j)], float).tolist(),
                    source=specs[int(j)][0], rank=int(specs[int(j)][1]),
                    score=float(sc_vec[idx.index(int(j))]))
        # D5-only selections (common D5 composite; no SP proxy scores)
        d5_cur = int(cur_idx[int(np.argmax(d5[cur_idx]))])
        d5_pool = int(pool_idx[int(np.argmax(d5[pool_idx]))])
        methods = {
            'anchor': dict(T=np.asarray(anchor_T, float).tolist(), source='anchor', rank=0, pool_index=0),
            'd5_current': dict(T=np.asarray(Ts[d5_cur], float).tolist(), source=specs[d5_cur][0], rank=int(specs[d5_cur][1]), pool_index=d5_cur),
            'd5_pool': dict(T=np.asarray(Ts[d5_pool], float).tolist(), source=specs[d5_pool][0], rank=int(specs[d5_pool][1]), pool_index=d5_pool),
        }
        for set_name in sets:
            for f in FORMULAS:
                sel = selections[set_name][f]
                methods[f'{set_name}::{f}'] = dict(T=sel['T'], source=sel['source'], rank=sel['rank'], pool_index=sel['pool_index'])
        methods['default'] = dict(methods['current_bank14::M_raw5'])
        if set(methods) != set(EXPECTED_METHODS):
            raise ValueError('method schema mismatch')
        timing['total_sec'] = time.perf_counter() - t_all
        return dict(
            pair_id=pid, scene=row.get('scene'), error=None,
            specs=[[s, int(r)] for s, r in specs], candidate_ids=candidate_ids,
            candidate_pose_sha256=[pose_sha256(T) for T in Ts],
            n_pool_raw=len(Ts), n_pool_unique=len(pool_idx),
            pool_unique_indices=[int(i) for i in pool_idx],
            duplicate_of_index=[None if x is None else int(x) for x in dup_of],
            current_bank14=dict(retained_indices=cur_idx, roles=list(bank['roles']),
                               sources=list(bank['sources']), ranks=[int(x) for x in bank['ranks']],
                               underfill=bool(bank['underfill']), duplicate_skipped=bank['duplicate_skipped']),
            bank_b14_rr4=rr_meta,
            selections=selections, methods=methods,
            channels=rec, timing={k: float(v) for k, v in timing.items()},
        )
    except Exception:
        return dict(pair_id=pid, scene=_G['rows'].get(pid, {}).get('scene'),
                    error=traceback.format_exc(), timing={}, methods={}, selections={})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(INFERENCE_MANIFEST))
    ap.add_argument('--base', default=str(BASE))
    ap.add_argument('--anchor', required=True)
    ap.add_argument('--d4', required=True)
    ap.add_argument('--sp-raw', required=True)
    ap.add_argument('--sp-filled', required=True)
    ap.add_argument('--sp-point', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--smoke-subset', action='store_true',
                    help='Explicit non-official subset smoke mode; output meta complete=false')
    a = ap.parse_args()
    if a.limit and not a.smoke_subset:
        raise SystemExit('--limit requires explicit --smoke-subset (official R0 must use full 231)')
    if a.smoke_subset and not a.limit:
        raise SystemExit('--smoke-subset requires --limit > 0')
    rows_all = load_inference_manifest(a.manifest)
    manifest_sha = sha256_file(a.manifest)
    prov_map, da3_meta_sha = verify_da3_provenance(rows_all)
    base_res = str(Path(a.base).resolve())
    verify_src_caches_for_rows(rows_all, prov_map, base=a.base)
    verify_tgt_caches_for_rows(rows_all, base=a.base)
    target_sha = target_inputs_sha256(rows_all)
    rows = rows_all[:a.limit] if a.limit else rows_all
    ids = [r['pair_id'] for r in rows]
    sp_paths = {'sp_raw': a.sp_raw, 'sp_filled': a.sp_filled, 'sp_point': a.sp_point}
    bundle = load_proposal_bundle(a.anchor, a.d4, sp_paths, expected_ids=set(ids),
                                  require_complete=not a.smoke_subset, manifest_sha=manifest_sha,
                                  expected_da3_meta_sha256=da3_meta_sha, expected_base=base_res,
                                  expected_target_inputs_sha256=target_sha)
    for label in bundle['labels']:
        if set(bundle['maps'][label]) != set(ids):
            raise ValueError(f'proposal {label} does not cover selection pair set')
    sanitized = {r['pair_id']: r for r in rows}
    bundle_Ts = {pid: [np.asarray(T, float) for T in bundle['Ts'][pid]] for pid in ids}
    bundle_specs = {pid: bundle['specs'][pid] for pid in ids}
    t0 = time.time(); out_rows = {}
    with mp.get_context('spawn').Pool(max(1, min(a.jobs, len(ids))), initializer=_init,
                                     initargs=(a.base, sanitized, bundle_Ts, bundle_specs)) as pool:
        for rec in pool.imap_unordered(_one, ids, chunksize=1):
            out_rows[rec['pair_id']] = rec
            if len(out_rows) % 10 == 0 or len(out_rows) == len(ids) or rec.get('error'):
                print(len(out_rows), '/', len(ids), rec['pair_id'], 'err', rec.get('error') is not None, flush=True)
    ordered = [out_rows[p] for p in ids]
    n_err = sum(r.get('error') is not None for r in ordered)
    wall = float(time.time() - t0)
    official = (not a.smoke_subset) and len(ordered) == len(rows_all) and n_err == 0
    payload = dict(meta=dict(
        protocol='RGBDV2-SELECT-20261221-v2', dataset='rgbdv2', n=len(ordered),
        n_manifest=len(rows_all), subset=bool(a.smoke_subset or len(ordered) != len(rows_all)),
        complete=bool(official), n_errors=int(n_err),
        manifest=str(Path(a.manifest).resolve()),
        inference_manifest_sha256=manifest_sha,
        da3_meta_sha256=da3_meta_sha,
        base=base_res,
        target_inputs_sha256=target_sha,
        proposal_files={k: str(bundle['paths'][k]) for k in bundle['paths']},
        proposal_file_sha256=bundle['digests'],
        formulas=list(FORMULAS), candidate_sets=list(R0_SETS),
        jobs=int(min(a.jobs, len(ids))), cpu_count=os.cpu_count(),
        platform=platform.platform(),
        env=dict(OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),
                 OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
                 MKL_NUM_THREADS=os.environ.get('MKL_NUM_THREADS')),
        wall_s=wall,
        mean_row_total_sec=(float(np.mean([r['timing']['total_sec'] for r in ordered
                                           if r.get('timing') and 'total_sec' in r['timing']]))
                            if any(r.get('timing') and 'total_sec' in r['timing'] for r in ordered) else None),
        note='Phase-1 GT-free scoring/selections; whitelist inference manifest only; saved before any GT load'),
        rows=ordered)
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(payload, open(tmp, 'w'), allow_nan=False); os.replace(tmp, outp)
    print('DONE selection saved', outp, 'n', len(ordered), 'errors', n_err,
          'complete', official, 'wall %.1fs' % wall)


if __name__ == '__main__':
    main()
