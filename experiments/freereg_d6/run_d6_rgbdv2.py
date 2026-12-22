"""Phase-1 GT-free R1 D6 evaluation on RGBDScenesV2 test frozen B14 bank.

Uses only whitelist inference manifest and frozen anchor/D4/SP_raw proposals
(verified via binding). Builds frozen B14 bank (same as R0 default), computes
D6 primary + pre-registered ablations + frozen FixedSourceView full control on
the same bank, and saves selections/components bound by digests before GT.
No training; no GT/sensor depth; no hard threshold; no pool expansion.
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
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_inference_manifest, get_K, paths, BASE, INFERENCE_MANIFEST, sha256_file, pose_sha256,
)
from experiments.freereg_rgbdv2.rgbdv2_binding import load_proposal_bundle, _stream_ts
from experiments.freereg_rgbdv2.rgbdv2_provenance import (
    verify_da3_provenance, verify_src_caches_for_rows, verify_tgt_caches_for_rows,
    target_inputs_sha256,
)
from experiments.freereg_swapview.structure_representations import build_representation_inputs
from experiments.freereg_d1d.d1d_multievidence_selector import build_fixed_budget_bank
from experiments.freereg_d6.d6_sourceview import (
    D6SourceViewObjective, D6_CONSTANTS, D6_FORMULA_VERSION, D6_METHODS,
)

_G = {}


def _init(base, rows):
    _G['base'] = Path(base); _G['rows'] = rows


def _sel(method, score_arr, Ts_bank, bank_idx, specs, cand_pose_sha):
    arr = np.asarray(score_arr, dtype=np.float64)
    pos = int(np.argmax(arr))  # first tie -> anchor first (bank_idx[0]==0)
    j = int(bank_idx[pos])
    T = np.asarray(Ts_bank[pos], dtype=np.float64)
    return dict(bank_pos=pos, pool_index=j, T=T.tolist(),
                pose_sha256=pose_sha256(T), source=specs[j][0],
                rank=int(specs[j][1]), score=float(arr[pos]))


def _one(task):
    pid, row, Ts_bank, bank_idx, specs, cand_ids, cand_sha, n_pool_raw, bank_meta = task
    t0 = time.perf_counter()
    try:
        base = _G['base']
        K = get_K(row); pp = paths(row, base=base)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        t_fields = time.perf_counter()
        obj_fill, data_fill = build_representation_inputs(
            Ds, Q, K, H, W, source_rep='dense_source_grid', target_rep='filled_target_field')
        fsrc = data_fill['proxy_source']
        fields_fill = dict(E_s=fsrc['E_s'], N_s=fsrc['N_s'], D_s_coarse=fsrc['D_s_coarse'],
                           vc_s=fsrc['vc_s'], X_t=data_fill['X_t'], N_t=data_fill['N_t'],
                           w_t=data_fill['w_t'])
        d6_fill = D6SourceViewObjective(fields_fill, K, H, W, stride=4)
        t_build_fill = time.perf_counter()
        prim = d6_fill.score_components(Ts_bank)
        t_primary = time.perf_counter()
        no_occ = d6_fill.score_components(Ts_bank, no_occ=True)['score']
        no_normal = d6_fill.score_components(Ts_bank, no_normal=True)['score']
        no_depth = d6_fill.score_components(Ts_bank, no_depth=True)['score']
        point = prim['S_vis']; edge = prim['S_edge']
        t_fill_abl = time.perf_counter()
        fsv_control = np.asarray(obj_fill.score_components(Ts_bank)['score'], dtype=np.float64)
        t_control = time.perf_counter()
        obj_raw, data_raw = build_representation_inputs(
            Ds, Q, K, H, W, source_rep='dense_source_grid', target_rep='raw_target_field')
        fsrc_r = data_raw['proxy_source']
        fields_raw = dict(E_s=fsrc_r['E_s'], N_s=fsrc_r['N_s'], D_s_coarse=fsrc_r['D_s_coarse'],
                          vc_s=fsrc_r['vc_s'], X_t=data_raw['X_t'], N_t=data_raw['N_t'],
                          w_t=data_raw['w_t'])
        d6_raw = D6SourceViewObjective(fields_raw, K, H, W, stride=4).score_components(Ts_bank)['score']
        t_raw = time.perf_counter()
        score_map = {
            'd6_primary': prim['score'], 'd6_raw': d6_raw, 'd6_no_occ': no_occ,
            'd6_no_normal': no_normal, 'd6_no_depth': no_depth,
            'd6_point_only': point, 'd6_edge_only': edge,
            'fsv_full_fill_control': fsv_control,
        }
        selected = {m: _sel('', score_map[m], Ts_bank, bank_idx, specs, cand_sha) for m in D6_METHODS}
        t_end = time.perf_counter()
        timing = dict(fields_fill_sec=t_build_fill - t_fields,
                      primary_sec=t_primary - t_build_fill,
                      filled_ablations_sec=t_fill_abl - t_primary,
                      control_sec=t_control - t_fill_abl,
                      raw_sec=t_raw - t_control, total_sec=t_end - t0)
        return dict(pair_id=pid, scene=row.get('scene'), error=None,
                    specs=[[str(s), int(r)] for s, r in specs],
                    candidate_ids=cand_ids, candidate_pose_sha256=cand_sha,
                    n_pool_raw=int(n_pool_raw), bank_indices=[int(i) for i in bank_idx],
                    current_bank14=bank_meta,
                    scores={m: [float(x) for x in np.asarray(score_map[m]).reshape(-1)] for m in D6_METHODS},
                    components=dict(S_vis=[float(x) for x in prim['S_vis']],
                                    S_edge=[float(x) for x in prim['S_edge']]),
                    selected=selected, timing=timing)
    except Exception:
        return dict(pair_id=pid, scene=row.get('scene'), error=traceback.format_exc(), timing={})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(INFERENCE_MANIFEST))
    ap.add_argument('--base', default=str(BASE))
    ap.add_argument('--anchor', required=True)
    ap.add_argument('--d4', required=True)
    ap.add_argument('--sp-raw', required=True)
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_d6/rgbdv2_d6_selection_r1.json'))
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--smoke-subset', action='store_true')
    a = ap.parse_args()
    if a.jobs <= 0 or a.limit < 0:
        raise SystemExit('jobs must be >0 and limit must be >=0')
    if a.limit and not a.smoke_subset:
        raise SystemExit('--limit requires explicit --smoke-subset')
    if a.smoke_subset and not a.limit:
        raise SystemExit('--smoke-subset requires --limit > 0')
    rows_all = load_inference_manifest(a.manifest)
    ids_all = [r['pair_id'] for r in rows_all]
    manifest_sha = sha256_file(a.manifest)
    prov_map, da3_sha = verify_da3_provenance(rows_all)
    base_res = Path(a.base).resolve()
    verify_src_caches_for_rows(rows_all, prov_map, base=a.base)
    verify_tgt_caches_for_rows(rows_all, base=a.base)
    target_sha = target_inputs_sha256(rows_all)
    rows = rows_all[:a.limit] if a.limit else rows_all
    ids = [r['pair_id'] for r in rows]
    # validate frozen proposals on full inference manifest, then subset tasks for explicit smoke
    bundle = load_proposal_bundle(a.anchor, a.d4, {'sp_raw': a.sp_raw},
                                  expected_ids=set(ids_all), require_complete=True,
                                  manifest_sha=manifest_sha,
                                  expected_da3_meta_sha256=da3_sha,
                                  expected_base=str(base_res),
                                  expected_target_inputs_sha256=target_sha)
    for label in bundle['labels']:
        if set(bundle['maps'][label]) != set(ids_all):
            raise ValueError(f'proposal {label} does not cover inference manifest')
    row_by_id = {r['pair_id']: r for r in rows}
    tasks = []
    for pid in ids:
        Ts_all = bundle['Ts'][pid]; specs = bundle['specs'][pid]
        st = _stream_ts(Ts_all, specs)
        bank = build_fixed_budget_bank(st['anchor'], st['d4'], st['sp_raw'])
        idxs = [int(i) for i in bank['bank_pool_indices']]
        if idxs[0] != 0:
            raise ValueError('B14 bank must start with anchor')
        Ts_bank = [Ts_all[i] for i in idxs]
        bank_meta = dict(retained_indices=idxs, roles=list(bank['roles']),
                         sources=list(bank['sources']), ranks=[int(x) for x in bank['ranks']],
                         underfill=bool(bank['underfill']),
                         duplicate_skipped=bank['duplicate_skipped'])
        tasks.append((pid, row_by_id[pid], Ts_bank, idxs, specs,
                      bundle['candidate_ids'][pid], bundle['candidate_pose_sha256'][pid],
                      len(Ts_all), bank_meta))
    t0 = time.time(); out_rows = {}
    with mp.get_context('spawn').Pool(max(1, min(a.jobs, len(tasks))), initializer=_init,
                                     initargs=(a.base, row_by_id)) as pool:
        for rec in pool.imap_unordered(_one, tasks, chunksize=1):
            out_rows[rec['pair_id']] = rec
            if len(out_rows) % 10 == 0 or len(out_rows) == len(tasks) or rec.get('error'):
                print(len(out_rows), '/', len(tasks), rec['pair_id'], 'err', rec.get('error') is not None,
                      flush=True)
    ordered = [out_rows[p] for p in ids]
    n_err = sum(r.get('error') is not None for r in ordered)
    wall = float(time.time() - t0)
    official = (not a.smoke_subset) and len(ordered) == len(rows_all) and n_err == 0
    payload = dict(meta=dict(
        protocol='RGBDV2-R1-D6-20261222', scheme='d6_r1', dataset='rgbdv2',
        formula_version=D6_FORMULA_VERSION, d6_constants=D6_CONSTANTS,
        methods=list(D6_METHODS), n=len(ordered), n_manifest=len(rows_all),
        subset=bool(a.smoke_subset or len(ordered) != len(rows_all)),
        complete=bool(official), n_errors=int(n_err),
        manifest=str(Path(a.manifest).resolve()), inference_manifest_sha256=manifest_sha,
        da3_meta_sha256=da3_sha, base=str(base_res), target_inputs_sha256=target_sha,
        proposal_files={k: str(bundle['paths'][k]) for k in bundle['paths']},
        proposal_file_sha256=bundle['digests'],
        jobs=int(min(a.jobs, len(tasks))), cpu_count=os.cpu_count(),
        platform=platform.platform(),
        env=dict(OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),
                 OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
                 MKL_NUM_THREADS=os.environ.get('MKL_NUM_THREADS')),
        wall_s=wall,
        mean_row_total_sec=(float(np.mean([r['timing']['total_sec'] for r in ordered
                                           if r.get('timing') and 'total_sec' in r['timing']]))
                            if any(r.get('timing') and 'total_sec' in r['timing'] for r in ordered) else None),
        mean_timing={k: (float(np.mean([r['timing'][k] for r in ordered
                                        if r.get('timing') and k in r['timing']]))
                         if any(r.get('timing') and k in r['timing'] for r in ordered) else None)
                     for k in ('fields_fill_sec', 'primary_sec', 'filled_ablations_sec',
                               'control_sec', 'raw_sec', 'total_sec')},
        note='Phase-1 GT-free D6 scores/selections on frozen B14; inference manifest only; saved before GT; wall/timing cover all methods/ablations, not primary-only FPS'),
        rows=ordered)
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(payload, open(tmp, 'w'), allow_nan=False); os.replace(tmp, outp)
    print('DONE D6 selection saved', outp, 'n', len(ordered), 'errors', n_err,
          'complete', official, 'wall %.1fs' % wall)


if __name__ == '__main__':
    main()
