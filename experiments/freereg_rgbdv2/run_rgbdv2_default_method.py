"""Actual wall-time run of the frozen default StructBank-MEV method only.

Uses only inference manifest + anchor/D4/SP_raw proposals, scores frozen B14
candidates (anchor+D4+SP_raw interleaved <=13 slots) with the five evidence
channels and M_raw5, records real wall time and per-pair timing, and verifies
selected poses match the full R0 selection's `default` entries (GT-free).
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
    load_inference_manifest, get_K, paths, BASE, INFERENCE_MANIFEST, sha256_file, pose_sha256,
)
from experiments.freereg_rgbdv2.rgbdv2_binding import (
    load_proposal_bundle, validate_selection_binding, R0_FORMULAS, COMP_KEYS,
)
from experiments.freereg_rgbdv2.rgbdv2_provenance import (
    verify_da3_provenance, verify_src_caches_for_rows, verify_tgt_caches_for_rows,
    target_inputs_sha256,
)
from experiments.freereg_swapview.anchor_d5_selector import (
    make_d5_objectives, candidate_rotvec_translation, D5_SG, D5_ST, D5_SEARCH_WEIGHT,
)
from experiments.freereg_swapview.d1a_rotation_selector import load_rotation_normals, rotation_evidence_scores
from experiments.freereg_d1d.d1d_multievidence_selector import (
    load_nn_sample, _nn_scores_with_tree, build_fixed_budget_bank,
)
from experiments.freereg_swapview.structure_representations import build_representation_inputs
from experiments.freereg_multirep.multirep_diag import formula_score

_G = {}


def _init(base, rows, Ts, specs):
    _G['base'] = Path(base); _G['rows'] = rows; _G['Ts'] = Ts; _G['specs'] = specs


def _one(pid):
    t_all = time.perf_counter()
    try:
        row = _G['rows'][pid]; base = _G['base']
        K = get_K(row); pp = paths(row, base=base)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        Ts_all = _G['Ts'][pid]; specs_all = _G['specs'][pid]
        # frozen B14 bank from anchor + D4 + SP_raw prefix
        d4_idx = [i for i, (s, _) in enumerate(specs_all) if s == 'd4']
        sp_idx = [i for i, (s, _) in enumerate(specs_all) if s == 'sp_raw']
        bank = build_fixed_budget_bank(Ts_all[0], [Ts_all[i] for i in d4_idx],
                                       [Ts_all[i] for i in sp_idx])
        bank_global = [int(i) for i in bank['bank_pool_indices']]
        Ts = [np.asarray(Ts_all[i], float) for i in bank_global]
        obj_search, obj_sel = make_d5_objectives('7scenes', row, base=base)
        X = candidate_rotvec_translation(Ts)
        d5 = (np.asarray(obj_sel.score_batch(X, sg=D5_SG, st=D5_ST), float).reshape(-1)
              + float(D5_SEARCH_WEIGHT) * np.asarray(obj_search.score_batch(X, sg=D5_SG, st=D5_ST), float).reshape(-1))
        normals = load_rotation_normals('7scenes', row, base=base)
        rot = np.asarray(rotation_evidence_scores(Ts, normals['ns'], normals['ws'], normals['nt'], normals['wt']), float).reshape(-1)
        nsamp = load_nn_sample('7scenes', row, base=base)
        tree = cKDTree(nsamp['Qt'])
        nn = np.asarray(_nn_scores_with_tree(Ts, nsamp, tree), float).reshape(-1)
        obj_raw, _ = build_representation_inputs(Ds, Q, K, H, W, source_rep='dense_source_grid',
                                                 target_rep='raw_target_field')
        c_raw = obj_raw.score_components(Ts)
        rec = dict(d5=[float(x) for x in d5], rot=[float(x) for x in rot],
                   nn=[float(x) for x in nn],
                   raw={k: [float(x) for x in np.asarray(c_raw[k], float).reshape(-1)] for k in COMP_KEYS})
        idxs = list(range(len(Ts)))
        sc = formula_score(rec_dict_with_fill(rec), idxs, 'M_raw5')
        local = int(np.argmax(sc)); j = int(bank_global[local])
        return dict(pair_id=pid, scene=row['scene'], error=None,
                    pool_index=j, source=specs_all[j][0], rank=int(specs_all[j][1]),
                    T=np.asarray(Ts_all[j], float).tolist(),
                    pose_sha256=pose_sha256(Ts_all[j]),
                    n_bank=len(Ts), timing=dict(total_sec=time.perf_counter() - t_all))
    except Exception:
        return dict(pair_id=pid, scene=_G['rows'].get(pid, {}).get('scene'),
                    error=traceback.format_exc(), timing={})


def rec_dict_with_fill(rec):
    # formula_score M_raw5 only reads rec['raw'] and rec['d5/rot/nn']; fill required by function schema
    out = dict(rec)
    out['fill'] = {k: [0.0] * len(rec['d5']) for k in COMP_KEYS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(INFERENCE_MANIFEST))
    ap.add_argument('--base', default=str(BASE))
    ap.add_argument('--anchor', required=True)
    ap.add_argument('--d4', required=True)
    ap.add_argument('--sp-raw', required=True)
    ap.add_argument('--selection', required=True, help='full R0 selection to verify default match')
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_rgbdv2/rgbdv2_default_method_r0.json'))
    ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args()
    rows_all = load_inference_manifest(a.manifest)
    ids = [r['pair_id'] for r in rows_all]
    manifest_sha = sha256_file(a.manifest)
    prov_map, da3_meta_sha = verify_da3_provenance(rows_all)
    base_res = str(Path(a.base).resolve())
    verify_src_caches_for_rows(rows_all, prov_map, base=a.base)
    verify_tgt_caches_for_rows(rows_all, base=a.base)
    target_sha = target_inputs_sha256(rows_all)
    bundle = load_proposal_bundle(a.anchor, a.d4, {'sp_raw': a.sp_raw}, expected_ids=set(ids),
                                  require_complete=True, manifest_sha=manifest_sha,
                                  expected_da3_meta_sha256=da3_meta_sha, expected_base=base_res,
                                  expected_target_inputs_sha256=target_sha)
    for label in bundle['labels']:
        if set(bundle['maps'][label]) != set(ids):
            raise ValueError(f'proposal {label} does not cover inference manifest')
    rows = {r['pair_id']: r for r in rows_all}
    Ts = {p: [np.asarray(T, float) for T in bundle['Ts'][p]] for p in ids}
    specs = {p: bundle['specs'][p] for p in ids}
    t0 = time.time(); out_rows = {}
    with mp.get_context('spawn').Pool(max(1, min(a.jobs, len(ids))), initializer=_init,
                                     initargs=(a.base, rows, Ts, specs)) as pool:
        for rec in pool.imap_unordered(_one, ids, chunksize=1):
            out_rows[rec['pair_id']] = rec
            if len(out_rows) % 20 == 0 or len(out_rows) == len(ids) or rec.get('error'):
                print(len(out_rows), '/', len(ids), rec['pair_id'], 'err', rec.get('error') is not None, flush=True)
    ordered = [out_rows[p] for p in ids]
    n_err = sum(r.get('error') is not None for r in ordered)
    wall = float(time.time() - t0)
    payload = dict(meta=dict(
        protocol='RGBDV2-DEFAULT-ONLY-20261221', dataset='rgbdv2', n=len(ordered),
        n_manifest=len(ids), subset=False, complete=bool(len(ordered) == len(ids) and n_err == 0),
        n_errors=int(n_err), inference_manifest_sha256=manifest_sha,
        da3_meta_sha256=da3_meta_sha, base=base_res, target_inputs_sha256=target_sha,
        manifest=str(Path(a.manifest).resolve()),
        proposal_files={k: str(bundle['paths'][k]) for k in bundle['paths']},
        proposal_file_sha256=bundle['digests'],
        jobs=int(min(a.jobs, len(ids))), cpu_count=os.cpu_count(),
        platform=platform.platform(),
        env=dict(OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),
                 OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
                 MKL_NUM_THREADS=os.environ.get('MKL_NUM_THREADS')),
        wall_s=wall,
        mean_row_total_sec=(float(np.mean([r['timing']['total_sec'] for r in ordered
                                           if r.get('timing') and 'total_sec' in r['timing']]))
                            if any(r.get('timing') and 'total_sec' in r['timing'] for r in ordered) else None),
        note='actual separate default-method run (B14 only, anchor+D4+SP_raw); no GT read'),
        rows=ordered)
    # verify full selection binding and exact default pose match BEFORE writing final artifact
    sel_doc = json.load(open(a.selection))
    sel_meta = sel_doc.get('meta') or {}
    if sel_meta.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('selection manifest digest mismatch default verification')
    pfiles = sel_meta.get('proposal_files') or {}
    full_digests = sel_meta.get('proposal_file_sha256') or {}
    for k in ('anchor', 'd4', 'sp_raw'):
        if full_digests.get(k) != bundle['digests'].get(k):
            raise ValueError(f'default proposal {k} digest differs from full selection')
    sp_paths = {k: (str(Path(pfiles[k])) if pfiles.get(k) else None) for k in ('sp_raw', 'sp_filled', 'sp_point')}
    full_bundle = load_proposal_bundle(pfiles['anchor'], pfiles['d4'], sp_paths,
                                       expected_ids=set(ids), require_complete=True,
                                       manifest_sha=manifest_sha,
                                       expected_da3_meta_sha256=da3_meta_sha,
                                       expected_base=base_res,
                                       expected_target_inputs_sha256=target_sha)
    full_rows, _ = validate_selection_binding(sel_doc, full_bundle, manifest_sha,
                                              require_complete=True, expected_ids=set(ids))
    mism = 0
    for pid in ids:
        dm = (full_rows[pid].get('methods') or {}).get('default')
        r = out_rows[pid]
        if r.get('error') is not None or not isinstance(dm, dict) or dm.get('T') is None:
            mism += 1; continue
        if int(dm['pool_index']) != int(r['pool_index']) or pose_sha256(np.asarray(dm['T'], float)) != r['pose_sha256']:
            mism += 1
    if mism or n_err:
        raise ValueError(f'default-only run mismatches full selection in {mism}/{len(ids)} pairs (n_err={n_err})')
    payload['meta']['default_match_full_selection'] = True
    payload['meta']['default_match_mismatches'] = 0
    payload['meta']['verified_selection_sha256'] = sha256_file(a.selection)
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(payload, open(tmp, 'w'), allow_nan=False); os.replace(tmp, outp)
    print('DONE default-only n=%d err=%d complete=%s wall=%.1fs' % (len(ordered), n_err, payload['meta']['complete'], wall))
    print('verified default match full selection 231/231')


if __name__ == '__main__':
    main()
