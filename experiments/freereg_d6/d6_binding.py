"""GT-free provenance/binding validation for R1 D6 selections."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from experiments.freereg_rgbdv2.rgbdv2_common import sha256_file, pose_sha256
from experiments.freereg_rgbdv2.rgbdv2_binding import _stream_ts
from experiments.freereg_coarsepose.eval_agreement_v2 import valid_T
from experiments.freereg_d1d.d1d_multievidence_selector import build_fixed_budget_bank
from experiments.freereg_d6.d6_sourceview import D6_CONSTANTS, D6_FORMULA_VERSION, D6_METHODS


def validate_d6_selection_binding(sel_doc, bundle, manifest_sha, require_complete=True,
                                  expected_ids=None):
    if not isinstance(sel_doc, dict) or not isinstance(sel_doc.get('rows'), list):
        raise ValueError('D6 selection missing rows')
    meta = sel_doc.get('meta') or {}
    if meta.get('scheme') != 'd6_r1':
        raise ValueError('selection scheme must be d6_r1')
    if meta.get('formula_version') != D6_FORMULA_VERSION:
        raise ValueError('D6 formula version mismatch')
    if meta.get('d6_constants') != D6_CONSTANTS:
        raise ValueError('D6 constants mismatch')
    if meta.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('D6 selection manifest digest mismatch')
    if meta.get('proposal_file_sha256') != bundle['digests']:
        raise ValueError('D6 selection proposal digest mismatch')
    if set(meta.get('proposal_files') or {}) != set(bundle['digests']):
        raise ValueError('D6 proposal_files keys mismatch digests')
    for k in ('da3_meta_sha256', 'base', 'target_inputs_sha256'):
        if meta.get(k) != bundle[k]:
            raise ValueError(f'D6 selection {k} binding mismatch')
    if int(meta.get('n_manifest', -1)) != 231:
        raise ValueError('D6 selection n_manifest must be 231')
    if require_complete:
        if meta.get('complete') is not True or bool(meta.get('subset')) is not False:
            raise ValueError('D6 selection not complete official output')
        if int(meta.get('n', -1)) != 231:
            raise ValueError('D6 selection n must be 231')
    rows = sel_doc['rows']
    if len(rows) != int(meta.get('n', -1)):
        raise ValueError('D6 selection meta n mismatch rows')
    by_id = {}
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get('pair_id'), str):
            raise ValueError('malformed D6 selection row')
        pid = r['pair_id']
        if pid in by_id:
            raise ValueError(f'duplicate D6 selection row {pid}')
        by_id[pid] = r
    if expected_ids is not None:
        if require_complete:
            if set(by_id) != set(expected_ids):
                raise ValueError('D6 selection pair set mismatch')
        elif not set(by_id).issubset(set(expected_ids)):
            raise ValueError('D6 selection unknown pair ids')
    if set(by_id) - set(bundle['Ts']):
        raise ValueError('D6 selection pair missing from proposal bundle')
    for pid, r in by_id.items():
        if r.get('error') is not None:
            raise ValueError(f'D6 selection row error {pid}')
        exp_specs = bundle['specs'][pid]
        if r.get('specs') != [[s, int(rank)] for s, rank in exp_specs]:
            raise ValueError(f'D6 specs mismatch {pid}')
        if r.get('candidate_ids') != bundle['candidate_ids'][pid]:
            raise ValueError(f'D6 candidate_ids mismatch {pid}')
        if r.get('candidate_pose_sha256') != bundle['candidate_pose_sha256'][pid]:
            raise ValueError(f'D6 candidate pose hash mismatch {pid}')
        Ts = bundle['Ts'][pid]
        if int(r.get('n_pool_raw', -1)) != len(Ts):
            raise ValueError(f'D6 n_pool_raw mismatch {pid}')
        st = _stream_ts(Ts, exp_specs)
        exp_bank = build_fixed_budget_bank(st['anchor'], st['d4'], st['sp_raw'])
        exp_idx = [int(i) for i in exp_bank['bank_pool_indices']]
        cur = r.get('current_bank14')
        if not isinstance(cur, dict):
            raise ValueError(f'D6 missing bank metadata {pid}')
        if [int(i) for i in cur.get('retained_indices', [])] != exp_idx:
            raise ValueError(f'D6 bank indices drift {pid}')
        if r.get('bank_indices') is not None and [int(i) for i in r['bank_indices']] != exp_idx:
            raise ValueError(f'D6 bank_indices drift {pid}')
        for k in ('roles', 'sources', 'ranks'):
            want = list(exp_bank[k])
            got = cur.get(k)
            if k == 'ranks':
                want = [int(x) for x in want]
                got = [int(x) for x in got] if isinstance(got, list) else got
            if got != want:
                raise ValueError(f'D6 bank {k} drift {pid}')
        if bool(cur.get('underfill')) != bool(exp_bank['underfill']):
            raise ValueError(f'D6 bank underfill drift {pid}')
        if cur.get('duplicate_skipped') != exp_bank['duplicate_skipped']:
            raise ValueError(f'D6 bank duplicate map drift {pid}')
        if exp_idx[0] != 0:
            raise ValueError('D6 bank must start with anchor')
        scores = r.get('scores')
        if not isinstance(scores, dict):
            raise ValueError(f'D6 missing scores {pid}')
        for mname, vals in scores.items():
            if mname not in D6_METHODS:
                raise ValueError(f'unknown D6 method score {mname} {pid}')
            if not isinstance(vals, list) or len(vals) != len(exp_idx):
                raise ValueError(f'D6 score list length mismatch {mname} {pid}')
            arr = np.asarray(vals, dtype=np.float64)
            if arr.ndim != 1 or arr.shape != (len(exp_idx),):
                raise ValueError(f'D6 score not 1-D vector {mname} {pid}')
            if not np.isfinite(arr).all():
                raise ValueError(f'D6 nonfinite score {mname} {pid}')
            if mname != 'fsv_full_fill_control' and (arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6):
                raise ValueError(f'D6 score out of [0,1] range {mname} {pid}: {arr.min()},{arr.max()}')
        selected = r.get('selected')
        if not isinstance(selected, dict):
            raise ValueError(f'D6 missing selected {pid}')
        for mname, item in selected.items():
            if mname not in D6_METHODS:
                raise ValueError(f'unknown D6 method {mname} {pid}')
            if not isinstance(item, dict):
                raise ValueError(f'malformed D6 selected item {mname} {pid}')
            if mname not in scores:
                raise ValueError(f'D6 selected method lacks scores {mname} {pid}')
            arr = np.asarray(scores[mname], dtype=np.float64)
            exp_pos = int(np.argmax(arr))
            if int(item.get('bank_pos', -1)) != exp_pos:
                raise ValueError(f'D6 argmax mismatch {mname} {pid}')
            j = exp_idx[exp_pos]
            if int(item.get('pool_index', -1)) != j:
                raise ValueError(f'D6 selected pool_index mismatch {mname} {pid}')
            if item.get('source') != exp_specs[j][0] or int(item.get('rank', -1)) != int(exp_specs[j][1]):
                raise ValueError(f'D6 selected source/rank mismatch {mname} {pid}')
            if not np.isfinite(float(item.get('score'))) or abs(float(item['score']) - float(arr[exp_pos])) > 1e-9:
                raise ValueError(f'D6 selected score mismatch {mname} {pid}')
            if item.get('pose_sha256') != bundle['candidate_pose_sha256'][pid][j]:
                raise ValueError(f'D6 selected pose_sha256 mismatch {mname} {pid}')
            T = item.get('T')
            if T is None:
                continue
            T = np.asarray(T, dtype=np.float64)
            if not valid_T(T):
                raise ValueError(f'D6 invalid selected pose {mname} {pid}')
            if pose_sha256(T) != bundle['candidate_pose_sha256'][pid][j] or not np.array_equal(T, Ts[j]):
                raise ValueError(f'D6 selected pose mismatch {mname} {pid}')
        # component consistency for primary and component-derived ablations
        comp = r.get('components')
        need_comp = any(m in scores for m in ('d6_primary', 'd6_point_only', 'd6_edge_only'))
        if need_comp:
            if not isinstance(comp, dict) or 'S_vis' not in comp or 'S_edge' not in comp:
                raise ValueError(f'D6 missing primary components {pid}')
            vs = np.asarray(comp['S_vis'], dtype=np.float64)
            es = np.asarray(comp['S_edge'], dtype=np.float64)
            if vs.ndim != 1 or es.ndim != 1 or vs.shape != (len(exp_idx),) or es.shape != (len(exp_idx),) \
                    or not np.isfinite(vs).all() or not np.isfinite(es).all():
                raise ValueError(f'D6 bad primary components {pid}')
            if vs.min() < -1e-6 or vs.max() > 1.0 + 1e-6 or es.min() < -1e-6 or es.max() > 1.0 + 1e-6:
                raise ValueError(f'D6 components out of [0,1] {pid}')
            if 'd6_primary' in scores:
                sc = np.asarray(scores['d6_primary'], dtype=np.float64)
                if np.max(np.abs(sc - 0.5 * (vs + es))) > 1e-9:
                    raise ValueError(f'D6 primary score != 0.5*(S_vis+S_edge) {pid}')
            if 'd6_point_only' in scores:
                sc = np.asarray(scores['d6_point_only'], dtype=np.float64)
                if np.max(np.abs(sc - vs)) > 1e-9:
                    raise ValueError(f'D6 point_only score != S_vis {pid}')
            if 'd6_edge_only' in scores:
                sc = np.asarray(scores['d6_edge_only'], dtype=np.float64)
                if np.max(np.abs(sc - es)) > 1e-9:
                    raise ValueError(f'D6 edge_only score != S_edge {pid}')
    return by_id, bundle['Ts']
