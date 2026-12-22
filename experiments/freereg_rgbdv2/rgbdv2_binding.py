"""Strict provenance/binding validation for RGBD-v2 R0 proposals and selections.

All checks are GT-free (operate only on inference artifacts). Phase-1 selection
and Phase-2 evaluator/diagnosis both validate:
- proposal file contracts (complete flag, solve params, SP per-row meta,
  representation/proxy/RNG/rotation/translation/control, SE3 candidates/ranks);
- selection meta digests + ordered candidate IDs + pose hashes;
- frozen candidate sets (dedup, B14 fixed-budget bank, rr4 bank) rebuilt from
  the same frozen functions;
- method identity by replaying frozen selection/D5 rules from saved channels.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
from experiments.freereg_rgbdv2.rgbdv2_common import sha256_file, pose_sha256
from experiments.freereg_coarsepose.eval_agreement_v2 import valid_T
from experiments.freereg_d1d.d1d_multievidence_selector import build_fixed_budget_bank
from experiments.freereg_multirep.multirep_diag import (
    pose_dedup_lists, build_roundrobin_bank, select_candidate,
)

R0_FORMULAS = ('M_raw5', 'M_fill5', 'M_dual_avg', 'M_dual',
               'M_raw5_geomx2', 'M_raw_nd', 'M_fill_nd')
R0_SETS = ('current_bank14', 'bank_b14_rr4', 'pool_unique')
EXPECTED_SP_REPS = {
    'sp_raw': ('dense_source_grid', 'raw_target_field'),
    'sp_filled': ('dense_source_grid', 'filled_target_field'),
    'sp_point': ('point_cache_2500', 'raw_target_field'),
}
EXPECTED_METHODS = ('anchor', 'd5_current', 'd5_pool', 'default') + tuple(
    f'{s}::{f}' for s in R0_SETS for f in R0_FORMULAS)
PROPOSAL_LABELS = ('anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point')
SP_ALG_VERSION = 'structural_prior_v2_representation_split_20261219'
SP_SYSTEM_VERSION = 'structure_representations_v2'
CHANNEL_KEYS = ('d5', 'rot', 'nn')
COMP_KEYS = ('normal_dot', 'edge_cd', 'support_edge', 'support_depth', 'support_normal')


def _load_json(path):
    return json.load(open(path))


def _rows_map(rows, label, expected_ids, require_complete):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'{label}: missing rows')
    out = {}
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get('pair_id'), str):
            raise ValueError(f'{label}: malformed row')
        pid = r['pair_id']
        if pid in out:
            raise ValueError(f'{label}: duplicate pair_id {pid}')
        if r.get('error') is not None:
            raise ValueError(f'{label}: row error for {pid}: {str(r.get("error"))[:200]}')
        out[pid] = r
    if require_complete and expected_ids is not None:
        if set(out) != set(expected_ids):
            raise ValueError(f'{label}: pair set mismatch missing={len(set(expected_ids)-set(out))} extra={len(set(out)-set(expected_ids))}')
    else:
        if expected_ids is not None and not set(out).issubset(set(expected_ids)):
            raise ValueError(f'{label}: unknown pair ids')
    return out


def _check_candidate_T(c, label, pid, i):
    if not isinstance(c, dict) or 'T' not in c:
        raise ValueError(f'{label}: missing candidate T {pid}[{i}]')
    if 'rank' in c and int(c['rank']) != int(i):
        raise ValueError(f'{label}: non-sequential candidate rank {pid}[{i}]')
    T = np.asarray(c['T'], dtype=np.float64)
    if not valid_T(T):
        raise ValueError(f'{label}: invalid candidate SE3 {pid}[{i}]')


def _check_sp_row_meta(rm, k, pid, src_rep, tgt_rep):
    if not isinstance(rm, dict):
        raise ValueError(f'{k}: missing per-row meta {pid}')
    expected_input = f'representation_split:{src_rep}+{tgt_rep}'
    checks = {
        'algorithm_version': SP_ALG_VERSION,
        'input_mode': expected_input,
        'representation_system': SP_SYSTEM_VERSION,
        'source_representation': src_rep,
        'proposal_source_representation': src_rep,
        'target_representation': tgt_rep,
        'proxy_source_representation': src_rep,
        'source_proxy_contract': 'representation',
        'rng_mode': 'independent',
        'rotation_opt': True,
        'translation_prior': 'corr',
        'control': 'none',
    }
    for key, want in checks.items():
        if rm.get(key) != want:
            raise ValueError(f'{k}: per-row meta mismatch {pid} {key}={rm.get(key)!r} != {want!r}')


def load_proposal_bundle(anchor_path, d4_path, sp_paths, expected_ids=None,
                         require_complete=True, manifest_sha=None,
                         expected_da3_meta_sha256=None, expected_base=None,
                         expected_target_inputs_sha256=None):
    """Validate proposals and return ordered candidate Ts/specs + file digests."""
    paths = dict(anchor=Path(anchor_path).resolve(), d4=Path(d4_path).resolve())
    for k in ('sp_raw', 'sp_filled', 'sp_point'):
        if sp_paths.get(k):
            paths[k] = Path(sp_paths[k]).resolve()
    if 'sp_raw' not in paths:
        raise ValueError('sp_raw proposal path required')
    digests = {k: sha256_file(p) for k, p in paths.items()}
    docs = {}; maps = {}

    # anchor
    doc = _load_json(paths['anchor']); docs['anchor'] = doc
    if require_complete and doc.get('complete') is not True:
        raise ValueError('anchor file not complete')
    if doc.get('config') != 'TF_GLOBAL':
        raise ValueError('anchor config must be TF_GLOBAL')
    sc = doc.get('solve_config') or {}
    if sc.get('seeds') != [0, 1] or int(sc.get('stage2_top', -1)) != 4:
        raise ValueError(f'anchor solve_config mismatch: {sc}')
    if doc.get('target_dir') != 'structural_cache/tgt_conf_adap_v2':
        raise ValueError('anchor target_dir mismatch')
    if doc.get('inference_manifest_sha256') is None:
        raise ValueError('anchor missing inference_manifest_sha256 binding')
    if manifest_sha is not None and doc.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('anchor manifest binding mismatch')
    ident = {}
    for k in ('da3_meta_sha256', 'base', 'target_inputs_sha256'):
        v = doc.get(k)
        if not isinstance(v, str) or not v:
            raise ValueError(f'anchor missing provenance {k}')
        ident[k] = v
    anchor_map = _rows_map(doc.get('records'), 'anchor', expected_ids, require_complete)
    for pid, r in anchor_map.items():
        T = np.asarray(r.get('T'), dtype=np.float64) if r.get('T') is not None else None
        if T is None or not valid_T(T):
            raise ValueError(f'anchor: invalid T {pid}')
    maps['anchor'] = anchor_map

    # d4
    doc = _load_json(paths['d4']); docs['d4'] = doc
    if require_complete and doc.get('complete') is not True:
        raise ValueError('d4 file not complete')
    if doc.get('seeds') != [0, 1] or int(doc.get('stage2_top', -1)) != 4 or int(doc.get('n_cand_top', -1)) != 20:
        raise ValueError('d4 contract mismatch')
    if doc.get('inference_manifest_sha256') is None:
        raise ValueError('d4 missing inference_manifest_sha256 binding')
    if manifest_sha is not None and doc.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('d4 manifest binding mismatch')
    for k in ('da3_meta_sha256', 'base', 'target_inputs_sha256'):
        v = doc.get(k)
        if not isinstance(v, str) or not v or v != ident[k]:
            raise ValueError(f'd4 provenance {k} mismatch/missing')
    d4_map = _rows_map(doc.get('rows'), 'd4', expected_ids, require_complete)
    for pid, r in d4_map.items():
        cs = r.get('candidates')
        if not isinstance(cs, list) or not cs:
            raise ValueError(f'd4: empty candidates {pid}')
        for i, c in enumerate(cs):
            _check_candidate_T(c, 'd4', pid, i)
    maps['d4'] = d4_map

    # SP representations
    for k in ('sp_raw', 'sp_filled', 'sp_point'):
        if k not in paths:
            continue
        doc = _load_json(paths[k]); docs[k] = doc
        meta = doc.get('meta') or {}
        if require_complete and meta.get('complete') is not True:
            raise ValueError(f'{k}: file not complete')
        if meta.get('dataset') != 'rgbdv2':
            raise ValueError(f'{k}: dataset mismatch')
        exp_s, exp_t = EXPECTED_SP_REPS[k]
        if meta.get('source_representation') != exp_s or meta.get('target_representation') != exp_t:
            raise ValueError(f'{k}: representation contract mismatch')
        if meta.get('source_proxy_contract') != 'representation' or meta.get('rng_mode') != 'independent':
            raise ValueError(f'{k}: proxy/rng contract mismatch')
        if meta.get('inference_manifest_sha256') is None:
            raise ValueError(f'{k}: missing inference_manifest_sha256 binding')
        if manifest_sha is not None and meta.get('inference_manifest_sha256') != manifest_sha:
            raise ValueError(f'{k}: manifest binding mismatch')
        for field in ('da3_meta_sha256', 'base', 'target_inputs_sha256'):
            v = meta.get(field)
            if not isinstance(v, str) or not v or v != ident[field]:
                raise ValueError(f'{k}: provenance {field} mismatch/missing')
        smap = _rows_map(doc.get('rows'), k, expected_ids, require_complete)
        for pid, r in smap.items():
            rm = r.get('meta')
            _check_sp_row_meta(rm, k, pid, exp_s, exp_t)
            cs = r.get('candidates')
            if not isinstance(cs, list) or not cs:
                raise ValueError(f'{k}: empty candidates {pid}')
            for i, c in enumerate(cs):
                _check_candidate_T(c, k, pid, i)
        maps[k] = smap

    # build ordered global pool per pair
    Ts = {}; specs = {}
    for pid in maps['anchor']:
        t_list = [np.asarray(maps['anchor'][pid]['T'], dtype=np.float64)]
        s_list = [['anchor', 0]]
        for k in ('d4', 'sp_raw', 'sp_filled', 'sp_point'):
            if k not in maps:
                continue
            cs = maps[k][pid]['candidates']
            for i, c in enumerate(cs):
                t_list.append(np.asarray(c['T'], dtype=np.float64))
                s_list.append([k, int(i)])
        Ts[pid] = t_list; specs[pid] = s_list
    if expected_da3_meta_sha256 is not None and ident['da3_meta_sha256'] != expected_da3_meta_sha256:
        raise ValueError('proposal da3_meta_sha256 does not match current verified DA3 meta')
    if expected_base is not None and ident['base'] != expected_base:
        raise ValueError('proposal base does not match current base')
    if expected_target_inputs_sha256 is not None and ident['target_inputs_sha256'] != expected_target_inputs_sha256:
        raise ValueError('proposal target_inputs_sha256 does not match current target inputs')
    return dict(paths=paths, digests=digests, docs=docs, maps=maps,
                da3_meta_sha256=ident['da3_meta_sha256'], base=ident['base'],
                target_inputs_sha256=ident['target_inputs_sha256'],
                Ts=Ts, specs=specs, labels=list(paths),
                candidate_ids={p: [f'{p}|{s}|r{r}' for s, r in specs[p]] for p in specs},
                candidate_pose_sha256={p: [pose_sha256(T) for T in Ts[p]] for p in Ts})


def _reconstruct_rec(channels, n, pid):
    if not isinstance(channels, dict):
        raise ValueError(f'selection missing channels {pid}')
    for k in CHANNEL_KEYS:
        v = channels.get(k)
        if not isinstance(v, list) or len(v) != n or not np.isfinite(np.asarray(v, float)).all():
            raise ValueError(f'channel {k} malformed {pid}')
    rec = {k: [float(x) for x in channels[k]] for k in CHANNEL_KEYS}
    for comp in ('raw', 'fill'):
        d = channels.get(comp)
        if not isinstance(d, dict):
            raise ValueError(f'channel {comp} malformed {pid}')
        rec[comp] = {}
        for ck in COMP_KEYS:
            v = d.get(ck)
            if not isinstance(v, list) or len(v) != n or not np.isfinite(np.asarray(v, float)).all():
                raise ValueError(f'channel {comp}.{ck} malformed {pid}')
            rec[comp][ck] = [float(x) for x in v]
    return rec


def _stream_ts(Ts, specs):
    def sel(src):
        return [i for i, (s, _) in enumerate(specs) if s == src]
    idx = {k: sel(k) for k in ('anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point')}
    if idx['anchor'] != [0]:
        raise ValueError('anchor must be index 0')
    # ordering contract: contiguous stream order
    order = [0] + idx['d4'] + idx['sp_raw'] + idx['sp_filled'] + idx['sp_point']
    if order != list(range(len(Ts))):
        raise ValueError('proposal stream ordering is not canonical')
    return dict(anchor=Ts[0], d4=[Ts[i] for i in idx['d4']],
                sp_raw=[Ts[i] for i in idx['sp_raw']],
                sp_raw_idx=idx['sp_raw'], d4_idx=idx['d4'])


def validate_selection_binding(sel_doc, bundle, manifest_sha, require_complete=True,
                               expected_ids=None):
    """Validate selection meta/rows, rebuild frozen banks/rules, replay methods.

    Missing per-method entries are tolerated (evaluator keeps fixed denominator
    with invalid metrics); malformed/unknown/duplicate entries or wrong poses,
    banks, or method selections raise.
    """
    if not isinstance(sel_doc, dict) or not isinstance(sel_doc.get('rows'), list):
        raise ValueError('selection missing rows')
    meta = sel_doc.get('meta') or {}
    if meta.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('selection manifest binding mismatch')
    if meta.get('proposal_file_sha256') != bundle['digests']:
        raise ValueError('selection proposal file digest mismatch')
    if meta.get('da3_meta_sha256') != bundle['da3_meta_sha256']:
        raise ValueError('selection da3_meta_sha256 binding mismatch')
    if meta.get('base') != bundle['base']:
        raise ValueError('selection base binding mismatch')
    if meta.get('target_inputs_sha256') != bundle['target_inputs_sha256']:
        raise ValueError('selection target_inputs_sha256 binding mismatch')
    if set(meta.get('proposal_files') or {}) != set(bundle['digests']):
        raise ValueError('selection proposal_files keys mismatch digests')
    if int(meta.get('n_manifest', -1)) != 231:
        raise ValueError('selection n_manifest must be 231')
    if require_complete:
        if meta.get('complete') is not True or bool(meta.get('subset')) is not False:
            raise ValueError('selection is not complete (subset/smoke output cannot be official)')
        if int(meta.get('n', -1)) != 231:
            raise ValueError('selection n must be 231')
    rows = sel_doc['rows']
    if len(rows) != int(meta.get('n', -1)):
        raise ValueError('selection meta n mismatch rows')
    rows_by_id = {}
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get('pair_id'), str):
            raise ValueError('malformed selection row')
        pid = r['pair_id']
        if pid in rows_by_id:
            raise ValueError(f'duplicate selection row {pid}')
        rows_by_id[pid] = r
    if expected_ids is not None:
        if require_complete:
            if set(rows_by_id) != set(expected_ids):
                raise ValueError('selection pair set mismatch')
        elif not set(rows_by_id).issubset(set(expected_ids)):
            raise ValueError('selection contains unknown pair ids')
    if set(rows_by_id) - set(bundle['Ts']):
        raise ValueError('selection pair not in proposal bundle')
    for pid, r in rows_by_id.items():
        if r.get('error') is not None:
            raise ValueError(f'selection row error {pid}')
        exp_specs = bundle['specs'][pid]
        if r.get('specs') != [[s, int(rank)] for s, rank in exp_specs]:
            raise ValueError(f'selection specs mismatch {pid}')
        if r.get('candidate_ids') != bundle['candidate_ids'][pid]:
            raise ValueError(f'selection candidate_ids mismatch {pid}')
        if r.get('candidate_pose_sha256') != bundle['candidate_pose_sha256'][pid]:
            raise ValueError(f'selection candidate pose hash mismatch {pid}')
        Ts = bundle['Ts'][pid]
        n = len(Ts)
        if int(r.get('n_pool_raw', -1)) != n:
            raise ValueError(f'selection n_pool_raw mismatch {pid}')
        # rebuild frozen candidate sets exactly
        st = _stream_ts(Ts, exp_specs)
        exp_bank = build_fixed_budget_bank(st['anchor'], st['d4'], st['sp_raw'])
        exp_cur = [int(i) for i in exp_bank['bank_pool_indices']]
        cur = r.get('current_bank14')
        if not isinstance(cur, dict) or [int(i) for i in cur.get('retained_indices', [])] != exp_cur:
            raise ValueError(f'current_bank14 indices drift {pid}')
        if cur.get('roles') != list(exp_bank['roles']) or cur.get('sources') != list(exp_bank['sources']):
            raise ValueError(f'current_bank14 role/source drift {pid}')
        if cur.get('ranks') != [int(x) for x in exp_bank['ranks']]:
            raise ValueError(f'current_bank14 rank drift {pid}')
        if bool(cur.get('underfill')) != bool(exp_bank['underfill']):
            raise ValueError(f'current_bank14 underfill drift {pid}')
        if cur.get('duplicate_skipped') != exp_bank['duplicate_skipped']:
            raise ValueError(f'current_bank14 duplicate map drift {pid}')
        exp_pool, exp_dup = pose_dedup_lists(exp_specs, Ts)
        if [int(i) for i in r.get('pool_unique_indices', [])] != [int(i) for i in exp_pool]:
            raise ValueError(f'pool_unique indices drift {pid}')
        if [None if x is None else int(x) for x in r.get('duplicate_of_index', [])] != \
                [None if x is None else int(x) for x in exp_dup]:
            raise ValueError(f'pool_unique dedup map drift {pid}')
        if int(r.get('n_pool_unique', -1)) != len(exp_pool):
            raise ValueError(f'pool_unique count drift {pid}')
        cids = bundle['candidate_ids'][pid]
        exp_rr = build_roundrobin_bank(exp_specs, Ts, candidate_ids=cids)
        rr = r.get('bank_b14_rr4')
        if not isinstance(rr, dict) or [int(i) for i in rr.get('retained_indices', [])] != \
                [int(i) for i in exp_rr['retained_indices']]:
            raise ValueError(f'bank_b14_rr4 indices drift {pid}')
        if rr.get('duplicate_skipped') != exp_rr['duplicate_skipped']:
            raise ValueError(f'bank_b14_rr4 duplicate map drift {pid}')
        for k in ('retained_ids', 'underfill', 'slots_by_stream', 'n_slots_requested',
                  'n_retained_proposals'):
            if rr.get(k) != exp_rr.get(k):
                raise ValueError(f'bank_b14_rr4 metadata drift {k} {pid}')
        # channels + frozen selection replay
        rec = _reconstruct_rec(r.get('channels'), n, pid)
        d5 = np.asarray(rec['d5'], float)
        sets = {'current_bank14': exp_cur, 'bank_b14_rr4': [int(i) for i in exp_rr['retained_indices']],
                'pool_unique': [int(i) for i in exp_pool]}
        methods = r.get('methods') or {}
        if not isinstance(methods, dict):
            raise ValueError(f'selection methods malformed {pid}')
        for mname, item in methods.items():
            if mname not in EXPECTED_METHODS:
                raise ValueError(f'unknown method {mname} in {pid}')
            if not isinstance(item, dict) or 'pool_index' not in item:
                raise ValueError(f'malformed method {mname} {pid}')
            j = item['pool_index']
            if not isinstance(j, int) or j < 0 or j >= n:
                raise ValueError(f'method pool_index out of range {mname} {pid}')
            T = item.get('T')
            if T is None:
                continue
            T = np.asarray(T, dtype=np.float64)
            if not valid_T(T):
                raise ValueError(f'invalid method pose {mname} {pid}')
            if pose_sha256(T) != bundle['candidate_pose_sha256'][pid][j] or not np.array_equal(T, Ts[j]):
                raise ValueError(f'method pose does not match candidate {mname} {pid}')
            if item.get('source') != exp_specs[j][0] or int(item.get('rank', -1)) != int(exp_specs[j][1]):
                raise ValueError(f'method source/rank mismatch {mname} {pid}')
            # replay identity from frozen rules
            if mname == 'anchor':
                exp_j = 0
            elif mname == 'd5_current':
                idxs = exp_cur
                exp_j = int(idxs[int(np.argmax(d5[idxs]))])
            elif mname == 'd5_pool':
                idxs = [int(i) for i in exp_pool]
                exp_j = int(idxs[int(np.argmax(d5[idxs]))])
            elif mname == 'default':
                exp_j = int(select_candidate(rec, exp_cur, 'M_raw5'))
            else:
                set_name, f = mname.split('::')
                exp_j = int(select_candidate(rec, sets[set_name], f))
            if int(j) != exp_j:
                raise ValueError(f'method {mname} selection mismatch {pid}: got {j}, expected {exp_j}')
    return rows_by_id, bundle['Ts']
