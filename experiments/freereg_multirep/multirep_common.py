"""GT-free shared dataset/proposal/candidate helpers for multi-representation diagnostics."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
BASE = ROOT / 'output/freereg_swapview'

DATASET_SPECS = {
    '7scenes': dict(
        n_pairs=2629,
        manifest=ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
        full=BASE / 'full_eval_d1d_7s.json',
        compare=(ROOT / 'output/freereg_coarsepose/7scenes/'
                 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'),
        proposal_files={
            'anchor': (ROOT / 'output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json', 'records'),
            'd4': (BASE / 'tf_candidates_7s_full.json', 'rows'),
            'sp_raw': (BASE / 'structural_full_7s_rep_dense_grid_raw.json', 'rows'),
            'sp_filled': (BASE / 'structural_full_7s_rep_dense_grid_filled.json', 'rows'),
            'sp_point': (BASE / 'structural_full_7s_rep_point2500_raw.json', 'rows'),
        },
        metrics_cache=ROOT / 'output/freereg_d1d/allrep_candidate_metrics_7s.json',
        inference_manifest=ROOT / 'output/freereg_d1d/inference_manifest_7s.json',
    ),
    'scannet': dict(
        n_pairs=551,
        manifest=ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
        full=BASE / 'full_eval_d1d_scannet.json',
        compare=(ROOT / 'output/freereg_coarsepose/scannet_2d3d/'
                 'compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json'),
        proposal_files={
            'anchor': (ROOT / 'output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json', 'records'),
            'd4': (BASE / 'tf_candidates_scannet551.json', 'rows'),
            'sp_raw': (BASE / 'structural_full_scannet551_rep_dense_grid_raw.json', 'rows'),
            'sp_filled': (BASE / 'structural_full_scannet551_rep_dense_grid_filled.json', 'rows'),
            'sp_point': (BASE / 'structural_full_scannet551_rep_point2500_raw.json', 'rows'),
        },
        metrics_cache=ROOT / 'output/freereg_d1d/allrep_candidate_metrics_scannet.json',
        inference_manifest=ROOT / 'output/freereg_d1d/inference_manifest_scannet.json',
    ),
}


# Phase-1/reuse inference manifest whitelist: identity + input paths + intrinsics only.
# GT pose fields (source_pose/target_pose/T_gt/cloud_to_image) are never included.
INFERENCE_MANIFEST_FIELDS = ('pair_id', 'scene', 'image_file', 'cloud_file',
                             'target_cloud', 'intrinsics')
FORBIDDEN_INFERENCE_FIELDS = ('source_pose', 'target_pose', 'T_gt', 'cloud_to_image',
                              'T_gt_c2i', 'T_gt_s2t')


def get_dataset_spec(dataset='7scenes'):
    if dataset not in DATASET_SPECS:
        raise ValueError(f'unknown dataset {dataset!r}')
    return DATASET_SPECS[dataset]


# Backward-compatible 7Scenes aliases used by earlier outputs/scripts/tests.
PROPOSAL_FILES = DATASET_SPECS['7scenes']['proposal_files']
MANIFEST = DATASET_SPECS['7scenes']['manifest']
FULL_7S = DATASET_SPECS['7scenes']['full']
COMPARE_7S = DATASET_SPECS['7scenes']['compare']


def sha256_file(path):
    h = hashlib.sha256(); n = 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk); n += len(chunk)
    return dict(sha256=h.hexdigest(), bytes=int(n), path=str(path))


def pose_hash(T):
    return hashlib.sha256(np.asarray(T, dtype=np.float64).tobytes()).hexdigest()[:16]


def index_unique_pair_rows(rows, source='rows'):
    """Index rows by pair_id, rejecting duplicate or missing pair_id."""
    if not isinstance(rows, list):
        raise ValueError(f'{source}: rows must be a list')
    out = {}
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or 'pair_id' not in r:
            raise ValueError(f'{source}[{i}]: missing pair_id')
        pid = r['pair_id']
        if not isinstance(pid, str) or not pid:
            raise ValueError(f'{source}[{i}]: invalid pair_id')
        if pid in out:
            raise ValueError(f'{source}: duplicate pair_id {pid!r}')
        out[pid] = r
    return out


def load_proposal_rows(dataset='7scenes'):
    maps = {}
    for k, (f, key) in get_dataset_spec(dataset)['proposal_files'].items():
        m = index_unique_pair_rows(json.load(open(f))[key], source=f'{dataset}:{k}:{f}')
        if k.startswith('sp_'):
            for pid, r in m.items():
                cs = list(r.get('candidates') or [])
                for c in (r.get('refined_candidates') or []):
                    cc = dict(c); cc['rank'] = len(cs); cs.append(cc)
                r = dict(r); r['candidates'] = cs; m[pid] = r
        maps[k] = m
    return maps


def load_inference_manifest(dataset='7scenes'):
    """Load whitelisted inference-only manifest (no GT pose fields) for Phase 1/reuse."""
    spec = get_dataset_spec(dataset)
    path = Path(spec['inference_manifest'])
    payload = json.load(open(path))
    if not isinstance(payload, dict) or 'meta' not in payload or 'pairs' not in payload:
        raise ValueError(f'{dataset}: inference manifest must be dict(meta, pairs)')
    meta = payload['meta']; pairs = payload['pairs']
    if meta.get('dataset') != dataset or int(meta.get('n', -1)) != int(spec['n_pairs']):
        raise ValueError(f'{dataset}: inference manifest meta mismatch')
    if not isinstance(pairs, list) or len(pairs) != int(spec['n_pairs']):
        raise ValueError(f'{dataset}: inference manifest pair count mismatch')
    allowed = set(INFERENCE_MANIFEST_FIELDS)
    for i, r in enumerate(pairs):
        if not isinstance(r, dict):
            raise ValueError(f'{dataset}: inference pair {i} must be dict')
        keys = set(r)
        bad = keys & set(FORBIDDEN_INFERENCE_FIELDS)
        if bad:
            raise ValueError(f'{dataset}: inference manifest contains forbidden GT fields {sorted(bad)}')
        extra = keys - allowed
        if extra:
            raise ValueError(f'{dataset}: inference manifest has non-whitelisted fields {sorted(extra)}')
        for k in ('pair_id', 'image_file', 'cloud_file', 'target_cloud'):
            if k not in r or not isinstance(r[k], str) or not r[k]:
                raise ValueError(f'{dataset}: inference pair {i} missing {k}')
        if dataset != '7scenes' and ('intrinsics' not in r or not isinstance(r['intrinsics'], str)):
            raise ValueError(f'{dataset}: inference pair {i} missing intrinsics path')
    index = index_unique_pair_rows(pairs, source=f'{dataset}:inference_manifest')
    if len(index) != int(spec['n_pairs']):
        raise ValueError(f'{dataset}: inference manifest unique pair count mismatch')
    if not isinstance(meta.get('source_manifest_sha256'), str) or len(meta['source_manifest_sha256']) != 64:
        raise ValueError(f'{dataset}: inference manifest missing source_manifest_sha256')
    return payload


def candidate_specs(row_map, pid):
    specs = [('anchor', 0)]
    for src in ('d4', 'sp_raw', 'sp_filled', 'sp_point'):
        for i, _c in enumerate(row_map[src][pid]['candidates']):
            specs.append((src, i))
    return specs


def candidate_Ts(row_map, pid):
    Ts = [np.asarray(row_map['anchor'][pid]['T'], float)]
    for src in ('d4', 'sp_raw', 'sp_filled', 'sp_point'):
        for c in row_map[src][pid]['candidates']:
            Ts.append(np.asarray(c['T'], float))
    return np.stack(Ts, 0)


def dataset_manifest_rows(dataset):
    return json.load(open(get_dataset_spec(dataset)['manifest']))['pairs']
