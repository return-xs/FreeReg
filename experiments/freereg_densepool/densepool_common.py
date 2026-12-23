"""Shared GT-free helpers for dense-pool x M_dual cross-dataset architecture.

Architecture (frozen after exploratory cross-dataset diagnostic):
  TF-Global base anchor/D4 (point_cache stream)
  + dense-source SP extension streams sp_raw / sp_filled
  x frozen M_dual selector (same weights/formula on every dataset).
All Phase-1 scopes read only inference manifests, frozen evidence rows and
frozen proposal files; no GT manifest/pose/sensor depth/overlap is loaded.
"""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT = ROOT / 'output/freereg_densepool'
SELECTOR_VERSION = 'densepool_v1_20261222'
ALLOWED_SOURCES = ('anchor', 'd4', 'sp_raw', 'sp_filled')
STREAM_ORDER = ('anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point')
DEDUP_ATOL = 1e-9
ZSCORE_STD_EPS = 1e-12
NONWORSE_TOL = 1e-12
# fixed M_dual weights, in exact channel order used for slicing/replay
CHANNEL_NAMES = ('d5', 'raw_normal_dot', 'fill_normal_dot', 'raw_edge_cd',
                 'fill_edge_cd', 'rot', 'nn')
CHANNEL_WEIGHTS = (3.0, 4.0, 4.0, 2.0, 2.0, 2.0, 1.0)
FORMULA_STR = '3*z(d5)+4*z(raw.normal_dot)+4*z(fill.normal_dot)+2*z(raw.edge_cd)+2*z(fill.edge_cd)+2*z(rot)+1*z(nn)'

DATASET_KEYS = ('7scenes', 'scannet', 'rgbdv2')
DATASET_FILE_PREFIX = {'7scenes': '7s', 'scannet': 'sn', 'rgbdv2': 'rgbdv2'}
SPECS = {
    '7scenes': dict(
        n_pairs=2629,
        inference_manifest=ROOT / 'output/freereg_d1d/inference_manifest_7s.json',
        evidence=ROOT / 'output/freereg_d1d/multirep_evidence_7s_control.json',
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
        reference_summary=ROOT / 'output/freereg_d1d/multirep_diagnosis_summary_7s_control.json',
        proposal_files={
            'anchor': ROOT / 'output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json',
            'd4': ROOT / 'output/freereg_swapview/tf_candidates_7s_full.json',
            'sp_raw': ROOT / 'output/freereg_swapview/structural_full_7s_rep_dense_grid_raw.json',
            'sp_filled': ROOT / 'output/freereg_swapview/structural_full_7s_rep_dense_grid_filled.json',
            'sp_point': ROOT / 'output/freereg_swapview/structural_full_7s_rep_point2500_raw.json',
        },
        evidence_format='multirep',
    ),
    'scannet': dict(
        n_pairs=551,
        inference_manifest=ROOT / 'output/freereg_d1d/inference_manifest_scannet.json',
        evidence=ROOT / 'output/freereg_d1d/multirep_evidence_scannet.json',
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
        reference_summary=ROOT / 'output/freereg_d1d/multirep_diagnosis_summary_scannet.json',
        proposal_files={
            'anchor': ROOT / 'output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json',
            'd4': ROOT / 'output/freereg_swapview/tf_candidates_scannet551.json',
            'sp_raw': ROOT / 'output/freereg_swapview/structural_full_scannet551_rep_dense_grid_raw.json',
            'sp_filled': ROOT / 'output/freereg_swapview/structural_full_scannet551_rep_dense_grid_filled.json',
            'sp_point': ROOT / 'output/freereg_swapview/structural_full_scannet551_rep_point2500_raw.json',
        },
        evidence_format='multirep',
    ),
    'rgbdv2': dict(
        n_pairs=231,
        inference_manifest=ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50_inference.json',
        evidence=ROOT / 'output/freereg_rgbdv2/rgbdv2_selection_r0.json',
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50.json',
        reference_summary=ROOT / 'output/freereg_rgbdv2/rgbdv2_eval_r0.json',
        da3_reference=ROOT / 'output/freereg_rgbdv2_da3ref/rgbdv2_da3ref_eval.json',
        evidence_format='rgbdv2',
    ),
}

# Frozen formal reference/input artifacts pinned for reproducible gates.
EXPECTED_PINNED_SHA256 = {
    '7scenes': {
        'evidence': '0bce677d47e459cf843e65916a408ceb3d0be8bb70d040d1716f3a17dedbff11',
        'inference_manifest': '853e56e5f5bb4e579e1d6672e12cb825d5f26b3960ec47fe78c7bc2a1ecbe787',
        'gt_manifest': '70e33ed1608ab0aacf756a2212cbb32b04c16c0cd8776c2df6f2fc78b1cdee1e',
        'reference_summary': '2bfe9902924086bddbb55366429cc36ec9abeffb4b03f9fa1b357334c1935be9',
    },
    'scannet': {
        'evidence': '508623122b9ea6be9841579f6f7fde54edc58b283f89a018376cb2f27f5bf6ec',
        'inference_manifest': '4939de271e038229164f01b1e53d5caa80a3acdc78a75852bd3bf74cc882cdca',
        'gt_manifest': 'c4d5acfb4b5203b108d84f1e08a5e1f6a834a2e89c402aa17add08f7b012331c',
        'reference_summary': 'f7098e5a2785979cbd484e8fa205fda70e2fa904c0a304f26efb521c8801a461',
    },
    'rgbdv2': {
        'evidence': '61391d68c15cff4a1d45aad528fc203d7e65ea242ee7ec8ea0a6ff2501a3c129',
        'inference_manifest': '746329677c31f05c0aafe0db229f4d9cb23246489942863e69c2e1d10a80b785',
        'gt_manifest': '255f7297fbb77574e465db2c7497b6368ab4dfc9a5bea9603e59ba08cf287b76',
        'reference_summary': 'a5dc29261275e7bc5a2bff5d9901ec5ae8afc509f2df814396b5442236585ab6',
        'da3_reference': '9dc8468dbcd1c05d2a584181fdf94638764a55736206c62542c75659733a21a8',
    },
}

RULE_SPEC = dict(
    allowed_sources=list(ALLOWED_SOURCES), stream_order=list(STREAM_ORDER),
    channels=list(CHANNEL_NAMES), weights=list(CHANNEL_WEIGHTS),
    formula=FORMULA_STR, zscore='pool-local population zscore ddof=0',
    zscore_std_eps=ZSCORE_STD_EPS, dedup_atol=DEDUP_ATOL,
    argmax='first maximum (anchor-first tie)',
    output='original selected candidate T_i2c unchanged; no new refinement',
    selector_version=SELECTOR_VERSION)


def require_int(x, label):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
        raise ValueError(f'{label}: expected integer, got {type(x).__name__}')
    return int(x)


def verify_pinned_hash(dataset, key):
    path = Path(SPECS[dataset][key])
    actual = sha256_file(path)
    expected = EXPECTED_PINNED_SHA256[dataset][key]
    if actual != expected:
        raise ValueError(f'{dataset}.{key}: pinned SHA mismatch {actual} != {expected}')
    return actual


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def to_builtin(x):
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def write_json(path, obj, indent=1):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=indent, allow_nan=False)
    tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, p)


def ensure_output_path(path):
    p = Path(path).resolve()
    out_root = (ROOT / 'output').resolve()
    try:
        p.relative_to(out_root)
    except ValueError:
        raise ValueError(f'output path must be under {out_root}: {p}')
    r0 = (ROOT / 'output/freereg_coarsepose/rgbdv2').resolve()
    try:
        p.relative_to(r0)
    except ValueError:
        return p
    raise ValueError(f'output path must not enter frozen R0 base {r0}: {p}')


def pose_sha256(T):
    a = np.ascontiguousarray(np.asarray(T, dtype=np.float64))
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError('invalid pose for sha256')
    return hashlib.sha256(a.tobytes()).hexdigest()


def pose_hash16(T):
    a = np.asarray(T, dtype=np.float64)
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError('invalid pose for hash16')
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def valid_T(T):
    try:
        a = np.asarray(T, dtype=np.float64)
    except Exception:
        return False
    if a.shape != (4, 4) or not np.isfinite(a).all():
        return False
    if not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6):
        return False
    R = a[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
        return False
    if abs(np.linalg.det(R) - 1.0) > 1e-3:
        return False
    return True


def _check_stream_order(sources, ranks, label):
    if not isinstance(sources, list) or not isinstance(ranks, list):
        raise ValueError(f'{label}: sources/ranks must be lists')
    if len(sources) != len(ranks) or not sources:
        raise ValueError(f'{label}: sources/ranks length mismatch/empty')
    if any(not isinstance(s, str) for s in sources):
        raise ValueError(f'{label}: source must be string')
    ranks = [require_int(r, f'{label}.rank') for r in ranks]
    # canonical contiguous stream order: anchor, d4*, sp_raw*, sp_filled*, sp_point*
    pos = 0
    for s in STREAM_ORDER:
        start = pos
        while pos < len(sources) and sources[pos] == s:
            pos += 1
        if s == 'anchor':
            if pos - start != 1:
                raise ValueError(f'{label}: expected exactly one anchor first')
        elif pos == start:
            raise ValueError(f'{label}: missing contiguous stream {s}')
    if pos != len(sources):
        raise ValueError(f'{label}: unknown/trailing source stream')
    if sources[0] != 'anchor' or any(s not in STREAM_ORDER for s in sources):
        raise ValueError(f'{label}: invalid stream order')
    for s in STREAM_ORDER:
        rr = [ranks[i] for i, x in enumerate(sources) if x == s]
        if len(set(rr)) != len(rr) or any(r < 0 for r in rr):
            raise ValueError(f'{label}: bad ranks for {s}')
        if rr != list(range(len(rr))):
            raise ValueError(f'{label}: ranks not 0..n-1 for {s}')


def numeric_dedup(Ts, atol=DEDUP_ATOL):
    """Exact canonical numeric dedup: rtol=0, atol, first occurrence retained."""
    Ts = np.asarray(Ts, dtype=np.float64)
    if Ts.ndim != 3 or Ts.shape[1:] != (4, 4) or len(Ts) == 0:
        raise ValueError('numeric_dedup: Ts must be non-empty (N,4,4)')
    for i in range(len(Ts)):
        if not valid_T(Ts[i]):
            raise ValueError(f'numeric_dedup: invalid T at {i}')
    kept = []
    kept_T = []
    dup = [None] * len(Ts)
    for i, T in enumerate(Ts):
        hit = None
        for k, idx in enumerate(kept):
            if np.allclose(T, kept_T[k], rtol=0.0, atol=float(atol)):
                hit = int(idx)
                break
        if hit is None:
            kept.append(i); kept_T.append(T)
        else:
            dup[i] = hit
    return kept, dup


def extract_named_channels(row, dataset, n_raw):
    """Return the seven required channels as finite float64 1-D arrays."""
    src = row.get('channels') if dataset == 'rgbdv2' else row
    if not isinstance(src, dict):
        raise ValueError('channels container missing')
    out = {}
    for k in ('d5', 'rot', 'nn'):
        if k not in src:
            raise ValueError(f'missing top channel {k}')
        out[k] = _channel(src[k], n_raw, k)
    for comp in ('raw', 'fill'):
        d = src.get(comp)
        if not isinstance(d, dict):
            raise ValueError(f'missing channel component {comp}')
        for k in ('normal_dot', 'edge_cd'):
            name = f'{comp}_{k}'
            if k not in d:
                raise ValueError(f'missing channel {comp}.{k}')
            out[name] = _channel(d[k], n_raw, name)
    return out


def _channel(v, n, label):
    if not isinstance(v, list) or len(v) != n:
        raise ValueError(f'channel {label}: expected list length {n}')
    try:
        a = np.asarray(v, dtype=np.float64)
    except Exception:
        raise ValueError(f'channel {label}: nonnumeric')
    if a.ndim != 1 or a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f'channel {label}: nonfinite/bad shape')
    return a


def pool_unique_from_row(row):
    raw = row.get('pool_unique_indices')
    if not isinstance(raw, list) or not raw:
        raise ValueError('pool_unique_indices missing/empty')
    out = [require_int(x, 'pool_unique_index') for x in raw]
    if len(set(out)) != len(out) or out != sorted(out):
        raise ValueError('pool_unique_indices not unique/increasing')
    return out


def dense_pool_indices(pool_unique_indices, sources, label='row'):
    if not pool_unique_indices:
        raise ValueError(f'{label}: empty pool_unique')
    idx = []
    for i in pool_unique_indices:
        if i < 0 or i >= len(sources):
            raise ValueError(f'{label}: pool index out of range {i}')
        if sources[i] in ALLOWED_SOURCES:
            idx.append(int(i))
    if not idx:
        raise ValueError(f'{label}: empty dense pool')
    if idx[0] != 0:
        raise ValueError(f'{label}: anchor (index 0) missing from dense pool')
    return np.asarray(idx, dtype=np.int64)


def zscore(v, eps=ZSCORE_STD_EPS):
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError('zscore: bad vector')
    mean = float(v.mean())
    std = float(v.std(ddof=0))
    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError('zscore: nonfinite moments')
    if std <= eps:
        return np.zeros_like(v)
    return (v - mean) / std


def m_dual_scores(channels, idx):
    idx = np.asarray(idx, dtype=np.int64)
    if idx.ndim != 1 or len(idx) == 0:
        raise ValueError('m_dual_scores: bad idx')
    s = np.zeros(len(idx), dtype=np.float64)
    for name, w in zip(CHANNEL_NAMES, CHANNEL_WEIGHTS):
        z = zscore(channels[name][idx])
        s += float(w) * z
    if np.asarray(s, dtype=np.float64).ndim != 1 or len(s) != len(idx) or not np.isfinite(s).all():
        raise ValueError('m_dual_scores: nonfinite score')
    return s


def dense_selection_from_row(row, dataset):
    """Deterministic GT-free dense-pool M_dual selection for one evidence row."""
    if dataset == 'rgbdv2':
        specs = row.get('specs')
        if not isinstance(specs, list) or not specs:
            raise ValueError('rgbdv2 row missing specs')
        for i, x in enumerate(specs):
            if not isinstance(x, list) or len(x) != 2 or not isinstance(x[0], str):
                raise ValueError(f'rgbdv2 specs[{i}] malformed')
            require_int(x[1], f'rgbdv2.specs[{i}].rank')
        sources = [x[0] for x in specs]
        ranks = [x[1] for x in specs]
    else:
        sources = list(row.get('sources', []))
        ranks = list(row.get('ranks', []))
    _check_stream_order(sources, ranks, row.get('pair_id', '?'))
    n_raw = len(sources)
    if require_int(row.get('n_pool_raw', n_raw), 'n_pool_raw') != n_raw:
        raise ValueError('n_pool_raw mismatch')
    ch = extract_named_channels(row, dataset, n_raw)
    pool_unique = pool_unique_from_row(row)
    if require_int(row.get('n_pool_unique', len(pool_unique)), 'n_pool_unique') != len(pool_unique):
        raise ValueError('n_pool_unique mismatch')
    idx = dense_pool_indices(pool_unique, sources, row.get('pair_id', '?'))
    scores = m_dual_scores(ch, idx)
    pos = int(np.argmax(scores))  # first maximum (anchor-first tie)
    final_index = int(idx[pos])
    return dict(sources=sources, ranks=ranks, channels=ch,
                pool_unique_indices=pool_unique, pool_dense_indices=idx.tolist(),
                scores=scores.tolist(), selected_pos=pos,
                selected_pool_index=final_index,
                selected_source=sources[final_index],
                selected_rank=require_int(ranks[final_index], 'selected_rank'),
                selected_score=float(scores[pos]))


def load_dataset_context(dataset, verify_full=True):
    """Load and bind frozen GT-free evidence + proposals for one dataset.

    Returns dict with inference rows/ids and per-pair context (channels, Ts,
    default selection identity/T). Raises on any mismatch; never reads GT.
    """
    import sys
    sys.path.insert(0, str(ROOT))
    spec = SPECS[dataset]
    verify_pinned_hash(dataset, 'inference_manifest')
    verify_pinned_hash(dataset, 'evidence')
    inf_path = Path(spec['inference_manifest'])
    evidence_path = Path(spec['evidence'])
    inf_sha = sha256_file(inf_path)
    ev_sha = sha256_file(evidence_path)
    if dataset == 'rgbdv2':
        from experiments.freereg_rgbdv2.rgbdv2_common import load_inference_manifest
        from experiments.freereg_rgbdv2.rgbdv2_binding import load_proposal_bundle
        inf_rows = load_inference_manifest(inf_path)
        ev = read_json(evidence_path)
        em = ev.get('meta') or {}
        if em.get('dataset') != 'rgbdv2' or em.get('complete') is not True or em.get('subset') is not False:
            raise ValueError('rgbdv2 evidence meta not complete official')
        if em.get('manifest') and Path(em['manifest']).resolve() != inf_path.resolve():
            raise ValueError('rgbdv2 evidence manifest path mismatch')
        if em.get('inference_manifest_sha256') != inf_sha:
            raise ValueError('rgbdv2 evidence inference manifest SHA mismatch')
        if require_int(em.get('n_manifest', -1), 'n_manifest') != spec['n_pairs'] or \
                require_int(em.get('n', -1), 'n') != spec['n_pairs']:
            raise ValueError('rgbdv2 evidence n mismatch')
        if require_int(em.get('n_errors', -1), 'n_errors') != 0:
            raise ValueError('rgbdv2 evidence has errors')
        pf = em.get('proposal_files') or {}
        bundle = load_proposal_bundle(
            pf['anchor'], pf['d4'],
            {k: pf[k] for k in ('sp_raw', 'sp_filled', 'sp_point')},
            expected_ids={r['pair_id'] for r in inf_rows}, require_complete=True,
            manifest_sha=inf_sha, expected_da3_meta_sha256=em.get('da3_meta_sha256'),
            expected_base=em.get('base'),
            expected_target_inputs_sha256=em.get('target_inputs_sha256'))
        if bundle['digests'] != em.get('proposal_file_sha256'):
            raise ValueError('rgbdv2 proposal digests mismatch evidence meta')
        proposal_paths = {k: str(Path(p).resolve()) for k, p in bundle['paths'].items()}
        proposal_shas = dict(bundle['digests'])
        raw_rows = ev.get('rows')
        if not isinstance(raw_rows, list) or len(raw_rows) != spec['n_pairs']:
            raise ValueError('rgbdv2 evidence rows length mismatch')
        if any(not isinstance(r, dict) or not isinstance(r.get('pair_id'), str) for r in raw_rows):
            raise ValueError('rgbdv2 evidence row malformed')
        raw_ids = [r['pair_id'] for r in raw_rows]
        exp_ids = [r['pair_id'] for r in inf_rows]
        if len(set(raw_ids)) != len(raw_ids) or raw_ids != exp_ids:
            raise ValueError('rgbdv2 evidence pair order/set/duplicate mismatch')
        if any(r.get('error') is not None for r in raw_rows):
            raise ValueError('rgbdv2 evidence row has error')
        ev_rows = {r['pair_id']: r for r in raw_rows}
        exp_id_set = set(exp_ids)
        for src in ('anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point'):
            mp = bundle['maps'].get(src)
            if not isinstance(mp, dict) or set(mp.keys()) != exp_id_set:
                raise ValueError(f'rgbdv2 proposal map {src} pair set mismatch')
            for pr in mp.values():
                if pr.get('error') is not None:
                    raise ValueError(f'rgbdv2 proposal row error in {src}')
        out_rows = []
        for ir in inf_rows:
            pid = ir['pair_id']; row = ev_rows[pid]
            if row.get('scene') != ir['scene']:
                raise ValueError(f'rgbdv2 scene mismatch {pid}')
            specs = row.get('specs')
            if not isinstance(specs, list) or len(specs) == 0:
                raise ValueError(f'rgbdv2 specs missing {pid}')
            for i, sp in enumerate(specs):
                if not isinstance(sp, list) or len(sp) != 2 or not isinstance(sp[0], str):
                    raise ValueError(f'rgbdv2 specs malformed {pid}[{i}]')
                require_int(sp[1], f'rgbdv2.specs[{pid}][{i}]')
            exp_specs = [[str(a), require_int(b, 'bundle_spec_rank')] for a, b in bundle['specs'][pid]]
            if specs != exp_specs:
                raise ValueError(f'rgbdv2 specs mismatch proposals {pid}')
            Ts = np.asarray(bundle['Ts'][pid], dtype=np.float64)
            if len(Ts) != len(specs) or not np.isfinite(Ts).all():
                raise ValueError(f'rgbdv2 Ts malformed {pid}')
            if row.get('candidate_ids') != bundle['candidate_ids'][pid]:
                raise ValueError(f'rgbdv2 candidate ids mismatch {pid}')
            if row.get('candidate_pose_sha256') != bundle['candidate_pose_sha256'][pid]:
                raise ValueError(f'rgbdv2 candidate pose hashes mismatch {pid}')
            kept, dup = numeric_dedup(Ts)
            if row.get('pool_unique_indices') != kept or row.get('duplicate_of_index') != dup:
                raise ValueError(f'rgbdv2 pool_unique/dedup replay mismatch {pid}')
            if require_int(row.get('n_pool_unique', -1), 'n_pool_unique') != len(kept):
                raise ValueError(f'rgbdv2 n_pool_unique mismatch {pid}')
            sel0 = (row.get('selections') or {}).get('current_bank14', {}).get('M_raw5')
            if not isinstance(sel0, dict):
                raise ValueError(f'rgbdv2 default selection missing {pid}')
            jd = require_int(sel0.get('pool_index'), 'default_pool_index')
            if jd < 0 or jd >= len(Ts) or not valid_T(Ts[jd]):
                raise ValueError(f'rgbdv2 default pool index bad {pid}')
            rd = require_int(sel0.get('rank'), 'default_rank')
            if rd != require_int(specs[jd][1], 'spec_rank') or sel0.get('source') != specs[jd][0]:
                raise ValueError(f'rgbdv2 default source/rank mismatch {pid}')
            if row.get('candidate_ids', [None] * len(specs))[jd] != sel0.get('candidate_id'):
                raise ValueError(f'rgbdv2 default candidate id mismatch {pid}')
            if pose_sha256(Ts[jd]) != bundle['candidate_pose_sha256'][pid][jd]:
                raise ValueError(f'rgbdv2 default pose hash mismatch {pid}')
            stored_T = np.asarray(sel0.get('T'), dtype=np.float64)
            if stored_T.shape != (4, 4) or not np.allclose(stored_T, Ts[jd], rtol=0, atol=1e-9):
                raise ValueError(f'rgbdv2 default T mismatch {pid}')
            out_rows.append(dict(
                pair_id=pid, scene=ir['scene'], inference_row=ir, row=row,
                sources=[s for s, _ in specs], ranks=[r for _, r in specs],
                Ts=Ts, default_T=Ts[jd], default_pool_index=jd,
                default_candidate_id=sel0.get('candidate_id'),
                default_source=sel0.get('source'), default_rank=rd,
                default_pose_sha256=pose_sha256(Ts[jd])))
        meta = dict(
            dataset='rgbdv2', n_pairs=spec['n_pairs'], n_manifest=spec['n_pairs'],
            evidence_path=str(evidence_path), evidence_sha256=ev_sha,
            inference_manifest_path=str(inf_path), inference_manifest_sha256=inf_sha,
            proposal_files=proposal_paths, proposal_file_sha256=proposal_shas,
            stream_order=list(STREAM_ORDER), allowed_sources=list(ALLOWED_SOURCES),
            selector_version=SELECTOR_VERSION, evidence_schema='rgbdv2_selection_r0',
            binding_note='Phase-1 binding built from inference-side files; no GT manifest or diagnosis summary read')
        return dict(meta=meta, rows=out_rows, inference_rows=inf_rows, proposal_digests=proposal_shas)

    # 7Scenes / ScanNet frozen multirep evidence schema (GT-free)
    from experiments.freereg_multirep.multirep_common import (
        load_inference_manifest, load_proposal_rows, candidate_Ts, candidate_specs,
    )
    inf = load_inference_manifest(dataset)
    inf_rows = inf['pairs']
    inf_ids = [r['pair_id'] for r in inf_rows]
    ev = read_json(evidence_path)
    em = ev.get('meta') or {}
    if em.get('dataset') != dataset or int(em.get('n', -1)) != spec['n_pairs']:
        raise ValueError(f'{dataset}: evidence meta mismatch')
    if Path(em.get('inference_manifest', '')).resolve() != inf_path.resolve():
        raise ValueError(f'{dataset}: evidence inference manifest path mismatch')
    if (em.get('inference_manifest_hash') or {}).get('sha256') != inf_sha:
        raise ValueError(f'{dataset}: evidence inference manifest SHA mismatch')
    if em.get('selector_version') != 'multirep_diag_control_scannet_20261221':
        raise ValueError(f'{dataset}: unexpected evidence selector_version')
    ev_rows = ev.get('rows')
    if not isinstance(ev_rows, list) or len(ev_rows) != spec['n_pairs']:
        raise ValueError(f'{dataset}: evidence n rows mismatch')
    if any(not isinstance(r, dict) or not isinstance(r.get('pair_id'), str) for r in ev_rows):
        raise ValueError(f'{dataset}: evidence row malformed')
    if [r.get('pair_id') for r in ev_rows] != inf_ids or len(set(inf_ids)) != len(inf_ids):
        raise ValueError(f'{dataset}: evidence pair order/IDs/duplicate mismatch inference manifest')
    if any(r.get('error') is not None for r in ev_rows):
        raise ValueError(f'{dataset}: evidence row has error')
    maps = load_proposal_rows(dataset)
    exp_ids = set(inf_ids)
    for src, mp in maps.items():
        if set(mp.keys()) != exp_ids:
            raise ValueError(f'{dataset}: proposal map {src} pair set mismatch')
        if any(pr.get('error') is not None for pr in mp.values()):
            raise ValueError(f'{dataset}: proposal row error in {src}')
    proposal_paths = {k: str(Path(v).resolve()) for k, v in spec['proposal_files'].items()}
    proposal_shas = {k: sha256_file(v) for k, v in spec['proposal_files'].items()}
    out_rows = []
    for ir, row in zip(inf_rows, ev_rows):
        pid = ir['pair_id']
        if row.get('scene') != ir.get('scene'):
            raise ValueError(f'{dataset}: scene mismatch {pid}')
        sources = list(row.get('sources', []))
        ranks = list(row.get('ranks', []))
        _check_stream_order(sources, ranks, f'{dataset}:{pid}')
        specs = [[str(a), require_int(b, 'proposal_spec_rank')] for a, b in candidate_specs(maps, pid)]
        if specs != [[s, int(r)] for s, r in zip(sources, ranks)]:
            raise ValueError(f'{dataset}: sources/ranks mismatch proposals {pid}')
        Ts = np.asarray(candidate_Ts(maps, pid), dtype=np.float64)
        if len(Ts) != len(sources) or not np.isfinite(Ts).all():
            raise ValueError(f'{dataset}: Ts malformed {pid}')
        exp_ids = [f'{pid}|{s}|r{r}' for s, r in specs]
        if row.get('candidate_ids') != exp_ids:
            raise ValueError(f'{dataset}: candidate ids mismatch {pid}')
        exp_h16 = [pose_hash16(T) for T in Ts]
        if row.get('pose_hashes') != exp_h16:
            raise ValueError(f'{dataset}: candidate pose hashes mismatch {pid}')
        kept, dup = numeric_dedup(Ts)
        if row.get('pool_unique_indices') != kept or row.get('duplicate_of_index') != dup:
            raise ValueError(f'{dataset}: pool_unique/dedup replay mismatch {pid}')
        if require_int(row.get('n_pool_raw', -1), 'n_pool_raw') != len(Ts) or \
                require_int(row.get('n_pool_unique', -1), 'n_pool_unique') != len(kept):
            raise ValueError(f'{dataset}: n_pool counts mismatch {pid}')
        sel0 = (row.get('selections') or {}).get('current_bank14', {}).get('M_raw5')
        if not isinstance(sel0, dict):
            raise ValueError(f'{dataset}: default selection missing {pid}')
        jd = require_int(sel0.get('pool_index'), 'default_pool_index')
        if jd < 0 or jd >= len(Ts) or not valid_T(Ts[jd]):
            raise ValueError(f'{dataset}: default pool index bad {pid}')
        if exp_ids[jd] != sel0.get('candidate_id') or exp_h16[jd] != sel0.get('pose_hash'):
            raise ValueError(f'{dataset}: default identity mismatch {pid}')
        rd = require_int(sel0.get('rank'), 'default_rank')
        if sources[jd] != sel0.get('source') or ranks[jd] != rd:
            raise ValueError(f'{dataset}: default source/rank mismatch {pid}')
        out_rows.append(dict(
            pair_id=pid, scene=ir.get('scene'), inference_row=ir, row=row,
            sources=sources, ranks=ranks, Ts=Ts, default_T=Ts[jd], default_pool_index=jd,
            default_candidate_id=sel0.get('candidate_id'),
            default_source=sel0.get('source'), default_rank=int(sel0.get('rank')),
            default_pose_sha256=pose_sha256(Ts[jd])))
    meta = dict(
        dataset=dataset, n_pairs=spec['n_pairs'], n_manifest=spec['n_pairs'],
        evidence_path=str(evidence_path), evidence_sha256=ev_sha,
        inference_manifest_path=str(inf_path), inference_manifest_sha256=inf_sha,
        proposal_files=proposal_paths, proposal_file_sha256=proposal_shas,
        stream_order=list(STREAM_ORDER), allowed_sources=list(ALLOWED_SOURCES),
        selector_version=SELECTOR_VERSION, evidence_schema='multirep_evidence_v1',
        binding_note='Phase-1 binding built from inference-side files; no GT manifest or diagnosis summary read')
    return dict(meta=meta, rows=out_rows, inference_rows=inf_rows, proposal_digests=proposal_shas)
