"""MVF-D4D5: Multi-View Structural Field candidate bank + four-family D5 score.

Views: S_dense, S_cache, T_obs, T_fill (one D1-D3 core).
D4 candidate bank C(D4) is the deterministic numeric-dedup union of the frozen
GT-free multi-view proposal bank (anchor path + canonical D4 path + three SP
view proposals); order is canonical anchor -> D4 -> sp_raw -> sp_filled -> sp_point.
D4 proposal/search algorithms are not changed here; this is a clean score and
candidate-bank contract validation over the frozen multi-view bank.

D5_MVF(T) = 3 z_C(E_D5) + 4 G(T) + 2 z_C(E_rot) + 1 z_C(E_nn)
where G(T) = 2 * 0.5*(z_C(E_ND_obs)+z_C(E_ND_fill))
             + 0.5*(z_C(E_EC_obs)+z_C(E_EC_fill)).
The averages are after per-channel pool standardization and are NOT re-standardized.
This is algebraically identical to the historical 7-channel M_dual score:
3 zD5 + 4 z_raw_nd + 4 z_fill_nd + 2 z_raw_ec + 2 z_fill_ec + 2 z_rot + z_nn.
No GT in candidate/evidence selection; evaluator is separate offline.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.freereg_d4prior.d4prior_common import (
    D4PRIOR_VERSION, load_inference_manifest, pair_fingerprints, code_fingerprint,
    sha256_file, sha256_json, atomic_write_json, valid_T, read_json,
)
from experiments.freereg_multirep.multirep_common import (
    get_dataset_spec, load_proposal_rows, candidate_specs, candidate_Ts, pose_hash,
)

MVF_VERSION = 'mvf_d4d5_v1_20261222'
MVF_ARM = 'MVF_MAIN'
ZSCORE_STD_EPS = 1e-12
DEDUP_ATOL = 1e-9
WEIGHTS = dict(E_D5=3.0, G=4.0, E_rot=2.0, E_nn=1.0)
FAMILIES = ('E_D5', 'E_geo', 'E_rot', 'E_nn')
QUANTITIES = ('D5', 'raw.normal_dot', 'fill.normal_dot',
              'raw.edge_cd', 'fill.edge_cd', 'rot', 'nn')
VIEWS = dict(
    source=('S_dense', 'S_cache'),
    target=('T_obs', 'T_fill'),
    roles=dict(
        S_dense='dense source D1-D3 grid (multi-view geometry evidence)',
        S_cache='source 2500-pt cache (canonical continuous search/evidence)',
        T_obs='observed target z-buffer surface field (no fill)',
        T_fill='density-completed target field (canonical search/evidence)',
    ),
)
DATASET_EVIDENCE = {
    '7scenes': ROOT / 'output/freereg_d1d/multirep_evidence_7s_control.json',
    'scannet': ROOT / 'output/freereg_d1d/multirep_evidence_scannet.json',
}
DATASET_METRICS = {
    '7scenes': ROOT / 'output/freereg_d1d/allrep_candidate_metrics_7s.json',
    'scannet': ROOT / 'output/freereg_d1d/allrep_candidate_metrics_scannet.json',
}
SOURCE_ORDER = ('anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point')


def _strict_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def zscore_pool(v, pool_idx):
    x = np.asarray(v, dtype=np.float64)[np.asarray(pool_idx, dtype=np.int64)]
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError('invalid channel vector for zscore')
    mu = float(x.mean()); sd = float(x.std(ddof=0))
    if not np.isfinite(mu) or not np.isfinite(sd):
        raise ValueError('nonfinite zscore moments')
    if sd <= ZSCORE_STD_EPS:
        return np.zeros_like(x)
    return (x - mu) / sd


def _expected_pool_indices(Ts, atol=DEDUP_ATOL):
    kept = []; kept_T = []; out = []
    for i, T in enumerate(Ts):
        T = np.asarray(T, dtype=np.float64)
        if not valid_T(T):
            raise ValueError(f'invalid candidate T at {i}')
        hit = False
        for U in kept_T:
            if np.allclose(T, U, rtol=0.0, atol=float(atol)):
                hit = True; break
        if not hit:
            kept.append(i); kept_T.append(T); out.append(int(i))
    return out


def validate_evidence_row(er, maps, pid, scene, expected_n_pair_ids):
    if er.get('pair_id') != pid or er.get('scene') != scene:
        raise ValueError(f'{pid}: evidence identity/scene mismatch')
    n_raw = er.get('n_pool_raw'); n_unique = er.get('n_pool_unique')
    if not _strict_int(n_raw) or not _strict_int(n_unique):
        raise ValueError(f'{pid}: n_pool_raw/unique must strict ints')
    sources = er.get('sources'); ranks = er.get('ranks')
    ids = er.get('candidate_ids'); hashes = er.get('pose_hashes')
    for label, arr in (('sources', sources), ('ranks', ranks),
                       ('candidate_ids', ids), ('pose_hashes', hashes)):
        if not isinstance(arr, list) or len(arr) != int(n_raw):
            raise ValueError(f'{pid}: bad {label} length')
    if any(not isinstance(s, str) for s in sources):
        raise ValueError(f'{pid}: non-string source')
    if any(not _strict_int(r) for r in ranks):
        raise ValueError(f'{pid}: non-int rank')
    if any(not isinstance(h, str) or len(h) != 16 for h in hashes):
        raise ValueError(f'{pid}: bad pose_hashes')
    specs = candidate_specs(maps, pid)
    if len(specs) != int(n_raw):
        raise ValueError(f'{pid}: candidate_specs length mismatch')
    if list(zip(sources, ranks)) != [(s, int(r)) for s, r in specs]:
        raise ValueError(f'{pid}: source/rank order mismatch vs proposal maps')
    Ts = candidate_Ts(maps, pid)
    if len(Ts) != int(n_raw):
        raise ValueError(f'{pid}: candidate_Ts length mismatch')
    for i, (s, r) in enumerate(specs):
        exp_id = f'{pid}|{s}|r{int(r)}'
        if ids[i] != exp_id:
            raise ValueError(f'{pid}: candidate_id mismatch at {i}: {ids[i]!r} != {exp_id!r}')
        ph = pose_hash(Ts[i])
        if hashes[i] != ph:
            raise ValueError(f'{pid}: pose_hash mismatch at {i}')
    pool = er.get('pool_unique_indices')
    if not isinstance(pool, list) or len(pool) != int(n_unique) or len(pool) == 0:
        raise ValueError(f'{pid}: bad pool_unique_indices length')
    if any(not _strict_int(x) for x in pool):
        raise ValueError(f'{pid}: non-int pool index')
    if len(set(int(x) for x in pool)) != len(pool):
        raise ValueError(f'{pid}: duplicate pool indices')
    expected = _expected_pool_indices(Ts, atol=DEDUP_ATOL)
    if [int(x) for x in pool] != expected:
        raise ValueError(f'{pid}: pool_unique_indices does not match deterministic dedup')
    # channel lengths must match raw pool count
    if len(er.get('d5', [])) != int(n_raw):
        raise ValueError(f'{pid}: d5 length mismatch')
    for k in ('raw', 'fill'):
        if not isinstance(er.get(k), dict):
            raise ValueError(f'{pid}: missing {k} evidence')
        for c in ('normal_dot', 'edge_cd'):
            if len(er[k].get(c, [])) != int(n_raw):
                raise ValueError(f'{pid}: {k}.{c} length mismatch')
    for k in ('rot', 'nn'):
        if len(er.get(k, [])) != int(n_raw):
            raise ValueError(f'{pid}: {k} length mismatch')
    return int(n_raw), int(n_unique)


def load_validated_evidence(dataset):
    if dataset not in DATASET_EVIDENCE:
        raise ValueError('unknown dataset')
    ev_path = DATASET_EVIDENCE[dataset]
    ev = read_json(ev_path)
    meta = ev.get('meta') or {}
    manifest_path, rows = load_inference_manifest(dataset)
    man_sha = sha256_file(manifest_path)
    if meta.get('dataset') != dataset:
        raise ValueError('evidence dataset mismatch')
    if int(meta.get('n', -1)) != len(rows):
        raise ValueError('evidence n mismatch')
    if meta.get('inference_manifest_hash', {}).get('sha256') != man_sha:
        raise ValueError('evidence inference_manifest_hash mismatch current manifest')
    if meta.get('sources') != list(SOURCE_ORDER):
        raise ValueError('evidence sources list mismatch')
    if abs(float(meta.get('dedup_atol', -1)) - DEDUP_ATOL) > 1e-15:
        raise ValueError('evidence dedup_atol mismatch')
    maps = load_proposal_rows(dataset)
    ev_by = validate_evidence_rows(ev.get('rows'), rows, maps)
    return ev, ev_path, rows, maps, manifest_path, man_sha


def validate_evidence_rows(ev_rows, manifest_rows, maps):
    if not isinstance(ev_rows, list) or len(ev_rows) != len(manifest_rows):
        raise ValueError('evidence row count mismatch')
    ev_by = {}
    for r in ev_rows:
        if not isinstance(r, dict):
            raise ValueError('evidence row must be dict')
        pid = r.get('pair_id')
        if not isinstance(pid, str) or pid in ev_by:
            raise ValueError(f'duplicate/invalid evidence pair_id {pid!r}')
        ev_by[pid] = r
    ids = [r['pair_id'] for r in manifest_rows]
    if set(ev_by) != set(ids):
        raise ValueError('evidence pair set mismatch manifest')
    for r in manifest_rows:
        pid = r['pair_id']
        validate_evidence_row(ev_by[pid], maps, pid, r['scene'], ids)
    return ev_by


def compute_d5_mvf(row):
    pool = np.asarray(row['pool_unique_indices'], dtype=np.int64)
    z_d5 = zscore_pool(row['d5'], pool)
    z_nd_raw = zscore_pool(row['raw']['normal_dot'], pool)
    z_nd_fill = zscore_pool(row['fill']['normal_dot'], pool)
    z_ec_raw = zscore_pool(row['raw']['edge_cd'], pool)
    z_ec_fill = zscore_pool(row['fill']['edge_cd'], pool)
    z_rot = zscore_pool(row['rot'], pool)
    z_nn = zscore_pool(row['nn'], pool)
    zbar_nd = 0.5 * (z_nd_raw + z_nd_fill)
    zbar_ec = 0.5 * (z_ec_raw + z_ec_fill)
    G = 2.0 * zbar_nd + zbar_ec
    scores = (WEIGHTS['E_D5'] * z_d5 + WEIGHTS['G'] * G +
              WEIGHTS['E_rot'] * z_rot + WEIGHTS['E_nn'] * z_nn)
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite D5_MVF score')
    return dict(scores=scores, pool=pool, z_d5=z_d5, zbar_nd=zbar_nd,
                zbar_ec=zbar_ec, G=G, z_rot=z_rot, z_nn=z_nn,
                z_raw_nd=z_nd_raw, z_fill_nd=z_nd_fill,
                z_raw_ec=z_ec_raw, z_fill_ec=z_ec_fill)


def verify_algebra_equivalence(row):
    out = compute_d5_mvf(row)
    hist = (3.0 * out['z_d5'] + 4.0 * out['z_raw_nd'] + 4.0 * out['z_fill_nd'] +
            2.0 * out['z_raw_ec'] + 2.0 * out['z_fill_ec'] +
            2.0 * out['z_rot'] + 1.0 * out['z_nn'])
    return float(np.max(np.abs(out['scores'] - hist))) if len(hist) else 0.0


def reconstruct_T(maps, pid, source, rank):
    if source == 'anchor':
        if int(rank) != 0:
            raise ValueError(f'{pid}: anchor rank must be 0')
        return np.asarray(maps['anchor'][pid]['T'], dtype=np.float64)
    cs = maps[source][pid].get('candidates') or []
    matches = [c for c in cs if int(c.get('rank', -1)) == int(rank)]
    if len(matches) != 1:
        raise ValueError(f'{pid}: expected unique candidate source={source} rank={rank}')
    return np.asarray(matches[0]['T'], dtype=np.float64)


def select_row(row, maps):
    res = compute_d5_mvf(row)
    scores = res['scores']; pool = res['pool']
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite scores')
    bi = int(np.argmax(scores))
    raw_idx = int(pool[bi])
    src = str(row['sources'][raw_idx]); rank = int(row['ranks'][raw_idx])
    cid = row['candidate_ids'][raw_idx]
    T = reconstruct_T(maps, row['pair_id'], src, rank)
    if not valid_T(T):
        raise ValueError(f"invalid reconstructed T {row['pair_id']}")
    if pose_hash(T) != row['pose_hashes'][raw_idx]:
        raise ValueError(f"pose hash mismatch {row['pair_id']}")
    return dict(T=T, raw_pool_index=raw_idx, pool_rank=bi, source=src, rank=rank,
                candidate_id=cid, score=float(scores[bi]), n_candidates=int(len(pool)),
                components=dict(z_d5=float(res['z_d5'][bi]),
                                zbar_nd=float(res['zbar_nd'][bi]),
                                zbar_ec=float(res['zbar_ec'][bi]),
                                G=float(res['G'][bi]),
                                z_rot=float(res['z_rot'][bi]),
                                z_nn=float(res['z_nn'][bi])))


def build_pose_doc(dataset):
    t0 = time.perf_counter()
    ev, ev_path, rows, maps, manifest_path, man_sha = load_validated_evidence(dataset)
    ev_by = {r['pair_id']: r for r in ev['rows']}
    code_fp, _ = code_fingerprint()
    out_rows = []; fp_pairs = []
    max_alg = 0.0; mismatch = 0
    for r in rows:
        pid = r['pair_id']; er = ev_by[pid]
        diff = verify_algebra_equivalence(er)
        max_alg = max(max_alg, diff)
        if diff > 1e-10:
            raise ValueError(f'{pid}: algebra equivalence difference {diff}')
        sel = select_row(er, maps)
        old = er['selections']['pool_unique']['M_dual']
        if int(old['pool_index']) != int(sel['raw_pool_index']) or old.get('candidate_id') != sel['candidate_id']:
            mismatch += 1
        fpr = pair_fingerprints(dataset, r, man_sha)
        out_rows.append(dict(
            pair_id=pid, scene=r.get('scene'), status='ok', T=sel['T'].tolist(),
            arm=MVF_ARM, selected_index=sel['raw_pool_index'], selected_source=sel['source'],
            selected_rank=sel['rank'], selected_candidate_id=sel['candidate_id'],
            selected_score=sel['score'], n_candidates=sel['n_candidates'],
            components=sel['components'], input_fingerprint=fpr['input_fingerprint'],
            code_fingerprint=code_fp,
        ))
        fp_pairs.append([pid, fpr['input_fingerprint']])
    if mismatch:
        raise ValueError(f'{dataset}: D5_MVF vs historical M_dual selection mismatch {mismatch}')
    n = len(rows)
    spec = get_dataset_spec(dataset)
    proposal_hashes = {k: sha256_file(v[0]) for k, v in spec['proposal_files'].items()}
    meta = dict(
        architecture='MVF-D4D5', architecture_version=MVF_VERSION, arm=MVF_ARM,
        dataset=dataset, manifest=str(Path(manifest_path).resolve()),
        manifest_sha256=man_sha, n_manifest=n, n_selected=n, n_processed=n,
        n_success=n, n_errors=0, n_missing=0, complete=True, subset=False,
        allow_complete=True, inference_only=True, gt_read=False,
        code_fingerprint=code_fp, row_fingerprints_sha256=sha256_json(fp_pairs),
        wall_s=float(time.perf_counter() - t0), n_reused=0, n_new=n, jobs=0,
        evidence_source=str(ev_path), evidence_sha256=sha256_file(ev_path),
        proposal_hashes=proposal_hashes,
        views=dict(source=list(VIEWS['source']), target=list(VIEWS['target']),
                   roles=dict(VIEWS['roles'])),
        d5_families=dict(E_D5=3.0, G=4.0, E_rot=2.0, E_nn=1.0,
                         G_definition='2*0.5*(z_ND_obs+z_ND_fill)+0.5*(z_EC_obs+z_EC_fill)',
                         zscore='pool population ddof=0; std<=1e-12 -> zeros',
                         standardized_quantities=list(QUANTITIES),
                         note='four semantic families; seven underlying standardized quantities; means are post-z not re-standardized'),
        candidate_contract=dict(order=list(SOURCE_ORDER),
                                anchor_note='separate canonical continuous initial solution path (not claimed to be a D4 cache top1)',
                                dedup='first occurrence, rtol=0, atol=1e-9',
                                verified_rows=n),
        equivalence=dict(checked_pairs=n, historical_mismatch=mismatch,
                         algebra_max_abs_diff=float(max_alg),
                         note='D5_MVF algebraically equal to expanded 7-channel score; max diff measured, not bitwise claim'),
    )
    return dict(meta=meta, rows=out_rows)


def write_pose_doc(dataset, out_path):
    doc = build_pose_doc(dataset)
    atomic_write_json(out_path, doc, indent=1)
    print(f'WROTE MVF-D4D5 poses {dataset} n={len(doc["rows"])} out={out_path}', flush=True)
    return doc
