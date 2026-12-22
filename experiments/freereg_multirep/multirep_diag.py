"""StructBank-MEV multi-representation proposal/evidence diagnostic (7Scenes/ScanNet).

Phase 1: one worker per pair receives only sanitized inference fields
(image_file/cloud_file/target_cloud/scene); GT fields are never passed to
scoring/selection helpers. Workers score frozen multi-representation proposals
with existing frozen continuous evidence (D5, FixedSourceViewObjective
raw/filled target fields, D1-A rot kernel, nn_abs), build candidate sets and
compute ALL pre-registered selections (current_bank14 / bank_b14_rr4 /
pool_unique x six formulas). The parent parses manifest metadata (pair ids/
scenes) and frozen proposal files; GT metric caches and evaluation archives
are NOT loaded by Phase 1 or by --limit mode.

Phase 2 runs only after Phase-1 evidence+selections have been saved; it loads
offline GT-derived allrep_candidate_metrics_7s.json and evaluates saved
selections by strict candidate-id/pose-hash join. GT is never used to choose a
candidate. No training/threshold/refinement.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import get_K, paths
from experiments.freereg_swapview.anchor_d5_selector import (
    make_d5_objectives, candidate_rotvec_translation, D5_SG, D5_ST,
    _valid_se3,
)
from experiments.freereg_swapview.d1a_rotation_selector import (
    load_rotation_normals, rotation_evidence_scores,
)
from experiments.freereg_d1d.d1d_multievidence_selector import (
    D1D_SOURCE_REP, D1D_DEDUP_ATOL, D1D_ZSCORE_STD_EPS,
    load_nn_sample, _nn_scores_with_tree, zscore_candidates,
    build_fixed_budget_bank,
)
from experiments.freereg_swapview.structure_representations import (
    build_representation_inputs,
)
from experiments.freereg_multirep.multirep_common import (
    get_dataset_spec, dataset_manifest_rows, load_inference_manifest, sha256_file,
    pose_hash, load_proposal_rows, candidate_specs, candidate_Ts,
)

GBASE = ROOT / 'output/freereg_d1d'
ALLREP_METRICS = GBASE / 'allrep_candidate_metrics_7s.json'
EVIDENCE_OUT = GBASE / 'multirep_evidence_7s.json'
SUMMARY_OUT = GBASE / 'multirep_diagnosis_summary.json'
_DATASET = '7scenes'

D5_SEARCH_WEIGHT = 0.05
BANK_SLOTS = 13
COMPONENT_KEYS = ('normal_dot', 'edge_cd', 'edge_term', 'depth_corr',
                  'depth_term', 'normal_term', 'score', 'support_edge',
                  'support_depth', 'support_normal')
STREAM_ORDER = ('d4', 'sp_raw', 'sp_filled', 'sp_point')
FORMULA_NAMES = ('M_raw5', 'M_fill5', 'M_dual_avg', 'M_dual',
                 'M_raw5_geomx2', 'M_raw_nd', 'M_fill_nd')
PRIOR_FORMULA_NAMES = ('M_raw5', 'M_fill5', 'M_dual_avg', 'M_dual',
                       'M_raw_nd', 'M_fill_nd')
CANDIDATE_SET_NAMES = ('current_bank14', 'bank_b14_rr4', 'pool_unique')
SELECTOR_VERSION = 'multirep_diag_control_scannet_20261221'
REPRO_TOL = 1e-9
_PROPOSALS = None
_WORK = None

FROZEN_REFS = {
    '7scenes': dict(
        n_pairs=2629,
        default=dict(RR=0.4641916415121596, RRE_mean=6.399527139830122,
                     RRE_median=4.486135669613754, RTE_mean=0.19096631022938285,
                     RTE_median=0.15522161549337232, bad_pose_rate=0.7300973237067412,
                     bad_pose_total=1832, n_valid_pairs=2629),
        da3=dict(RR=0.5165937284327083, RRE_mean=7.643392521887294,
                 RRE_median=5.284637807779201, RTE_mean=0.21664325212235583,
                 RTE_median=0.16297247417952596, bad_pose_rate=0.7138756109387739,
                 bad_pose_total=1729, n_valid_pairs=2629),
        raw=dict(RR=0.3978447007285696, RRE_mean=10.659834537254653,
                 RRE_median=7.114686969625545, RTE_mean=0.2844629004871469,
                 RTE_median=0.19920212310301647, bad_pose_rate=0.7721930863745256,
                 bad_pose_total=1839, n_valid_pairs=2629)),
    'scannet': dict(
        n_pairs=551,
        default=dict(RR=0.7079392679285567, RRE_mean=4.678129520904376,
                     RRE_median=2.579162643638313, RTE_mean=0.14223293024517927,
                     RTE_median=0.10472240054553235, bad_pose_rate=0.4471695643479212,
                     bad_pose_total=253, n_valid_pairs=551),
        da3=dict(RR=0.6217875911477679, RRE_mean=4.854876350097952,
                 RRE_median=3.4708364740518967, RTE_mean=0.18150064213509645,
                 RTE_median=0.13337746698760727, bad_pose_rate=0.5724425189255399,
                 bad_pose_total=330, n_valid_pairs=551),
        raw=dict(RR=0.5246400472667363, RRE_mean=6.5936894757483575,
                 RRE_median=4.378403115958364, RTE_mean=0.23731758956719712,
                 RTE_median=0.17250468148291337, bad_pose_rate=0.6389853632941883,
                 bad_pose_total=357, n_valid_pairs=551)),
}


def _sanitized_rows(man, dataset='7scenes'):
    keys = ['image_file', 'cloud_file', 'target_cloud']
    if dataset != '7scenes':
        keys.append('intrinsics')
    return {pid: {k: r[k] for k in keys if k in r} for pid, r in man.items()}


def _sanitized_proposals(maps):
    """Pass only proposal identity + SE(3) to selector; strip archived score/eval fields."""
    out = {}
    for src, m in maps.items():
        out[src] = {}
        for pid, r in m.items():
            rec = {'pair_id': pid}
            if 'T' in r:
                rec['T'] = r['T']
            if 'candidates' in r:
                rec['candidates'] = [{'T': c['T']} for c in r['candidates']]
            out[src][pid] = rec
    return out


def pose_dedup_lists(specs, Ts, atol=D1D_DEDUP_ATOL):
    """Global numeric dedup in raw pool order; first occurrence retained."""
    Ts = np.asarray(Ts, float)
    if len(Ts) != len(specs):
        raise ValueError('Ts/specs length mismatch')
    for i in range(len(Ts)):
        if not _valid_se3(Ts[i]):
            raise ValueError(f'invalid SE(3) candidate at index {i}')
    kept = []; kept_T = []; dup_of = [None] * len(Ts)
    for i, T in enumerate(Ts):
        hit = None
        for k, idx in enumerate(kept):
            if np.allclose(T, kept_T[k], rtol=0.0, atol=float(atol)):
                hit = int(idx); break
        if hit is None:
            kept.append(i); kept_T.append(T)
        else:
            dup_of[i] = hit
    return kept, dup_of


def build_roundrobin_bank(specs, Ts, n_slots=BANK_SLOTS,
                          dedup_atol=D1D_DEDUP_ATOL, candidate_ids=None):
    """anchor + rank-interleaved unique proposals from 4 streams."""
    if Ts is None:
        raise ValueError('Ts required for numeric dedup contract')
    Ts = np.asarray(Ts, float)
    if len(Ts) != len(specs):
        raise ValueError('Ts/specs length mismatch')
    per_source = {s: [] for s in ('anchor',) + STREAM_ORDER}
    for i, (src, rank) in enumerate(specs):
        if src not in per_source:
            raise ValueError(f'unknown proposal source {src!r}')
        per_source[src].append((int(rank), i))
    for s in per_source:
        per_source[s].sort()
    if len(per_source['anchor']) != 1:
        raise ValueError('expected exactly one anchor candidate')
    anchor_idx = int(per_source['anchor'][0][1])
    if candidate_ids is None:
        candidate_ids = [f'{src}:r{int(rank)}' for src, rank in specs]
    if len(candidate_ids) != len(specs):
        raise ValueError('candidate_ids/specs length mismatch')
    for i in range(len(Ts)):
        if not _valid_se3(Ts[i]):
            raise ValueError(f'invalid SE(3) candidate at index {i}')
    retained = [anchor_idx]; kept_T = [Ts[anchor_idx]]; dup_skipped = []
    pos = {s: 0 for s in STREAM_ORDER}
    while len(retained) - 1 < int(n_slots):
        added = False
        for s in STREAM_ORDER:
            if len(retained) - 1 >= int(n_slots):
                break
            if pos[s] >= len(per_source[s]):
                continue
            _, idx = per_source[s][pos[s]]; pos[s] += 1; added = True
            T = Ts[idx]; hit = None
            for k, K in enumerate(kept_T):
                if np.allclose(T, K, rtol=0.0, atol=float(dedup_atol)):
                    hit = retained[k]; break
            if hit is not None:
                dup_skipped.append(dict(candidate_index=int(idx),
                                        duplicate_of_index=int(hit),
                                        duplicate_of_id=candidate_ids[int(hit)]))
                continue
            retained.append(int(idx)); kept_T.append(T)
        if not added:
            break
    stream_counts = Counter(specs[i][0] for i in retained if specs[i][0] != 'anchor')
    return dict(
        retained_indices=[int(i) for i in retained],
        retained_ids=[candidate_ids[int(i)] for i in retained],
        n_slots_requested=int(n_slots),
        n_retained_proposals=int(len(retained) - 1),
        slots_by_stream={s: int(stream_counts.get(s, 0)) for s in STREAM_ORDER},
        duplicate_skipped=dup_skipped,
        underfill=bool(len(retained) < 1 + int(n_slots)),
    )


def build_current_bank_from_proposals(maps, pid):
    """Derive archived default bank (anchor+D4+SPraw) solely from frozen files."""
    anchor_T = np.asarray(maps['anchor'][pid]['T'], float)
    d4_Ts = [np.asarray(c['T'], float) for c in maps['d4'][pid]['candidates']]
    raw_Ts = [np.asarray(c['T'], float) for c in maps['sp_raw'][pid]['candidates']]
    bank = build_fixed_budget_bank(anchor_T, d4_Ts, raw_Ts)
    return dict(retained_indices=[int(i) for i in bank['bank_pool_indices']],
                retained_roles=list(bank['roles']),
                retained_sources=list(bank['sources']),
                retained_ranks=[int(r) for r in bank['ranks']],
                n_slots_requested=int(13),
                n_retained_proposals=int(bank['n_retained_proposals']),
                underfill=bool(bank['underfill']))


def _sanitize_component(c, tname):
    if 'normal_dot' not in c:
        raise ValueError(f'missing normal_dot for {tname}')
    n = len(np.asarray(c['normal_dot'], float).reshape(-1))
    out = {}
    for k in COMPONENT_KEYS:
        if k not in c:
            raise ValueError(f'missing component {k} for {tname}')
        arr = np.asarray(c[k], float).reshape(-1)
        if len(arr) != n:
            raise ValueError(f'bad component shape {k} for {tname}')
        if not np.isfinite(arr).all():
            raise ValueError(f'nonfinite component {k} for {tname}')
        out[k] = [float(x) for x in arr]
    return out


def _score_one(pid):
    """Phase-1 GT-free scoring + all pre-registered selection for one pair."""
    t_all = time.perf_counter()
    row = _WORK['rows'][pid]
    timing = {}
    t0 = time.perf_counter()
    K = np.asarray(get_K(_DATASET, row), float)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or
            K[0, 0] <= 0 or K[1, 1] <= 0):
        raise ValueError(f'{pid}: invalid camera intrinsics')
    pp = paths(_DATASET, row)
    dpath = pp['source_da3']
    Ds = np.load(dpath).astype(np.float32)
    Q = np.load(row['target_cloud']).astype(np.float64)
    if Ds.ndim != 2 or Q.ndim != 2 or Q.shape[1] != 3 or len(Q) == 0:
        raise ValueError(f'{pid}: bad Ds/Q shape')
    if not np.isfinite(Q).all():
        raise ValueError(f'{pid}: nonfinite target cloud')
    H, W = Ds.shape
    specs = candidate_specs(_PROPOSALS, pid)
    Ts = candidate_Ts(_PROPOSALS, pid)
    if len(Ts) != len(specs):
        raise ValueError(f'{pid}: Ts/specs length mismatch')
    for i, T in enumerate(Ts):
        if not _valid_se3(T):
            raise ValueError(f'{pid}: invalid SE(3) candidate {i}')
    candidate_ids = [f'{pid}|{s}|r{int(r)}' for s, r in specs]
    pose_hashes = [pose_hash(T) for T in Ts]
    pool_unique_idx, dup_of = pose_dedup_lists(specs, Ts)
    bank_meta = build_roundrobin_bank(specs, Ts, candidate_ids=candidate_ids)
    bank_idx = bank_meta['retained_indices']
    current_meta = build_current_bank_from_proposals(_PROPOSALS, pid)
    current_idx = current_meta['retained_indices']
    timing['load_inputs_sec'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    obj_raw, _ = build_representation_inputs(
        Ds, Q, K, H, W, source_rep=D1D_SOURCE_REP, target_rep='raw_target_field')
    timing['raw_target_build_sec'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    c_raw = obj_raw.score_components(Ts)
    timing['raw_target_score_fullpool_sec'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    c_raw_bank = obj_raw.score_components(Ts[bank_idx])
    timing['raw_target_score_bank14_sec'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    obj_fill, _ = build_representation_inputs(
        Ds, Q, K, H, W, source_rep=D1D_SOURCE_REP, target_rep='filled_target_field')
    timing['filled_target_build_sec'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    c_fill = obj_fill.score_components(Ts)
    timing['filled_target_score_fullpool_sec'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    c_fill_bank = obj_fill.score_components(Ts[bank_idx])
    timing['filled_target_score_bank14_sec'] = time.perf_counter() - t0
    raw = _sanitize_component(c_raw, 'raw_target_field')
    fill = _sanitize_component(c_fill, 'filled_target_field')
    for cname, full_c, bank_c in (('raw', c_raw, c_raw_bank), ('fill', c_fill, c_fill_bank)):
        for k in COMPONENT_KEYS:
            a = np.asarray(full_c[k], float)[bank_idx]
            b = np.asarray(bank_c[k], float)
            if not np.allclose(a, b, atol=REPRO_TOL, rtol=0.0):
                raise ValueError(f'{pid}: bank replay mismatch {cname}.{k}')

    t0 = time.perf_counter()
    os_, sel_ = make_d5_objectives(_DATASET, row)
    X = candidate_rotvec_translation(Ts)
    s_search = np.asarray(os_.score_batch(X, sg=D5_SG, st=D5_ST), float).reshape(-1)
    s_sel = np.asarray(sel_.score_batch(X, sg=D5_SG, st=D5_ST), float).reshape(-1)
    d5 = s_sel + D5_SEARCH_WEIGHT * s_search
    if len(d5) != len(Ts) or not np.isfinite(d5).all():
        raise ValueError(f'{pid}: bad D5 scores')
    timing['d5_load_and_fullpool_sec'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    Xb = candidate_rotvec_translation(Ts[bank_idx])
    d5_b = (sel_.score_batch(Xb, sg=D5_SG, st=D5_ST) +
            D5_SEARCH_WEIGHT * os_.score_batch(Xb, sg=D5_SG, st=D5_ST))
    if not np.allclose(np.asarray(d5_b, float), np.asarray(d5, float)[bank_idx], atol=REPRO_TOL, rtol=0.0):
        raise ValueError(f'{pid}: D5 bank replay mismatch')
    timing['d5_score_bank14_sec'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    normals = load_rotation_normals(_DATASET, row)
    rot = np.asarray(rotation_evidence_scores(
        Ts, normals['ns'], normals['ws'], normals['nt'], normals['wt']), float)
    if len(rot) != len(Ts) or not np.isfinite(rot).all():
        raise ValueError(f'{pid}: bad rot scores')
    timing['rot_load_and_fullpool_sec'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    rot_b = rotation_evidence_scores(Ts[bank_idx], normals['ns'], normals['ws'],
                                     normals['nt'], normals['wt'])
    if not np.allclose(np.asarray(rot_b, float), rot[bank_idx], atol=REPRO_TOL, rtol=0.0):
        raise ValueError(f'{pid}: rot bank replay mismatch')
    timing['rot_score_bank14_sec'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    nsamp = load_nn_sample(_DATASET, row)
    tree = cKDTree(nsamp['Qt'])
    nn = np.asarray(_nn_scores_with_tree(Ts, nsamp, tree), float)
    if len(nn) != len(Ts) or not np.isfinite(nn).all():
        raise ValueError(f'{pid}: bad nn scores')
    timing['nn_load_tree_fullpool_sec'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    nn_b = _nn_scores_with_tree(Ts[bank_idx], nsamp, tree)
    if not np.allclose(np.asarray(nn_b, float), nn[bank_idx], atol=REPRO_TOL, rtol=0.0):
        raise ValueError(f'{pid}: nn bank replay mismatch')
    timing['nn_score_bank14_sec'] = time.perf_counter() - t0

    # Phase-1 selections: all sets x formulas computed now without any GT metrics
    t0 = time.perf_counter()
    rec = dict(d5=[float(x) for x in d5], rot=[float(x) for x in rot],
               nn=[float(x) for x in nn], raw=raw, fill=fill)
    set_map = dict(current_bank14=current_idx, bank_b14_rr4=bank_idx,
                   pool_unique=pool_unique_idx)
    selections = {}
    for set_name in CANDIDATE_SET_NAMES:
        idx = set_map[set_name]
        selections[set_name] = {}
        for formula in FORMULA_NAMES:
            j = select_candidate(rec, idx, formula)
            selections[set_name][formula] = dict(
                pool_index=int(j), candidate_id=candidate_ids[int(j)],
                pose_hash=pose_hashes[int(j)], source=specs[int(j)][0],
                rank=int(specs[int(j)][1]))
    timing['selection_combine_sec'] = time.perf_counter() - t0
    timing['total_sec'] = time.perf_counter() - t_all
    return dict(
        pair_id=pid, scene=row.get('scene'),
        sources=[s for s, _ in specs], ranks=[int(r) for _, r in specs],
        candidate_ids=candidate_ids, pose_hashes=pose_hashes,
        n_pool_raw=len(specs), n_pool_unique=len(pool_unique_idx),
        pool_unique_indices=[int(i) for i in pool_unique_idx],
        duplicate_of=[None if x is None else candidate_ids[int(x)] for x in dup_of],
        duplicate_of_index=[None if x is None else int(x) for x in dup_of],
        current_bank14=current_meta, bank_b14_rr4=bank_meta,
        selections=selections,
        d5=[float(x) for x in d5], rot=[float(x) for x in rot],
        nn=[float(x) for x in nn], raw=raw, fill=fill,
        timing={k: float(v) for k, v in timing.items()})


def _init_worker(sanitized_rows):
    global _WORK
    _WORK = {'rows': sanitized_rows}


def zscore(x):
    return zscore_candidates(x, eps=D1D_ZSCORE_STD_EPS)


def formula_score(rec, indices, name):
    """Continuous formula on one candidate subset; returns score vector."""
    idx = np.asarray(indices, int)
    if idx.ndim != 1 or len(idx) == 0:
        raise ValueError('empty/invalid candidate subset')
    def z(a):
        return zscore(np.asarray(a, float)[idx])
    raw = rec['raw']; fill = rec['fill']
    if name == 'M_raw5':
        sc = (3*z(rec['d5']) + 4*z(raw['normal_dot']) + 2*z(raw['edge_cd']) +
              2*z(rec['rot']) + 1*z(rec['nn']))
    elif name == 'M_fill5':
        sc = (3*z(rec['d5']) + 4*z(fill['normal_dot']) + 2*z(fill['edge_cd']) +
              2*z(rec['rot']) + 1*z(rec['nn']))
    elif name == 'M_dual_avg':
        sc = 0.5 * formula_score(rec, idx, 'M_raw5') + 0.5 * formula_score(rec, idx, 'M_fill5')
        return sc
    elif name == 'M_dual':
        sc = (3*z(rec['d5']) + 4*z(raw['normal_dot']) + 4*z(fill['normal_dot']) +
              2*z(raw['edge_cd']) + 2*z(fill['edge_cd']) + 2*z(rec['rot']) +
              1*z(rec['nn']))
    elif name == 'M_raw5_geomx2':
        sc = (3*z(rec['d5']) + 8*z(raw['normal_dot']) + 4*z(raw['edge_cd']) +
              2*z(rec['rot']) + 1*z(rec['nn']))
    elif name == 'M_raw_nd':
        sc = z(raw['normal_dot'])
    elif name == 'M_fill_nd':
        sc = z(fill['normal_dot'])
    else:
        raise ValueError(f'unknown formula {name!r}')
    sc = np.asarray(sc, float)
    if len(sc) != len(idx) or not np.isfinite(sc).all():
        raise ValueError('nonfinite formula score')
    return sc


def select_candidate(rec, indices, name):
    sc = formula_score(rec, indices, name)
    return int(indices[int(np.argmax(sc))])


def _metrics_macro(rows_sel, scene_map):
    """AGENTS v2 fixed-denominator scene-macro summary."""
    by_scene = defaultdict(list)
    for pid, m in rows_sel.items():
        by_scene[scene_map[pid]].append(m)
    per_scene = []
    any_missing_valid = False
    for sc in sorted(by_scene):
        ms = by_scene[sc]
        rr = []; bad = []; rres = []; rtes = []; n_valid = 0
        for m in ms:
            rre = m.get('RRE'); rte = m.get('RTE')
            pv = m.get('pose_valid', True)
            if pv is False or rre is None or rte is None:
                valid = False
            else:
                try:
                    valid = bool(np.isfinite(float(rre)) and np.isfinite(float(rte)))
                except Exception:
                    valid = False
            if not valid:
                rr.append(0.0); bad.append(1.0)
                continue
            n_valid += 1
            rr.append(1.0 if int(m['RR']) == 1 else 0.0)
            bad.append(1.0 if (float(rre) >= 5.0 or float(rte) >= 0.1) else 0.0)
            rres.append(float(rre)); rtes.append(float(rte))
        if n_valid == 0:
            any_missing_valid = True
            rre_mean = rre_med = rte_mean = rte_med = None
        else:
            rre_mean = float(np.mean(rres)); rre_med = float(np.median(rres))
            rte_mean = float(np.mean(rtes)); rte_med = float(np.median(rtes))
        per_scene.append(dict(scene=sc, n=len(ms), n_valid=n_valid,
                              RR=float(np.mean(rr)), RRE_mean=rre_mean,
                              RRE_median=rre_med, RTE_mean=rte_mean,
                              RTE_median=rte_med, bad_pose_rate=float(np.mean(bad)),
                              bad_pose_total=int(sum(bad))))
    def mac(k):
        vals = [x[k] for x in per_scene]
        if any(v is None for v in vals):
            return None
        return float(np.mean(vals))
    n_valid_total = int(sum(x['n_valid'] for x in per_scene))
    return dict(n=len(rows_sel), n_scenes=len(per_scene),
                n_valid_pairs=n_valid_total,
                n_invalid_pairs=int(len(rows_sel) - n_valid_total),
                IR=None, FMR=None, IR_FMR_note='not_applicable_pose_only',
                RR=mac('RR'), RRE_mean=mac('RRE_mean'), RRE_median=mac('RRE_median'),
                RTE_mean=mac('RTE_mean'), RTE_median=mac('RTE_median'),
                bad_pose_rate=mac('bad_pose_rate'),
                bad_pose_total=int(sum(x['bad_pose_total'] for x in per_scene)),
                any_scene_without_valid_pose=bool(any_missing_valid),
                per_scene=per_scene)


def _selected_metric(met_rec, idx):
    """Normalize one cached columnar candidate metric record."""
    idx = int(idx)
    try:
        rr = int(met_rec['RR'][idx]); rre = met_rec['RRE'][idx]; rte = met_rec['RTE'][idx]
    except Exception:
        return dict(RR=0, RRE=None, RTE=None, pose_valid=False)
    if rre is None or rte is None:
        return dict(RR=0, RRE=None, RTE=None, pose_valid=False)
    try:
        ok = bool(np.isfinite(float(rre)) and np.isfinite(float(rte)))
    except Exception:
        ok = False
    if not ok:
        return dict(RR=0, RRE=None, RTE=None, pose_valid=False)
    return dict(RR=int(rr), RRE=float(rre), RTE=float(rte), pose_valid=True)


def _oracle_block(met_rec, idx):
    """Columnar metrics cache schema -> oracle coverage flags on idx."""
    idx = list(idx)
    vals = [_selected_metric(met_rec, i) for i in idx]
    rr = np.array([1 if (v['pose_valid'] and v['RR'] == 1) else 0 for v in vals], int)
    rres = np.array([v['RRE'] for v in vals if v['pose_valid']], float)
    rtes = np.array([v['RTE'] for v in vals if v['pose_valid']], float)
    if len(rres) == 0:
        return dict(pool_n=len(idx), n_valid=0, oracle_RR1=0, oracle_RRE_lt5=0,
                    oracle_RTE_lt01=0, oracle_both5=0, min_RRE=None, min_RTE=None)
    both = (rres < 5.0) & (rtes < 0.1)
    return dict(pool_n=len(idx), n_valid=int(len(rres)),
                oracle_RR1=int(rr.max() == 1 if len(rr) else 0),
                oracle_RRE_lt5=int((rres < 5.0).any()),
                oracle_RTE_lt01=int((rtes < 0.1).any()),
                oracle_both5=int(both.any()),
                min_RRE=float(rres.min()), min_RTE=float(rtes.min()))


def paired_profile(sel_a, sel_b, scene_map):
    """Per-scene RR paired repairs/regressions and exact macro delta identity."""
    by_scene = defaultdict(lambda: {'repairs': 0, 'regressions': 0,
                                    'common_success': 0, 'common_fail': 0, 'n': 0})
    for pid in sel_a:
        sc = scene_map[pid]
        a = int(sel_a[pid]['RR']); b = int(sel_b[pid]['RR'])
        d = by_scene[sc]; d['n'] += 1
        if a == 0 and b == 1: d['repairs'] += 1
        if a == 1 and b == 0: d['regressions'] += 1
        if a == 1 and b == 1: d['common_success'] += 1
        if a == 0 and b == 0: d['common_fail'] += 1
    per_scene = []; delta_terms = []
    for sc in sorted(by_scene):
        d = by_scene[sc]
        delta = float(d['repairs'] - d['regressions']) / float(d['n'])
        delta_terms.append(delta)
        per_scene.append(dict(scene=sc, n=d['n'], repairs=d['repairs'],
                              regressions=d['regressions'],
                              common_success=d['common_success'],
                              common_fail=d['common_fail'], delta_RR=delta))
    delta_macro = float(np.mean(delta_terms)) if delta_terms else None
    ra = np.mean([np.mean([sel_a[p]['RR'] for p in sel_a if scene_map[p] == sc])
                  for sc in sorted(by_scene)]) if by_scene else None
    rb = np.mean([np.mean([sel_b[p]['RR'] for p in sel_b if scene_map[p] == sc])
                  for sc in sorted(by_scene)]) if by_scene else None
    delta_summary = float(rb - ra) if ra is not None else None
    if delta_macro is not None and abs(delta_macro - delta_summary) > 1e-12:
        raise ValueError('paired RR identity mismatch')
    ma = _metrics_macro(sel_a, scene_map)
    mb = _metrics_macro(sel_b, scene_map)
    delta_metrics = _metric_deltas(mb, ma)
    return dict(repairs_total=int(sum(x['repairs'] for x in per_scene)),
                regressions_total=int(sum(x['regressions'] for x in per_scene)),
                delta_RR_macro=delta_macro,
                delta_RR_macro_from_summary=delta_summary,
                identity_error=(0.0 if delta_macro is None else abs(delta_macro - delta_summary)),
                delta_metrics=delta_metrics,
                per_scene=per_scene)


COMPARE_METRIC_KEYS = ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                       'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs')


def _metric_deltas(a, b):
    """Full metric differences a - b; None if either side is unavailable."""
    out = {}
    for k in COMPARE_METRIC_KEYS:
        va = a.get(k) if isinstance(a, dict) else None
        vb = b.get(k) if isinstance(b, dict) else None
        if va is None or vb is None:
            out[k] = None
        else:
            try:
                out[k] = float(va) - float(vb)
            except (TypeError, ValueError):
                out[k] = None
    return out


def validate_metrics_cache_row(pid, mt):
    """Validate one cached row; protocol-valid invalid poses have RR=0 and null RRE/RTE."""
    if not isinstance(mt, dict):
        raise ValueError(f'{pid}: metrics cache row must be dict')
    for k in ('names', 'candidate_ids', 'pose_hashes', 'RR', 'RRE', 'RTE'):
        if k not in mt or not isinstance(mt[k], (list, tuple)):
            raise ValueError(f'{pid}: metrics cache missing list {k}')
    n = len(mt['names'])
    if (n != len(mt['candidate_ids']) or n != len(mt['pose_hashes']) or
            n != len(mt['RR']) or n != len(mt['RRE']) or n != len(mt['RTE'])):
        raise ValueError(f'{pid}: metrics cache column length mismatch')
    # candidate identity is pair_id|stream|rank (unique); pose_hash may repeat across streams
    if len(set(mt['candidate_ids'])) != n:
        raise ValueError(f'{pid}: duplicate candidate identity in metrics cache')
    for i, rr in enumerate(mt['RR']):
        if isinstance(rr, bool) or not isinstance(rr, (int, np.integer)) or int(rr) not in (0, 1):
            raise ValueError(f'{pid}: RR[{i}] is not binary')
        rre = mt['RRE'][i]; rte = mt['RTE'][i]
        if rre is None or rte is None:
            # protocol invalid pose: both must be null and RR must be 0
            if not (rre is None and rte is None and int(rr) == 0):
                raise ValueError(f'{pid}: malformed invalid pose metric at index {i}')
            continue
        try:
            rref = float(rre); rtef = float(rte)
        except (TypeError, ValueError):
            raise ValueError(f'{pid}: nonnumeric cached RRE/RTE at index {i}')
        if not (np.isfinite(rref) and np.isfinite(rtef)) or rref < 0 or rtef < 0:
            raise ValueError(f'{pid}: invalid cached RRE/RTE at index {i}')
    return True


def validate_metrics_cache_schema(met_map, ids):
    """Apply row-level schema validation across all fixed-manifest pairs."""
    for pid in ids:
        if pid not in met_map:
            raise ValueError(f'{pid}: missing metrics cache row')
        validate_metrics_cache_row(pid, met_map[pid])
    return True


def validate_metrics_provenance(meta, expected):
    """Strict provenance comparison; mismatches abort."""
    if not isinstance(meta, dict):
        raise ValueError('metrics cache missing meta provenance')
    for key in ('manifest_hash', 'proposal_hashes', 'evaluator_version',
                'evaluator_files_sha256', 'pose_convention'):
        if key not in meta:
            raise ValueError(f'metrics provenance missing {key}')
    if meta['manifest_hash'] != expected['manifest_hash']:
        raise ValueError('metrics manifest_hash mismatch')
    if meta['proposal_hashes'] != expected['proposal_hashes']:
        raise ValueError('metrics proposal_hashes mismatch')
    if meta['evaluator_version'] != expected['evaluator_version']:
        raise ValueError('metrics evaluator_version mismatch')
    if meta['evaluator_files_sha256'] != expected['evaluator_files_sha256']:
        raise ValueError('metrics evaluator_files_sha256 mismatch')
    if meta['pose_convention'] != expected['pose_convention']:
        raise ValueError('metrics pose_convention mismatch')
    return True


def membership_representatives(candidate_ids, duplicate_of, current_idx, pool_idx):
    """Map current-bank raw ids to global pool representative ids; check subset."""
    pool_ids = set(candidate_ids[i] for i in pool_idx)
    reps = []
    for i in current_idx:
        cid = candidate_ids[i]
        rep = cid if cid in pool_ids else duplicate_of[i]
        if rep is None or rep not in pool_ids:
            raise ValueError(f'current candidate {cid} not represented in pool_unique')
        reps.append(rep)
    return reps


def _archive_cost_summary(dataset='7scenes'):
    out = {}
    files = get_dataset_spec(dataset)['proposal_files']
    try:
        f_anchor, key_anchor = files['anchor']
        anc = json.load(open(f_anchor))[key_anchor]
        vals = [float(r.get('time_s')) for r in anc if r.get('time_s') is not None]
        out['anchor'] = dict(source=str(f_anchor), n_timed=len(vals),
                             mean_s=(float(np.mean(vals)) if vals else None),
                             sum_s=(float(np.sum(vals)) if vals else None),
                             note='archived TF-Global V2 generation timing; not re-timed')
        for src in ('d4', 'sp_raw', 'sp_filled', 'sp_point'):
            f, key = files[src]
            rows = json.load(open(f))[key]
            vals = []
            for r in rows:
                v = r.get('time_s', r.get('sec'))
                if isinstance(v, (int, float)) and np.isfinite(float(v)):
                    vals.append(float(v))
            out[src] = dict(source=str(f), n_timed=len(vals),
                            mean_s=(float(np.mean(vals)) if vals else None),
                            sum_s=(float(np.sum(vals)) if vals else None),
                            note='archived proposal generation timing; not re-timed')
    except Exception as e:
        out['error'] = repr(e)
    return out


def _expected_metrics_provenance(dataset='7scenes'):
    spec = get_dataset_spec(dataset)
    return dict(
        manifest_hash=sha256_file(spec['manifest']),
        proposal_hashes={src: sha256_file(f) for src, (f, _k) in spec['proposal_files'].items()},
        evaluator_version='agents_v2_offline_eval_agreement_v2',
        evaluator_files_sha256={str(p): sha256_file(p) for p in [
            Path(__file__).resolve().parent / 'build_allrep_metrics.py',
            Path(__file__).resolve().parent / 'multirep_common.py',
            ROOT / 'experiments/freereg_swapview/analyze_global_trajectory.py',
            ROOT / 'experiments/freereg_swapview/swapview_common.py',
            ROOT / 'experiments/freereg_coarsepose/eval_agreement_v2.py',
        ]},
        pose_convention=('candidate T_s2t from frozen proposal files; offline evaluator '
                         'uses inv(T_s2t) vs T_gt_c2i; RMSE target pcd_points; '
                         'T_gt = inv(source_pose) @ target_pose'))


def strict_join_check(ev, mt):
    """Strict length+identity join between evidence row and columnar metrics row."""
    for k in ('candidate_ids', 'pose_hashes', 'names', 'RR', 'RRE', 'RTE'):
        if k not in mt or not isinstance(mt[k], (list, tuple)):
            raise ValueError(f'{ev.get("pair_id")}: metrics cache missing list {k}')
        if len(mt[k]) != int(ev['n_pool_raw']):
            raise ValueError(f'{ev.get("pair_id")}: metrics cache list {k} length '
                             f'{len(mt[k])} != n_pool_raw {ev["n_pool_raw"]}')
    if len(ev['candidate_ids']) != int(ev['n_pool_raw']) or len(ev['pose_hashes']) != int(ev['n_pool_raw']):
        raise ValueError(f'{ev.get("pair_id")}: evidence identity length mismatch')
    if (ev['candidate_ids'] != list(mt['candidate_ids']) or
            ev['pose_hashes'] != list(mt['pose_hashes']) or
            ev['sources'] != [n[0] for n in mt['names']] or
            ev['ranks'] != [int(n[1]) for n in mt['names']]):
        raise ValueError(f'{ev.get("pair_id")}: strict candidate identity join mismatch')
    return True


def evaluate_phase2(evidence, metrics_payload, proposal_maps, dataset='7scenes'):
    """Offline evaluation of saved Phase-1 selections using GT-derived cache."""
    if not isinstance(metrics_payload, dict) or 'meta' not in metrics_payload or 'rows' not in metrics_payload:
        raise ValueError('metrics cache must be dict(meta, rows)')
    spec = get_dataset_spec(dataset)
    refs = FROZEN_REFS[dataset]
    validate_metrics_provenance(metrics_payload['meta'], _expected_metrics_provenance(dataset))
    metrics = metrics_payload['rows']
    ev_map = {}
    for r in evidence:
        pid = r['pair_id']
        if pid in ev_map:
            raise ValueError(f'duplicate evidence pair_id {pid}')
        ev_map[pid] = r
    met_map = {}
    for r in metrics:
        pid = r['pair_id']
        if pid in met_map:
            raise ValueError(f'duplicate metrics pair_id {pid}')
        met_map[pid] = r
    full = json.load(open(spec['full']))
    manifest_rows = dataset_manifest_rows(dataset)
    ids = [r['pair_id'] for r in manifest_rows]
    n_expected = int(refs['n_pairs'])
    if len(ids) != n_expected or len(set(ids)) != n_expected:
        raise ValueError(f'fixed {dataset} manifest must contain {n_expected} unique pairs')
    scene_map = {r['pair_id']: r['scene'] for r in manifest_rows}
    inf_manifest = load_inference_manifest(dataset)
    if inf_manifest['meta']['source_manifest_sha256'] != sha256_file(spec['manifest'])['sha256']:
        raise ValueError(f'{dataset}: inference manifest source_manifest_sha256 mismatch')
    inf_rows = inf_manifest['pairs']
    if len(inf_rows) != n_expected or set(r['pair_id'] for r in inf_rows) != set(ids):
        raise ValueError(f'{dataset}: inference manifest pair set mismatch')
    inf_scene = {r['pair_id']: r.get('scene') for r in inf_rows}
    if any(inf_scene[p] != scene_map[p] for p in ids):
        raise ValueError(f'{dataset}: inference manifest scene mismatch')
    full_ids = [r['pair_id'] for r in full['rows']]
    if len(full_ids) != n_expected or len(set(full_ids)) != n_expected or set(full_ids) != set(ids):
        raise ValueError('full_eval rows and manifest pair sets mismatch')
    full_scene_map = {r['pair_id']: r['scene'] for r in full['rows']}
    if full_scene_map != scene_map:
        raise ValueError('full_eval scene map differs from manifest')
    if set(ids) != set(ev_map) or set(ids) != set(met_map):
        raise ValueError('evidence/metrics/full pair sets mismatch')
    compare = json.load(open(spec['compare']))
    da3 = compare['summary']['da3_prune']
    arch_def = full['summary']['new_bank_multiev']
    for k, v in refs['da3'].items():
        if k == 'n_valid_pairs':
            continue
        if abs(float(da3[k]) - float(v)) > 1e-12:
            raise ValueError(f'loaded da3 reference {k} differs from frozen constant')
    for k, v in refs['default'].items():
        if abs(float(arch_def[k]) - float(v)) > 1e-12:
            raise ValueError(f'loaded default reference {k} differs from frozen constant')
    raw_arch = compare['summary']['raw']
    for k, v in refs['raw'].items():
        if k == 'n_valid_pairs':
            continue
        if abs(float(raw_arch[k]) - float(v)) > 1e-12:
            raise ValueError(f'loaded raw reference {k} differs from frozen constant')
    cmp_pairs = compare.get('pairs')
    if not isinstance(cmp_pairs, list) or len(cmp_pairs) != n_expected:
        raise ValueError('compare pairs length mismatch')
    if {p['pair_id'] for p in cmp_pairs} != set(ids):
        raise ValueError('compare pair set mismatch')
    for rk, branch in (('da3', 'da3_prune'), ('raw', 'raw')):
        n_valid_ref = int(sum(1 for p in cmp_pairs if bool(p[branch].get('pose_valid', True))))
        if n_valid_ref != int(refs[rk]['n_valid_pairs']):
            raise ValueError(f'{rk} reference n_valid_pairs mismatch: {n_valid_ref}')
    # strict candidate join
    for pid in ids:
        ev = ev_map[pid]; mt = met_map[pid]
        strict_join_check(ev, mt)
        if len(ev['d5']) != len(ev['sources']) or len(ev['raw']['normal_dot']) != len(ev['sources']):
            raise ValueError(f'{pid}: evidence length mismatch')
        for k in COMPONENT_KEYS:
            if len(ev['raw'][k]) != len(ev['sources']) or len(ev['fill'][k]) != len(ev['sources']):
                raise ValueError(f'{pid}: component length mismatch {k}')
    # archived parity: channels, identity, T, argmax, metrics, full bank ranks
    parity = dict(n_checked=0, max_abs_diff={k: 0.0 for k in ('d5', 'normal_dot', 'edge_cd', 'rot', 'nn')},
                  max_abs_metric_diff=0.0, max_abs_T_diff=0.0)
    default_sel = {}
    for r in full['rows']:
        pid = r['pair_id']; ev = ev_map[pid]; inner = r['selection']['selection']
        arch_src = inner['all_sources']
        arch_src_mapped = ['sp_raw' if s == 'sp' else s for s in arch_src]
        n_cur = len(arch_src)
        if ev['sources'][:n_cur] != arch_src_mapped:
            raise ValueError(f'{pid}: current-pool source order mismatch')
        if ev['ranks'][:n_cur] != [int(x) for x in inner['all_ranks']]:
            raise ValueError(f'{pid}: current-pool rank mismatch')
        arch_roles = inner['all_roles']
        for i in range(n_cur):
            # roles in archived prefix are anchor/d4_rankX/sp_rankX; check rank already
            if arch_roles[i] != (ev['sources'][i] if ev['sources'][i] == 'anchor'
                                 else f"{'d4' if ev['sources'][i] == 'd4' else 'sp'}_rank{ev['ranks'][i]}"):
                raise ValueError(f'{pid}: role/rank mismatch at {i}')
        arches = inner['channels_all']
        ours = dict(d5=ev['d5'][:n_cur], rot=ev['rot'][:n_cur], nn=ev['nn'][:n_cur],
                    normal_dot=ev['raw']['normal_dot'][:n_cur],
                    edge_cd=ev['raw']['edge_cd'][:n_cur])
        for k, ours_arr in ours.items():
            diff = float(np.max(np.abs(np.asarray(arches[k], float) - np.asarray(ours_arr, float))))
            parity['max_abs_diff'][k] = max(parity['max_abs_diff'][k], diff)
            if diff > REPRO_TOL:
                raise ValueError(f'{pid}: archived channel parity mismatch {k}: {diff}')
        bank = [int(i) for i in inner['bank_pool_indices']]
        if ev['current_bank14']['retained_indices'] != bank:
            raise ValueError(f'{pid}: current bank indices differ from archived')
        sel_saved = ev['selections']['current_bank14']['M_raw5']
        sel_pool = int(inner['selected_pool_index'])
        if int(sel_saved['pool_index']) != sel_pool:
            raise ValueError(f'{pid}: default selection parity mismatch')
        if (sel_saved['candidate_id'] != ev['candidate_ids'][sel_pool] or
                sel_saved['pose_hash'] != ev['pose_hashes'][sel_pool]):
            raise ValueError(f'{pid}: default saved selection identity mismatch')
        sel_src_mapped = 'sp_raw' if inner['selected_source'] == 'sp' else inner['selected_source']
        if (ev['sources'][sel_pool] != sel_src_mapped or
                ev['ranks'][sel_pool] != int(inner['selected_rank'])):
            raise ValueError(f'{pid}: default selected identity mismatch')
        Ts = candidate_Ts(proposal_maps, pid)
        tdiff = float(np.max(np.abs(Ts[sel_pool] - np.asarray(inner['T'], float))))
        parity['max_abs_T_diff'] = max(parity['max_abs_T_diff'], tdiff)
        if tdiff > REPRO_TOL:
            raise ValueError(f'{pid}: default selected T identity mismatch: {tdiff}')
        # saved selection must match metrics cache identity
        mt = met_map[pid]
        if (mt['candidate_ids'][sel_pool] != sel_saved['candidate_id'] or
                mt['pose_hashes'][sel_pool] != sel_saved['pose_hash']):
            raise ValueError(f'{pid}: saved selection not in metrics cache identity')
        m_sel = _selected_metric(mt, sel_pool)
        default_sel[pid] = m_sel
        bm = r['branches']['new_multiev']['metric']
        if (int(m_sel['RR']) != int(bm['RR']) or
                abs(float(m_sel['RRE']) - float(bm['RRE'])) > REPRO_TOL or
                abs(float(m_sel['RTE']) - float(bm['RTE'])) > REPRO_TOL):
            raise ValueError(f'{pid}: default selected archived metric mismatch')
        parity['max_abs_metric_diff'] = max(
            parity['max_abs_metric_diff'],
            abs(float(m_sel['RRE']) - float(bm['RRE'])),
            abs(float(m_sel['RTE']) - float(bm['RTE'])))
        parity['n_checked'] += 1
    default_reproduced = _metrics_macro(default_sel, scene_map)
    repro_checks = {}
    for k in ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
              'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs'):
        a = default_reproduced[k]; b = refs['default'][k]
        if a is None:
            raise ValueError(f'default reproduce {k} is None')
        diff = abs(float(a) - float(b))
        repro_checks[k] = diff
        if diff > REPRO_TOL:
            raise ValueError(f'default archived summary reproduction mismatch {k}: {a} vs {b}')
    # explicit v2 cache schema; protocol-valid invalid poses (RR0/null/null) pass through
    validate_metrics_cache_schema(met_map, ids)
    # membership via duplicate representative identity + numeric equality
    for pid in ids:
        ev = ev_map[pid]
        reps = membership_representatives(ev['candidate_ids'], ev['duplicate_of'],
                                          ev['current_bank14']['retained_indices'],
                                          ev['pool_unique_indices'])
        cid_to_idx = {cid: i for i, cid in enumerate(ev['candidate_ids'])}
        Ts = candidate_Ts(proposal_maps, pid)
        for i, rep in zip(ev['current_bank14']['retained_indices'], reps):
            ri = cid_to_idx[rep]
            if not np.allclose(Ts[i], Ts[ri], rtol=0.0, atol=D1D_DEDUP_ATOL):
                raise ValueError(f'{pid}: duplicate representative pose mismatch')
    ref_metrics = dict(
        default={k: int(arch_def[k]) if k in ('bad_pose_total', 'n_valid_pairs')
                 else float(arch_def[k]) for k in COMPARE_METRIC_KEYS},
        da3={k: (int(refs['da3']['n_valid_pairs']) if k == 'n_valid_pairs'
                 else float(da3[k])) for k in COMPARE_METRIC_KEYS},
        raw={k: (int(refs['raw']['n_valid_pairs']) if k == 'n_valid_pairs'
                 else float(raw_arch[k])) for k in COMPARE_METRIC_KEYS},
    )
    # evaluate saved selections
    def set_idx_from_ev(ev, set_name):
        if set_name == 'current_bank14':
            return ev['current_bank14']['retained_indices']
        if set_name == 'bank_b14_rr4':
            return ev['bank_b14_rr4']['retained_indices']
        if set_name == 'pool_unique':
            return ev['pool_unique_indices']
        raise ValueError(set_name)
    results = {}
    for set_name in CANDIDATE_SET_NAMES:
        set_res = {}; sel_by_formula = {}
        oracle_rows = {pid: _oracle_block(met_map[pid], set_idx_from_ev(ev_map[pid], set_name))
                       for pid in ids}
        def omac(key):
            by = defaultdict(list)
            for pid in ids:
                by[scene_map[pid]].append(float(oracle_rows[pid][key]))
            return float(np.mean([np.mean(v) for v in by.values()]))
        oracle_summary = dict(
            oracle_RR1_scene_macro=omac('oracle_RR1'),
            oracle_RRE_lt5_scene_macro=omac('oracle_RRE_lt5'),
            oracle_RTE_lt01_scene_macro=omac('oracle_RTE_lt01'),
            oracle_both5_scene_macro=omac('oracle_both5'),
            oracle_RR1_count=int(sum(oracle_rows[pid]['oracle_RR1'] for pid in ids)),
            mean_pool_n=float(np.mean([oracle_rows[pid]['pool_n'] for pid in ids])),
            min_pool_n=int(min(oracle_rows[pid]['pool_n'] for pid in ids)),
            max_pool_n=int(max(oracle_rows[pid]['pool_n'] for pid in ids)))
        set_res['_oracle'] = oracle_summary
        for formula in FORMULA_NAMES:
            sel_metrics = {}
            for pid in ids:
                ev = ev_map[pid]; mt = met_map[pid]
                sel = ev['selections'][set_name][formula]
                idx = int(sel['pool_index'])
                if not (0 <= idx < ev['n_pool_raw']):
                    raise ValueError(f'{pid}: saved selection index out of range')
                if (ev['candidate_ids'][idx] != sel['candidate_id'] or
                        ev['pose_hashes'][idx] != sel['pose_hash'] or
                        mt['candidate_ids'][idx] != sel['candidate_id'] or
                        mt['pose_hashes'][idx] != sel['pose_hash']):
                    raise ValueError(f'{pid}: saved selection identity mismatch {set_name}/{formula}')
                sel_metrics[pid] = _selected_metric(mt, idx)
            sel_by_formula[formula] = sel_metrics
            summ = _metrics_macro(sel_metrics, scene_map)
            summ['paired_vs_default'] = paired_profile(default_sel, sel_metrics, scene_map)
            summ['deltas'] = dict(
                vs_default=_metric_deltas(summ, ref_metrics['default']),
                vs_da3=_metric_deltas(summ, ref_metrics['da3']),
                vs_raw=_metric_deltas(summ, ref_metrics['raw']),
            )
            def _le(a, b):
                return bool(a is not None and b is not None and float(a) <= float(b) + 1e-12)
            checks = dict(
                RR_gt_da3=bool(summ['RR'] is not None and summ['RR'] > float(da3['RR'])),
                RRE_mean_le_default=_le(summ['RRE_mean'], arch_def['RRE_mean']),
                RTE_mean_le_default=_le(summ['RTE_mean'], arch_def['RTE_mean']),
                n_valid_pairs_not_reduced=bool(summ['n_valid_pairs'] >= int(arch_def['n_valid_pairs'])),
                RRE_median_le_default=_le(summ['RRE_median'], arch_def['RRE_median']),
                RTE_median_le_default=_le(summ['RTE_median'], arch_def['RTE_median']),
                bad_pose_rate_le_default=_le(summ['bad_pose_rate'], arch_def['bad_pose_rate']),
                bad_pose_total_le_default=bool(summ['bad_pose_total'] <= int(arch_def['bad_pose_total'])),
                no_scene_without_valid_pose=bool(not summ['any_scene_without_valid_pose']),
                no_invalid_pairs=bool(summ['n_invalid_pairs'] == 0))
            summ['checks'] = checks
            summ['screen_pass'] = bool(checks['RR_gt_da3'] and checks['RRE_mean_le_default'] and
                                       checks['RTE_mean_le_default'] and checks['n_valid_pairs_not_reduced'] and
                                       checks['no_scene_without_valid_pose'] and checks['no_invalid_pairs'])
            summ['other_metrics_nonworse'] = bool(
                checks['RRE_mean_le_default'] and checks['RTE_mean_le_default'] and
                checks['RRE_median_le_default'] and checks['RTE_median_le_default'] and
                checks['bad_pose_rate_le_default'] and checks['bad_pose_total_le_default'] and
                checks['n_valid_pairs_not_reduced'])
            summ['selection_gap_vs_oracle_RR1'] = (float(oracle_summary['oracle_RR1_scene_macro'] - summ['RR'])
                                                    if summ['RR'] is not None else None)
            set_res[formula] = summ
        set_res['_paired_raw_to_fill'] = paired_profile(sel_by_formula['M_raw5'], sel_by_formula['M_fill5'], scene_map)
        set_res['_paired_raw_to_dual_avg'] = paired_profile(sel_by_formula['M_raw5'], sel_by_formula['M_dual_avg'], scene_map)
        set_res['_paired_raw_to_dual'] = paired_profile(sel_by_formula['M_raw5'], sel_by_formula['M_dual'], scene_map)
        # Four-cell attribution at equal normalization/order/tie-break:
        # geom weight 6: raw5 / dual_avg; geom weight 12: raw5_geomx2 / dual.
        set_res['_paired_raw5_to_geomx2'] = paired_profile(
            sel_by_formula['M_raw5'], sel_by_formula['M_raw5_geomx2'], scene_map)
        set_res['_paired_dualavg_to_dual'] = paired_profile(
            sel_by_formula['M_dual_avg'], sel_by_formula['M_dual'], scene_map)
        set_res['_paired_geomx2_to_dual'] = paired_profile(
            sel_by_formula['M_raw5_geomx2'], sel_by_formula['M_dual'], scene_map)
        cov = dict(added=0, lost=0, common=0, both_fail=0)
        cur_or = {pid: _oracle_block(met_map[pid], set_idx_from_ev(ev_map[pid], 'current_bank14'))
                  for pid in ids}
        for pid in ids:
            a = oracle_rows[pid]['oracle_RR1']; b = cur_or[pid]['oracle_RR1']
            if b == 0 and a == 1: cov['added'] += 1
            elif b == 1 and a == 0: cov['lost'] += 1
            elif a == 1 and b == 1: cov['common'] += 1
            else: cov['both_fail'] += 1
        set_res['_coverage_vs_current_bank14'] = cov
        results[set_name] = set_res
    pool_passes = {f: bool(results['pool_unique'][f]['screen_pass']) for f in FORMULA_NAMES}
    bank_passes = {f: bool(results['bank_b14_rr4'][f]['screen_pass']) for f in FORMULA_NAMES}
    metric_keys = COMPARE_METRIC_KEYS
    references = dict(
        default=dict(branch='new_bank_multiev', source=str(spec['full']),
                     source_sha256=sha256_file(spec['full']),
                     metrics=ref_metrics['default']),
        da3=dict(branch='da3_prune', source=str(spec['compare']),
                 source_sha256=sha256_file(spec['compare']),
                 metrics=ref_metrics['da3']),
        raw=dict(branch='freereg_raw_reference', source=str(spec['full']),
                 source_sha256=sha256_file(spec['full']),
                 compare_branch='raw', compare_source=str(spec['compare']),
                 compare_source_sha256=sha256_file(spec['compare']),
                 metrics=ref_metrics['raw']),
        full_comparator=dict(branch='freereg_raw_reference', source=str(spec['full']),
                             source_sha256=sha256_file(spec['full']),
                             metrics=ref_metrics['raw']),
    )
    if dataset == '7scenes':
        disclosure = ('本轮为运行前冻结的探索性诊断计划；默认权重/通道/bank 规则'
                      '曾在此前 7S full 探索性诊断中观察得到；7S full 结果属于探索性筛查，'
                      '不是独立确认；ScanNet full 为按本轮预声明迁移复核，非独立确认。')
    else:
        disclosure = ('ScanNet full 551 为运行前冻结的迁移诊断：固定沿用 7S 已形成的公式/集合/权重，'
                      '不按 ScanNet 结果调参；主报告对象为 pool_unique × M_dual，但必须报告全部 '
                      '7 公式×3 集合及与 default/DA3/raw 参考的差值；RR>DA3 与误差≤default '
                      '仅为预先固定的辅助比较条件，不是用户评测请求的成功门槛；结果不构成独立确认。')
    return dict(parity=parity, default_reproduced=default_reproduced,
                default_reproduction_abs_diff=repro_checks,
                da3_reference=dict(branch='da3_prune', source=str(spec['compare']),
                                   RR=float(da3['RR']), RRE_mean=float(da3['RRE_mean']),
                                   RRE_median=float(da3['RRE_median']),
                                   RTE_mean=float(da3['RTE_mean']),
                                   RTE_median=float(da3['RTE_median']),
                                   bad_pose_rate=float(da3['bad_pose_rate']),
                                   bad_pose_total=int(da3['bad_pose_total']),
                                   n_valid_pairs=int(refs['da3']['n_valid_pairs'])),
                references=references,
                default_archived_summary={k: arch_def[k] for k in
                    ('RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                     'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs')},
                results=results, pool_unique_screen_pass=pool_passes,
                bank_b14_rr4_screen_pass=bank_passes,
                exploratory_disclosure=disclosure,
                dataset=dataset, n_pairs=int(len(ids)))



def validate_reused_evidence(evidence, proposals, dataset='7scenes'):
    """Check reused Phase-1 evidence against frozen proposal identities/order/sets."""
    if dataset != '7scenes':
        raise ValueError('only 7Scenes evidence exists for reuse')
    for r in evidence:
        pid = r['pair_id']
        specs = candidate_specs(proposals, pid)
        Ts = candidate_Ts(proposals, pid)
        ids_expected = [f'{pid}|{s}|r{int(rk)}' for s, rk in specs]
        hashes_expected = [pose_hash(T) for T in Ts]
        if r['sources'] != [s for s, _ in specs] or r['ranks'] != [int(rk) for _, rk in specs]:
            raise ValueError(f'{pid}: reused evidence proposal order mismatch')
        if r['candidate_ids'] != ids_expected or r['pose_hashes'] != hashes_expected:
            raise ValueError(f'{pid}: reused evidence candidate identity mismatch')
        if int(r['n_pool_raw']) != len(specs):
            raise ValueError(f'{pid}: reused evidence raw count mismatch')
        pool_idx, dup_idx = pose_dedup_lists(specs, Ts)
        if [int(x) for x in r['pool_unique_indices']] != [int(x) for x in pool_idx]:
            raise ValueError(f'{pid}: reused evidence pool_unique indices mismatch')
        if int(r['n_pool_unique']) != len(pool_idx):
            raise ValueError(f'{pid}: reused evidence unique count mismatch')
        if [None if x is None else int(x) for x in r['duplicate_of_index']] != [None if x is None else int(x) for x in dup_idx]:
            raise ValueError(f'{pid}: reused evidence duplicate indices mismatch')
        expected_dup_ids = [None if x is None else ids_expected[int(x)] for x in dup_idx]
        if r.get('duplicate_of') != expected_dup_ids:
            raise ValueError(f'{pid}: reused evidence duplicate ids mismatch')
        cur = build_current_bank_from_proposals(proposals, pid)
        if [int(x) for x in r['current_bank14']['retained_indices']] != [int(x) for x in cur['retained_indices']]:
            raise ValueError(f'{pid}: reused evidence current_bank14 indices mismatch')
        rr = build_roundrobin_bank(specs, Ts, candidate_ids=ids_expected)
        if [int(x) for x in r['bank_b14_rr4']['retained_indices']] != [int(x) for x in rr['retained_indices']]:
            raise ValueError(f'{pid}: reused evidence bank_b14_rr4 indices mismatch')
        for k in ('raw', 'fill'):
            for ck in COMPONENT_KEYS:
                arr = np.asarray(r[k][ck], float)
                if len(arr) != len(specs) or not np.isfinite(arr).all():
                    raise ValueError(f'{pid}: reused evidence nonfinite/length {k}.{ck}')
        for k in ('d5', 'rot', 'nn'):
            arr = np.asarray(r[k], float)
            if len(arr) != len(specs) or not np.isfinite(arr).all():
                raise ValueError(f'{pid}: reused evidence nonfinite/length {k}')
        for set_name in CANDIDATE_SET_NAMES:
            idx = (r['current_bank14']['retained_indices'] if set_name == 'current_bank14'
                   else r['bank_b14_rr4']['retained_indices'] if set_name == 'bank_b14_rr4'
                   else r['pool_unique_indices'])
            if not len(idx) or len(set(int(x) for x in idx)) != len(idx) or any(int(x) < 0 or int(x) >= len(specs) for x in idx):
                raise ValueError(f'{pid}: invalid reused set {set_name}')
    return True


def refresh_selections_from_evidence(evidence, dataset='7scenes'):
    """Recompute all selections from stored channels; require complete prior 6x3 identity."""
    for r in evidence:
        t_pair = time.perf_counter()
        pid = r['pair_id']
        n = int(r['n_pool_raw'])
        if (n <= 0 or len(r['sources']) != n or len(r['ranks']) != n or
                len(r['candidate_ids']) != n or len(r['pose_hashes']) != n or
                len(r['d5']) != n or len(r['rot']) != n or len(r['nn']) != n):
            raise ValueError(f'{pid}: reused evidence raw length mismatch')
        for tname in ('raw', 'fill'):
            comp = r[tname]
            for k in COMPONENT_KEYS:
                if len(comp[k]) != n:
                    raise ValueError(f'{pid}: reused evidence {tname}.{k} length mismatch')
        if len(r['current_bank14']['retained_indices']) < 1 or not r['pool_unique_indices']:
            raise ValueError(f'{pid}: empty candidate subset in reused evidence')
        prior = r.get('selections')
        if not isinstance(prior, dict):
            raise ValueError(f'{pid}: missing prior selections block')
        for set_name in CANDIDATE_SET_NAMES:
            if set_name not in prior or not isinstance(prior[set_name], dict):
                raise ValueError(f'{pid}: missing prior selection set {set_name}')
            for formula in PRIOR_FORMULA_NAMES:
                if formula not in prior[set_name] or not isinstance(prior[set_name][formula], dict):
                    raise ValueError(f'{pid}: missing prior selection {set_name}/{formula}')
                sv = prior[set_name][formula]
                if not all(k in sv for k in ('pool_index', 'candidate_id', 'pose_hash', 'source', 'rank')):
                    raise ValueError(f'{pid}: incomplete prior selection {set_name}/{formula}')
        rec = dict(d5=r['d5'], rot=r['rot'], nn=r['nn'], raw=r['raw'], fill=r['fill'])
        set_map = dict(current_bank14=r['current_bank14']['retained_indices'],
                       bank_b14_rr4=r['bank_b14_rr4']['retained_indices'],
                       pool_unique=r['pool_unique_indices'])
        sel_all = {}
        for set_name in CANDIDATE_SET_NAMES:
            idx = set_map[set_name]
            sel_all[set_name] = {}
            for formula in FORMULA_NAMES:
                j = select_candidate(rec, idx, formula)
                rec_sel = dict(
                    pool_index=int(j), candidate_id=r['candidate_ids'][int(j)],
                    pose_hash=r['pose_hashes'][int(j)],
                    source=r['sources'][int(j)], rank=int(r['ranks'][int(j)]))
                if formula in PRIOR_FORMULA_NAMES and prior[set_name][formula] != rec_sel:
                    raise ValueError(f'{pid}: prior selection changed {set_name}/{formula}')
                sel_all[set_name][formula] = rec_sel
        r['selections'] = sel_all
        r['timing'] = dict(r.get('timing', {}),
                           selection_refresh_sec=float(time.perf_counter() - t_pair))
    return evidence


def resolve_output_paths(dataset, reuse_evidence=None, out_evidence=None,
                         out_summary=None, base=None):
    """Choose non-destructive output paths; reject writing over reused evidence."""
    base = Path(base) if base is not None else GBASE
    if out_evidence is None:
        if dataset == 'scannet':
            name = 'multirep_evidence_scannet.json'
        elif reuse_evidence:
            name = 'multirep_evidence_7s_control.json'
        else:
            name = 'multirep_evidence_7s.json'
        out_evidence = str(base / name)
    if out_summary is None:
        if dataset == 'scannet':
            name = 'multirep_diagnosis_summary_scannet.json'
        elif reuse_evidence:
            name = 'multirep_diagnosis_summary_7s_control.json'
        else:
            name = 'multirep_diagnosis_summary.json'
        out_summary = str(base / name)
    ev_p = Path(out_evidence).resolve(); sum_p = Path(out_summary).resolve()
    if ev_p == sum_p:
        raise ValueError('--out-evidence and --out-summary must differ')
    if reuse_evidence:
        src_p = Path(reuse_evidence).resolve()
        if ev_p == src_p or sum_p == src_p:
            raise ValueError('refusing to overwrite --reuse-evidence input file')
    return str(ev_p), str(sum_p)


def main():
    global _PROPOSALS, _WORK, _DATASET
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes', 'scannet'])
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--reuse-evidence', default=None)
    ap.add_argument('--metrics-cache', default=None)
    ap.add_argument('--out-evidence', default=None)
    ap.add_argument('--out-summary', default=None)
    args = ap.parse_args()
    _DATASET = args.dataset
    spec = get_dataset_spec(_DATASET)
    refs = FROZEN_REFS[_DATASET]
    metrics_path = Path(args.metrics_cache) if args.metrics_cache else spec['metrics_cache']
    args.out_evidence, args.out_summary = resolve_output_paths(
        _DATASET, args.reuse_evidence, args.out_evidence, args.out_summary)
    t_program_start = time.perf_counter()
    GBASE.mkdir(parents=True, exist_ok=True)
    # Phase-1 metadata only from whitelisted inference manifest; no GT pose/metrics loaded.
    inf_manifest = load_inference_manifest(_DATASET)
    man_rows = inf_manifest['pairs']
    inf_manifest_hash = sha256_file(spec['inference_manifest'])
    inf_source_hash = inf_manifest['meta']['source_manifest_sha256']
    ids = [r['pair_id'] for r in man_rows]
    n_expected = int(refs['n_pairs'])
    if len(ids) != n_expected or len(set(ids)) != n_expected:
        raise ValueError(f'fixed {_DATASET} manifest {n_expected} pair-set mismatch')
    man = {r['pair_id']: r for r in man_rows}
    _PROPOSALS = _sanitized_proposals(load_proposal_rows(_DATASET))
    for src in _PROPOSALS:
        if set(_PROPOSALS[src]) != set(ids):
            raise ValueError(f'proposal source {src} pair set mismatch')
    work_ids = ids[:args.limit] if args.limit else ids
    elapsed_manifest_proposal_load = time.perf_counter() - t_program_start
    t0 = time.time()
    reuse_provenance = None
    reuse_stage_sec = None
    if args.reuse_evidence:
        if args.limit:
            raise ValueError('--limit cannot be combined with --reuse-evidence')
        t_reuse0 = time.perf_counter()
        src_ev_sha = sha256_file(args.reuse_evidence)
        src_ev = json.load(open(args.reuse_evidence))
        if 'meta' not in src_ev or 'rows' not in src_ev:
            raise ValueError('reused evidence must be dict(meta, rows)')
        src_ds = src_ev['meta'].get('dataset', '7scenes')
        if src_ds != _DATASET:
            raise ValueError(f'reused evidence dataset {src_ds!r} != {_DATASET!r}')
        if src_ev['meta'].get('n') != len(ids) or len(src_ev['rows']) != len(ids):
            raise ValueError('reused evidence pair count mismatch')
        if ('dedup_atol' not in src_ev['meta'] or abs(float(src_ev['meta']['dedup_atol']) - float(D1D_DEDUP_ATOL)) > 1e-15):
            raise ValueError('reused evidence dedup_atol mismatch')
        if src_ev['meta'].get('formulas') != list(PRIOR_FORMULA_NAMES):
            raise ValueError('reused evidence prior formula list mismatch')
        if src_ev['meta'].get('candidate_sets') != list(CANDIDATE_SET_NAMES):
            raise ValueError('reused evidence candidate-set list mismatch')
        evidence = src_ev['rows']
        if {r['pair_id'] for r in evidence} != set(ids) or len(evidence) != len(ids):
            raise ValueError('reused evidence pair set mismatch')
        evidence.sort(key=lambda r: ids.index(r['pair_id']))
        validate_reused_evidence(evidence, _PROPOSALS, _DATASET)
        refresh_selections_from_evidence(evidence, _DATASET)
        reuse_stage_sec = float(time.perf_counter() - t_reuse0)
        reuse_provenance = dict(
            source_evidence=str(args.reuse_evidence),
            source_evidence_sha256=src_ev_sha,
            source_meta=src_ev['meta'],
            selector_version=SELECTOR_VERSION,
            formula_names=list(FORMULA_NAMES), prior_formula_names=list(PRIOR_FORMULA_NAMES),
            candidate_sets=list(CANDIDATE_SET_NAMES), bank_slots=int(BANK_SLOTS),
            dedup_atol=float(D1D_DEDUP_ATOL), zscore_std_eps=float(D1D_ZSCORE_STD_EPS),
            note='recomputed set-local zscore formulas from stored GT-free channels; '
                 'prior frozen 6x3 selections asserted unchanged; no GT read')
    else:
        sanitized = _sanitized_rows(man, _DATASET)
        scenes = {r['pair_id']: r['scene'] for r in man_rows}
        for pid in sanitized:
            sanitized[pid]['scene'] = scenes[pid]
        if args.limit:
            _WORK = {'rows': sanitized}
            evidence = [_score_one(pid) for pid in work_ids]
        else:
            _init_worker(sanitized)
            with Pool(int(args.jobs)) as pool:
                evidence = pool.map(_score_one, work_ids, chunksize=8)
        evidence.sort(key=lambda r: ids.index(r['pair_id']))
    ev_out = Path(args.out_evidence); ev_out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(
        meta=dict(protocol='MULTIREP-DIAG-20261221', dataset=_DATASET, n=len(evidence),
                  sources=['anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point'],
                  formulas=list(FORMULA_NAMES), candidate_sets=list(CANDIDATE_SET_NAMES),
                  bank_slots=BANK_SLOTS, dedup_atol=D1D_DEDUP_ATOL,
                  zscore_std_eps=D1D_ZSCORE_STD_EPS,
                  selector_version=SELECTOR_VERSION,
                  inference_manifest=str(spec['inference_manifest']),
                  inference_manifest_hash=inf_manifest_hash,
                  inference_manifest_source_manifest_sha256=inf_source_hash,
                  reuse_stage_sec=reuse_stage_sec,
                  reused_evidence=(str(args.reuse_evidence) if args.reuse_evidence else None),
                  reuse_provenance=reuse_provenance,
                  note='Phase-1 GT-free scores+selections saved before any GT metrics load'),
        rows=evidence), open(ev_out, 'w'), allow_nan=False)
    t_scored = time.time() - t0
    print('scored+selected', len(evidence), 'elapsed %.1fs' % t_scored, flush=True)
    if args.limit:
        print('limit mode: skip offline phase-2 full summary; evidence saved', ev_out)
        return
    # Phase 2: load GT-derived metrics only after all scoring/selections saved
    t_p2 = time.time()
    metrics_payload = json.load(open(metrics_path))
    summary = evaluate_phase2(evidence, metrics_payload, _PROPOSALS, dataset=_DATASET)
    summary['meta'] = dict(
        protocol='MULTIREP-DIAG-20261221', dataset=_DATASET, n=len(evidence),
        selector_version=SELECTOR_VERSION,
        reused_evidence=(str(args.reuse_evidence) if args.reuse_evidence else None),
        reuse_provenance=reuse_provenance,
        references=summary['references'],
        inference_manifest=str(spec['inference_manifest']),
        inference_manifest_hash=inf_manifest_hash,
        inference_manifest_source_manifest_sha256=inf_source_hash,
        manifest=str(spec['manifest']), manifest_hash=sha256_file(spec['manifest']),
        full_eval=str(spec['full']), full_eval_hash=sha256_file(spec['full']),
        compare=str(spec['compare']), compare_hash=sha256_file(spec['compare']),
        proposal_hashes={src: sha256_file(f) for src, (f, _k) in spec['proposal_files'].items()},
        evaluator_version='agents_v2_offline_eval_agreement_v2',
        evaluator_files_sha256=_expected_metrics_provenance(_DATASET)['evaluator_files_sha256'],
        metrics_cache=str(metrics_path), metrics_cache_hash=sha256_file(metrics_path),
        metrics_cache_provenance=metrics_payload['meta'],
        pose_convention=_expected_metrics_provenance(_DATASET)['pose_convention'],
        target_da3_branch='da3_prune', target_da3_RR=float(summary['da3_reference']['RR']),
        default_thresholds={k: float(refs['default'][k]) for k in
                            ('RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median',
                             'bad_pose_rate', 'bad_pose_total', 'n_valid_pairs')},
        exploratory_disclosure=summary['exploratory_disclosure'],
        note=('exploratory diagnostic on 7S full; not independent confirmation; no default change'
              if _DATASET == '7scenes' else
              'pre-registered ScanNet full transfer diagnostic; main object pool_unique x M_dual; '
              'all 7 formulas x 3 sets reported; auxiliary comparison only; no default change'),
        elapsed_sec_manifest_proposal_load=float(elapsed_manifest_proposal_load),
        elapsed_sec_scoring_stage=float(t_scored),
        elapsed_sec_reuse_validation_refresh=reuse_stage_sec,
        elapsed_sec_phase2_aggregation=float(time.time() - t_p2),
        counts=dict(
            raw_pool_n_min=int(min(r['n_pool_raw'] for r in evidence)),
            raw_pool_n_max=int(max(r['n_pool_raw'] for r in evidence)),
            raw_pool_n_mean=float(np.mean([r['n_pool_raw'] for r in evidence])),
            unique_pool_n_min=int(min(r['n_pool_unique'] for r in evidence)),
            unique_pool_n_max=int(max(r['n_pool_unique'] for r in evidence)),
            unique_pool_n_mean=float(np.mean([r['n_pool_unique'] for r in evidence])),
            source_counts_total={k: int(v) for k, v in Counter(
                s for r in evidence for s in r['sources']).items()},
            bank14_slots_by_stream_total={k: int(v) for k, v in Counter(
                {s: sum(r['bank_b14_rr4']['slots_by_stream'][s] for r in evidence)
                 for s in STREAM_ORDER}).items()},
            bank14_underfill_pairs=int(sum(1 for r in evidence if r['bank_b14_rr4']['underfill'])),
            bank14_duplicate_skipped_total=int(sum(len(r['bank_b14_rr4']['duplicate_skipped']) for r in evidence)),
            pool_unique_duplicate_total=int(sum(len([x for x in r['duplicate_of'] if x is not None]) for r in evidence))),
        timing_note=('per-pair parallel worker component timings; raw/fill fullpool and bank14 replay separated; '
                     'selection_combine_sec is Phase-1 formula argmax over sets; Phase-2 aggregation timed separately; '
                     'not end-to-end FPS; archived proposal generation cost not re-timed'),
        timing_selection_stage={k: dict(
            n=len(vals), mean_sec=float(np.mean(vals)), sum_sec=float(np.sum(vals)))
            for k in sorted(set().union(*[set(r['timing']) for r in evidence]))
            for vals in [[float(r['timing'][k]) for r in evidence if k in r['timing']]]},
        archived_proposal_generation_cost=_archive_cost_summary(_DATASET),
        cache_status=dict(
            structural_src_exists=bool((ROOT / 'output/freereg_coarsepose' /
                                        ('7scenes' if _DATASET == '7scenes' else 'scannet_2d3d') /
                                        'structural_cache/src').exists()),
            structural_tgt_exists=bool((ROOT / 'output/freereg_coarsepose' /
                                        ('7scenes' if _DATASET == '7scenes' else 'scannet_2d3d') /
                                        'structural_cache/tgt_conf_adap_v2').exists()),
            proposal_files_exist={src: bool(f.exists()) for src, (f, _k) in spec['proposal_files'].items()},
            note='canonical frozen caches; proposal generation from archived JSON files'),
        hardware=dict(python=sys.version.split()[0], executable=sys.executable,
                      platform=platform.platform(), cpu_count=os.cpu_count(),
                      jobs=int(args.jobs), numpy=np.__version__,
                      omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
                      openblas_num_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
                      mkl_num_threads=os.environ.get('MKL_NUM_THREADS')))
    summary['meta']['elapsed_sec_program_before_summary_write'] = float(time.perf_counter() - t_program_start)
    json.dump(summary, open(args.out_summary, 'w'), indent=1, allow_nan=False)
    print('\n=== parity ===', json.dumps(summary['parity'], indent=1))
    print('default reproduced RR %.9f RRE %.9f RTE %.9f' % (
        summary['default_reproduced']['RR'], summary['default_reproduced']['RRE_mean'],
        summary['default_reproduced']['RTE_mean']))
    print('pool_unique_screen_pass', summary['pool_unique_screen_pass'])
    print('bank_b14_rr4_screen_pass', summary['bank_b14_rr4_screen_pass'])
    def _f(v):
        return 'NA' if v is None else ('%.4f' % v)
    for set_name in CANDIDATE_SET_NAMES:
        print('\n###', set_name, 'oracle', json.dumps(summary['results'][set_name]['_oracle']))
        print('coverage_vs_current', summary['results'][set_name]['_coverage_vs_current_bank14'])
        for f in FORMULA_NAMES:
            s = summary['results'][set_name][f]
            print('%-11s RR %s RRE %s/%s RTE %s/%s bad %s/%d valid %d rep/reg %d/%d screen %s nonworse %s' % (
                f, _f(s['RR']), _f(s['RRE_mean']), _f(s['RRE_median']),
                _f(s['RTE_mean']), _f(s['RTE_median']), _f(s['bad_pose_rate']),
                s['bad_pose_total'], s['n_valid_pairs'],
                s['paired_vs_default']['repairs_total'], s['paired_vs_default']['regressions_total'],
                s['screen_pass'], s['other_metrics_nonworse']))
    print('SAVED', args.out_summary)


if __name__ == '__main__':
    main()
