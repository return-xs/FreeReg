"""End-to-end single-pose architecture helpers: E2E-DensePool-Mdual.

Inference-only (GT never read here): each pair produces exactly one pose T_i2c.
The evaluator is a separate consumer of the pose JSON.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import hashlib, json, platform, sys, time, traceback
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.freereg_coarsepose.eval_agreement_v2 import valid_T
from experiments.freereg_coarsepose.continuous_global import solve_continuous
from experiments.freereg_swapview.structure_representations import build_representation_inputs
from experiments.freereg_swapview.structural_prior_proposal import propose_structural_prior
from experiments.freereg_swapview.anchor_d5_selector import (
    D5_OBJ_SEL, D5_OBJ_SEARCH, D5_SEARCH_WEIGHT, D5_SG, D5_ST,
    candidate_rotvec_translation, make_d5_objectives,
)
from experiments.freereg_swapview.d1a_rotation_selector import (
    load_rotation_normals, rotation_evidence_scores,
)
from experiments.freereg_d1d.d1d_multievidence_selector import (
    load_nn_sample, nn_abs_scores,
)

E2E_VERSION = 'e2e_densepool_mdual_v1_20261222'
SELECTOR_ORDER = ('d5', 'raw_normal_dot', 'fill_normal_dot',
                  'raw_edge_cd', 'fill_edge_cd', 'rot', 'nn')
SELECTOR_WEIGHTS = (3.0, 4.0, 4.0, 2.0, 2.0, 2.0, 1.0)
FORMULA = ('3*z(d5)+4*z(raw.normal_dot)+4*z(fill.normal_dot)'
           '+2*z(raw.edge_cd)+2*z(fill.edge_cd)+2*z(rot)+1*z(nn)')
ZSCORE_STD_EPS = 1e-12
DEDUP_ATOL = 1e-9
K7 = np.array([[585.0, 0.0, 320.0], [0.0, 585.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)

DATASETS = {
    '7scenes': dict(
        n_pairs=2629,
        base=ROOT / 'output/freereg_coarsepose/7scenes',
        inference_manifest=ROOT / 'output/freereg_d1d/inference_manifest_7s.json',
        fields=('pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud'),
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json',
    ),
    'scannet': dict(
        n_pairs=551,
        base=ROOT / 'output/freereg_coarsepose/scannet_2d3d',
        inference_manifest=ROOT / 'output/freereg_d1d/inference_manifest_scannet.json',
        fields=('pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud', 'intrinsics'),
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/scannet_test_matchable_overlap50.json',
    ),
    'rgbdv2': dict(
        n_pairs=231,
        base=ROOT / 'output/freereg_coarsepose/rgbdv2',
        inference_manifest=ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50_inference.json',
        fields=('pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud', 'intrinsics', 'source_rgb'),
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50.json',
    ),
}
FILE_PREFIX = {'7scenes': '7s', 'scannet': 'sn', 'rgbdv2': 'rgbdv2'}
OUT = ROOT / 'output/freereg_densepool_e2e'

CODE_FILES = (
    'experiments/freereg_densepool_e2e/e2e_common.py',
    'experiments/freereg_densepool_e2e/run_pose_e2e.py',
    'experiments/freereg_coarsepose/continuous_global.py',
    'experiments/freereg_coarsepose/eval_agreement_v2.py',
    'experiments/freereg_swapview/structure_representations.py',
    'experiments/freereg_swapview/structural_prior_proposal.py',
    'experiments/freereg_swapview/fixed_field_proposal.py',
    'experiments/freereg_swapview/anchor_d5_selector.py',
    'experiments/freereg_swapview/d1a_rotation_selector.py',
    'experiments/freereg_d1d/d1d_multievidence_selector.py',
    'experiments/freereg_swapview/swapview_common.py',
    'experiments/freereg_swapview/d1d3_core.py',
    'experiments/freereg_coarsepose/thresholdfree_features.py',
    'experiments/freereg_coarsepose/target_rendered_field.py',
    'experiments/freereg_biedge/edge_depth_v2.py',
    'experiments/freereg_biedge/baseline_fixes.py',
    'experiments/freereg_multiedge/creases.py',
    'experiments/freereg_multiedge/common.py',
    'experiments/freereg_multiedge/e64_clean.py',
)


class StageError(Exception):
    def __init__(self, stage, message, tb=None):
        super().__init__(f'{stage}: {message}')
        self.stage = str(stage)
        self.message = str(message)
        self.tb = tb or ''


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha256_json(obj):
    data = json.dumps(to_builtin(obj), sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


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


def atomic_write_json(path, obj, indent=1):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_builtin(obj), indent=indent, allow_nan=False)
    tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, p)


def ensure_output_path(path, allow_smoke=True):
    p = Path(path).resolve()
    out_root = OUT.resolve()
    try:
        p.relative_to(out_root)
    except ValueError:
        raise ValueError(f'output path must be under {out_root}: {p}')
    return p


@lru_cache(maxsize=1)
def code_fingerprint():
    recs = {}
    for rel in CODE_FILES:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f'missing dependency for fingerprint: {p}')
        recs[rel] = sha256_file(p)
    env = dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        platform=platform.platform(),
        code=recs,
        selector_order=list(SELECTOR_ORDER),
        selector_weights=list(SELECTOR_WEIGHTS),
        formula=FORMULA,
        zscore_std_eps=ZSCORE_STD_EPS,
        dedup_atol=DEDUP_ATOL,
        d5_obj_sel=dict(D5_OBJ_SEL),
        d5_obj_search=dict(D5_OBJ_SEARCH),
        d5_search_weight=D5_SEARCH_WEIGHT,
        d5_sg=D5_SG, d5_st=D5_ST,
        e2e_version=E2E_VERSION,
    )
    try:
        import scipy
        env['scipy'] = scipy.__version__
    except Exception:
        env['scipy'] = None
    return sha256_json(env), env


def dataset_spec(dataset):
    if dataset not in DATASETS:
        raise ValueError(f'unknown dataset {dataset!r}')
    return DATASETS[dataset]


def load_inference_manifest(dataset, manifest_path=None):
    """Load and strictly validate the inference-only manifest schema."""
    spec = dataset_spec(dataset)
    path = Path(manifest_path) if manifest_path else spec['inference_manifest']
    doc = read_json(path)
    if not isinstance(doc, dict) or not isinstance(doc.get('pairs'), list):
        raise ValueError(f'{dataset}: inference manifest must have pairs list')
    rows = doc['pairs']
    if len(rows) != spec['n_pairs']:
        raise ValueError(f'{dataset}: inference manifest expected {spec["n_pairs"]} pairs, got {len(rows)}')
    allowed = set(spec['fields'])
    forbidden = {'source_pose', 'target_pose', 'overlap', 'source_depth_gt', 'depth_file',
                 'T_gt', 'T_gt_c2i', 'T_gt_i2c', 'cloud_to_image', 'notes'}
    ids = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f'{dataset}: row {i} must be dict')
        keys = set(r.keys())
        if keys != allowed:
            raise ValueError(f'{dataset}: row {i} fields mismatch: {sorted(keys)} != {sorted(allowed)}')
        if keys & forbidden:
            raise ValueError(f'{dataset}: row {i} has forbidden GT fields')
        if not isinstance(r.get('pair_id'), str) or not r['pair_id']:
            raise ValueError(f'{dataset}: row {i} bad pair_id')
        for k in ('image_file', 'cloud_file', 'target_cloud'):
            if not isinstance(r.get(k), str) or not r[k]:
                raise ValueError(f'{dataset}: row {i} bad {k}')
        if dataset != '7scenes' and (not isinstance(r.get('intrinsics'), str) or not r['intrinsics']):
            raise ValueError(f'{dataset}: row {i} bad intrinsics')
        if dataset == 'rgbdv2' and (not isinstance(r.get('source_rgb'), str) or not r['source_rgb']):
            raise ValueError(f'{dataset}: row {i} bad source_rgb')
        ids.append(r['pair_id'])
    if len(set(ids)) != len(ids):
        raise ValueError(f'{dataset}: duplicate pair_id in inference manifest')
    # meta checks (keys differ across datasets)
    if dataset in ('7scenes', 'scannet'):
        meta = doc.get('meta') or {}
        if meta.get('dataset') != dataset or int(meta.get('n', -1)) != int(spec['n_pairs']):
            raise ValueError(f'{dataset}: inference manifest meta mismatch')
    else:
        if int(doc.get('n_pairs', -1)) != int(spec['n_pairs']):
            raise ValueError('rgbdv2: inference manifest n_pairs mismatch')
    return path, rows


def parse_inputs(dataset, row):
    """Resolve dataset-specific input paths and intrinsics (inference-only)."""
    spec = dataset_spec(dataset)
    base = Path(spec['base'])
    image_rel = row['image_file']
    cloud_rel = row['cloud_file']
    if dataset == '7scenes':
        K = K7.copy()
    else:
        K = np.loadtxt(row['intrinsics'], dtype=np.float64).reshape(3, 3)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError(f'{dataset}: invalid camera intrinsics')
    paths = dict(
        base=base,
        da3=base / 'da3' / image_rel.replace('.png', '.npy'),
        src_cache=base / 'structural_cache/src' / image_rel.replace('.png', '.npz'),
        tgt_cache=base / 'structural_cache/tgt_conf_adap_v2' / cloud_rel.replace('.npy', '.npz'),
        target_cloud=Path(row['target_cloud']),
    )
    for k in ('da3', 'src_cache', 'tgt_cache', 'target_cloud'):
        if not paths[k].is_file():
            raise FileNotFoundError(f'{dataset}: missing {k}: {paths[k]}')
    return dict(K=K, paths=paths)


def _valid_shape_cache(z, label):
    for k in ('P', 'NP', 'wP'):
        if k not in z.files:
            raise ValueError(f'{label}: missing {k}')
    P = z['P']; N = z['NP']; w = z['wP']
    if P.ndim != 2 or P.shape[1] != 3 or N.shape != P.shape or w.shape != (P.shape[0],):
        raise ValueError(f'{label}: bad shapes {P.shape} {N.shape} {w.shape}')
    if len(P) == 0 or not (np.isfinite(P).all() and np.isfinite(N).all() and np.isfinite(w).all()):
        raise ValueError(f'{label}: empty/nonfinite cache')
    return P, N, w


def numeric_dedup(Ts, atol=DEDUP_ATOL):
    if not isinstance(Ts, list) or not Ts:
        raise ValueError('numeric_dedup: empty')
    kept = []
    kept_T = []
    dup_of = [None] * len(Ts)
    for i, T in enumerate(Ts):
        T = np.asarray(T, dtype=np.float64)
        if not valid_T(T):
            raise ValueError(f'numeric_dedup: invalid T at {i}')
        hit = None
        for k, j in enumerate(kept):
            if np.allclose(T, kept_T[k], rtol=0.0, atol=float(atol)):
                hit = j
                break
        if hit is None:
            kept.append(i)
            kept_T.append(T)
        else:
            dup_of[i] = hit
    return kept, dup_of


def zscore_population(v):
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError('zscore: empty/nonfinite')
    mu = float(x.mean())
    sd = float(x.std(ddof=0))
    if not (np.isfinite(mu) and np.isfinite(sd)):
        raise ValueError('zscore: nonfinite moments')
    if sd <= ZSCORE_STD_EPS:
        return np.zeros_like(x)
    return (x - mu) / sd


def m_dual_select(channels):
    """Validate 7 channel vectors and select first argmax of frozen M_dual."""
    n = None
    for k in SELECTOR_ORDER:
        if k not in channels:
            raise ValueError(f'missing channel {k}')
        v = np.asarray(channels[k], dtype=np.float64).reshape(-1)
        if n is None:
            n = len(v)
        elif len(v) != n:
            raise ValueError(f'channel length mismatch {k}')
        if n == 0 or not np.isfinite(v).all():
            raise ValueError(f'empty/nonfinite channel {k}')
    z = {k: zscore_population(channels[k]) for k in SELECTOR_ORDER}
    scores = np.zeros(n, dtype=np.float64)
    for k, w in zip(SELECTOR_ORDER, SELECTOR_WEIGHTS):
        scores += float(w) * z[k]
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite M_dual scores')
    bi = int(np.argmax(scores))
    return bi, scores, z


ALLOWED_SOURCES = ('anchor', 'd4', 'sp_raw', 'sp_filled')


def validate_selection_fields(obj, pair_id):
    """Shared strict schema/count validation for one success pose record/row."""
    if not isinstance(obj, dict):
        raise ValueError(f'{pair_id}: record must be dict')
    src = obj.get('selected_source')
    if src not in ALLOWED_SOURCES:
        raise ValueError(f'{pair_id}: bad selected_source {src!r}')
    rank = obj.get('selected_rank')
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise ValueError(f'{pair_id}: bad selected_rank {rank!r}')
    cid = obj.get('selected_candidate_id')
    if not isinstance(cid, str) or cid != f'{pair_id}|{src}|r{rank}':
        raise ValueError(f'{pair_id}: bad selected_candidate_id {cid!r}')
    si = obj.get('selected_index')
    if isinstance(si, bool) or not isinstance(si, int) or si < 0:
        raise ValueError(f'{pair_id}: bad selected_index {si!r}')
    sc = obj.get('selected_score')
    if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not np.isfinite(float(sc)):
        raise ValueError(f'{pair_id}: bad selected_score {sc!r}')
    praw = obj.get('pool_size_raw'); puni = obj.get('pool_size_unique')
    for k, v in (('pool_size_raw', praw), ('pool_size_unique', puni)):
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise ValueError(f'{pair_id}: bad {k} {v!r}')
    if not (1 <= puni <= praw):
        raise ValueError(f'{pair_id}: pool_size_unique/raw relation invalid {puni}/{praw}')
    if si >= puni:
        raise ValueError(f'{pair_id}: selected_index out of range {si} >= {puni}')
    scnt = obj.get('stream_counts')
    if not isinstance(scnt, dict) or set(scnt.keys()) != set(ALLOWED_SOURCES):
        raise ValueError(f'{pair_id}: stream_counts keys invalid')
    cnts = {}
    for k in ALLOWED_SOURCES:
        v = scnt.get(k)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f'{pair_id}: stream_counts[{k}] must strict int')
        cnts[k] = v
    if cnts['anchor'] != 1:
        raise ValueError(f'{pair_id}: stream_counts.anchor must be 1')
    if any(cnts[k] <= 0 for k in ('d4', 'sp_raw', 'sp_filled')):
        raise ValueError(f'{pair_id}: required non-anchor stream empty {cnts}')
    if sum(cnts.values()) != praw:
        raise ValueError(f'{pair_id}: sum(stream_counts) != pool_size_raw {cnts} vs {praw}')
    if rank >= cnts[src]:
        raise ValueError(f'{pair_id}: selected_rank out of stream range {rank} >= {cnts[src]}')
    return True


def _valid_T_list(Ts, label):
    out = []
    for i, T in enumerate(Ts):
        T = np.asarray(T, dtype=np.float64)
        if not valid_T(T):
            raise StageError(label, f'invalid T at {i}')
        out.append(T)
    return out


def infer_pair(dataset, row, debug=False):
    """End-to-end inference for one pair: input -> one original pose T_i2c."""
    t_all = time.perf_counter()
    stage_times = {}
    stage = 'input'
    try:
        t0 = time.perf_counter()
        inp = parse_inputs(dataset, row)
        Ds = np.load(inp['paths']['da3']).astype(np.float32)
        Q = np.load(inp['paths']['target_cloud']).astype(np.float64)
        K = inp['K']
        if Ds.ndim != 2 or Ds.shape[0] <= 0 or Ds.shape[1] <= 0 or not np.isfinite(Ds).all():
            raise ValueError('bad source DA3 depth shape/finite')
        if Q.ndim != 2 or Q.shape[1] != 3 or len(Q) == 0 or not np.isfinite(Q).all():
            raise ValueError('bad target cloud shape/finite')
        H, W = Ds.shape
        z_src = np.load(inp['paths']['src_cache'])
        z_tgt = np.load(inp['paths']['tgt_cache'])
        Ps_raw, NPs_raw, wPs_raw = _valid_shape_cache(z_src, 'src_cache')
        Qt_raw, NPt_raw, wQt_raw = _valid_shape_cache(z_tgt, 'tgt_cache')
        stage_times['input'] = time.perf_counter() - t0

        stage = 'anchor'
        t0 = time.perf_counter()
        T_anchor, anchor_score, _ = solve_continuous(
            Ps_raw, NPs_raw, wPs_raw, Qt_raw, NPt_raw, wQt_raw,
            seeds=(0, 1), stage2_top=4)
        T_anchor = np.asarray(T_anchor, dtype=np.float64)
        if not valid_T(T_anchor):
            raise ValueError('invalid anchor T')
        stage_times['anchor'] = time.perf_counter() - t0

        stage = 'd4'
        t0 = time.perf_counter()
        Ps64 = np.asarray(Ps_raw, dtype=np.float64)
        NPs64 = np.asarray(NPs_raw, dtype=np.float64)
        wPs64 = np.asarray(wPs_raw, dtype=np.float64)
        Qt64 = np.asarray(Qt_raw, dtype=np.float64)
        NPt64 = np.asarray(NPt_raw, dtype=np.float64)
        wQt64 = np.asarray(wQt_raw, dtype=np.float64)
        _, _, uniq_d4 = solve_continuous(
            Ps64, NPs64, wPs64, Qt64, NPt64, wQt64,
            seeds=(0, 1), stage2_top=4, n_cand_top=20)
        if not isinstance(uniq_d4, list) or not uniq_d4:
            raise ValueError('D4 returned empty candidate list')
        d4_Ts = []
        for i, item in enumerate(uniq_d4):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f'bad D4 candidate item {i}')
            T = np.asarray(item[1], dtype=np.float64)
            if not valid_T(T):
                raise ValueError(f'invalid D4 T at rank {i}')
            d4_Ts.append(T)
        stage_times['d4'] = time.perf_counter() - t0

        stage = 'representation_build'
        t0 = time.perf_counter()
        obj_raw, data_raw = build_representation_inputs(
            Ds, Q, K, H, W, source_rep='dense_source_grid',
            target_rep='raw_target_field', source_proxy_contract='representation')
        obj_fill, data_fill = build_representation_inputs(
            Ds, Q, K, H, W, source_rep='dense_source_grid',
            target_rep='filled_target_field', source_proxy_contract='representation')
        stage_times['representation_build'] = time.perf_counter() - t0

        stage = 'sp_raw'
        t0 = time.perf_counter()
        res_raw = propose_structural_prior(
            obj_raw, data_raw, record_trajectory=False, rotation_opt=True,
            translation_prior='corr', rng_mode='independent')
        cands_raw = res_raw.get('candidates')
        if not isinstance(cands_raw, list) or not cands_raw:
            raise ValueError('SP_raw returned empty candidates')
        sp_raw_Ts = []
        for i, c in enumerate(cands_raw):
            if not isinstance(c, dict) or 'T' not in c:
                raise ValueError(f'bad SP_raw candidate {i}')
            if 'rank' in c and int(c['rank']) != i:
                raise ValueError(f'SP_raw non-sequential rank at {i}')
            T = np.asarray(c['T'], dtype=np.float64)
            if not valid_T(T):
                raise ValueError(f'invalid SP_raw T at rank {i}')
            sp_raw_Ts.append(T)
        stage_times['sp_raw'] = time.perf_counter() - t0

        stage = 'sp_filled'
        t0 = time.perf_counter()
        res_fill = propose_structural_prior(
            obj_fill, data_fill, record_trajectory=False, rotation_opt=True,
            translation_prior='corr', rng_mode='independent')
        cands_fill = res_fill.get('candidates')
        if not isinstance(cands_fill, list) or not cands_fill:
            raise ValueError('SP_filled returned empty candidates')
        sp_fill_Ts = []
        for i, c in enumerate(cands_fill):
            if not isinstance(c, dict) or 'T' not in c:
                raise ValueError(f'bad SP_filled candidate {i}')
            if 'rank' in c and int(c['rank']) != i:
                raise ValueError(f'SP_filled non-sequential rank at {i}')
            T = np.asarray(c['T'], dtype=np.float64)
            if not valid_T(T):
                raise ValueError(f'invalid SP_filled T at rank {i}')
            sp_fill_Ts.append(T)
        stage_times['sp_filled'] = time.perf_counter() - t0

        stage = 'dedup'
        t0 = time.perf_counter()
        raw_specs = [('anchor', 0)]
        raw_Ts = [T_anchor]
        for src, Tlist in (('d4', d4_Ts), ('sp_raw', sp_raw_Ts), ('sp_filled', sp_fill_Ts)):
            for i, T in enumerate(Tlist):
                raw_specs.append((src, i)); raw_Ts.append(T)
        kept_idx, dup_of = numeric_dedup(raw_Ts)
        if not kept_idx or kept_idx[0] != 0:
            raise ValueError('dedup lost anchor at index 0')
        specs = [raw_specs[i] for i in kept_idx]
        Ts_unique = [raw_Ts[i] for i in kept_idx]
        ids_unique = [f"{row['pair_id']}|{s}|r{r}" for s, r in specs]
        stage_times['dedup'] = time.perf_counter() - t0

        stage = 'channels_d5'
        t0 = time.perf_counter()
        obj_search, obj_sel = make_d5_objectives(dataset, row, base=inp['paths']['base'])
        X = candidate_rotvec_translation(Ts_unique)
        s_search = np.asarray(obj_search.score_batch(X, sg=D5_SG, st=D5_ST), dtype=np.float64).reshape(-1)
        s_sel = np.asarray(obj_sel.score_batch(X, sg=D5_SG, st=D5_ST), dtype=np.float64).reshape(-1)
        if s_search.shape != (len(Ts_unique),) or s_sel.shape != (len(Ts_unique),):
            raise ValueError('D5 score_batch length mismatch')
        d5 = s_sel + D5_SEARCH_WEIGHT * s_search
        stage_times['channels_d5'] = time.perf_counter() - t0

        stage = 'channels_fixedfield'
        t0 = time.perf_counter()
        c_raw = obj_raw.score_components(Ts_unique)
        c_fill = obj_fill.score_components(Ts_unique)
        raw_nd = np.asarray(c_raw['normal_dot'], dtype=np.float64).reshape(-1)
        raw_ec = np.asarray(c_raw['edge_cd'], dtype=np.float64).reshape(-1)
        fill_nd = np.asarray(c_fill['normal_dot'], dtype=np.float64).reshape(-1)
        fill_ec = np.asarray(c_fill['edge_cd'], dtype=np.float64).reshape(-1)
        stage_times['channels_fixedfield'] = time.perf_counter() - t0

        stage = 'channels_rot_nn'
        t0 = time.perf_counter()
        normals = load_rotation_normals(dataset, row, base=inp['paths']['base'])
        rot = np.asarray(rotation_evidence_scores(
            Ts_unique, normals['ns'], normals['ws'],
            normals['nt'], normals['wt']), dtype=np.float64).reshape(-1)
        sample = load_nn_sample(dataset, row, base=inp['paths']['base'])
        nn = np.asarray(nn_abs_scores(Ts_unique, sample), dtype=np.float64).reshape(-1)
        stage_times['channels_rot_nn'] = time.perf_counter() - t0

        stage = 'select'
        t0 = time.perf_counter()
        channels = dict(
            d5=d5, raw_normal_dot=raw_nd, fill_normal_dot=fill_nd,
            raw_edge_cd=raw_ec, fill_edge_cd=fill_ec, rot=rot, nn=nn)
        bi, scores, z = m_dual_select(channels)
        if len(Ts_unique) != len(scores):
            raise ValueError('selected channel/candidate length mismatch')
        T_out = Ts_unique[bi]
        stage_times['select'] = time.perf_counter() - t0

        stage = 'output'
        t0 = time.perf_counter()
        if not valid_T(T_out):
            raise ValueError('invalid selected T')
        stage_times['output'] = time.perf_counter() - t0
        stage_times['total'] = time.perf_counter() - t_all
        rec = dict(
            pair_id=row['pair_id'], scene=row.get('scene'), status='ok',
            T=T_out.tolist(),
            selected_candidate_id=ids_unique[bi],
            selected_source=specs[bi][0],
            selected_rank=int(specs[bi][1]),
            selected_index=int(bi),
            selected_score=float(scores[bi]),
            pool_size_raw=len(raw_Ts), pool_size_unique=len(Ts_unique),
            stream_counts=dict(anchor=1, d4=len(d4_Ts),
                               sp_raw=len(sp_raw_Ts), sp_filled=len(sp_fill_Ts)),
            dedup_kept_indices=[int(x) for x in kept_idx],
            stage_timing_s={k: float(v) for k, v in stage_times.items()},
            T_sha256=hashlib.sha256(np.ascontiguousarray(T_out, dtype=np.float64).tobytes()).hexdigest(),
        )
        if debug:
            rec['debug'] = dict(
                raw_specs=[[s, int(r)] for s, r in raw_specs],
                raw_ids=[f"{row['pair_id']}|{s}|r{r}" for s, r in raw_specs],
                kept_indices=[int(x) for x in kept_idx],
                dup_of=[None if x is None else int(x) for x in dup_of],
                specs=[[s, int(r)] for s, r in specs],
                candidate_ids=ids_unique,
                Ts=[T.tolist() for T in Ts_unique],
                raw_Ts=[T.tolist() for T in raw_Ts],
                channels={k: [float(x) for x in channels[k]] for k in SELECTOR_ORDER},
                zscores={k: [float(x) for x in z[k]] for k in SELECTOR_ORDER},
                scores=[float(x) for x in scores],
                selected_index=int(bi),
                selected_candidate_id=ids_unique[bi],
                selected_source=specs[bi][0],
                selected_rank=int(specs[bi][1]),
            )
        return rec
    except Exception as e:
        if isinstance(e, StageError):
            raise
        raise StageError(stage, str(e), traceback.format_exc())


def _input_file_paths(dataset, row, inp):
    files = dict(da3=inp['paths']['da3'], src_cache=inp['paths']['src_cache'],
                 tgt_cache=inp['paths']['tgt_cache'], target_cloud=inp['paths']['target_cloud'])
    if dataset != '7scenes':
        files['intrinsics'] = Path(row['intrinsics'])
    return files


def _fingerprint_bundle(dataset, row, manifest_sha, inp, hashers):
    files = _input_file_paths(dataset, row, inp)
    row_sha = sha256_json(row)
    code_fp, _ = code_fingerprint()
    content = {}; stat = {}
    for k, p in files.items():
        st = p.stat()
        stat[k] = dict(path=str(p.resolve()), size=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
        content[k] = hashers(k, p)
    K_sha = sha256_json(np.asarray(inp['K'], dtype=np.float64).tolist())
    input_fp = sha256_json(dict(dataset=dataset, manifest_sha256=manifest_sha,
                                row=row, row_sha256=row_sha, content=content,
                                K_sha256=K_sha))
    stat_fp = sha256_json(dict(dataset=dataset, manifest_sha256=manifest_sha,
                               row_sha256=row_sha, stat=stat, K_sha256=K_sha))
    return dict(code_fingerprint=code_fp, manifest_sha256=manifest_sha,
                row_sha256=row_sha, K_sha256=K_sha, content_sha256=content,
                input_fingerprint=input_fp, stat_fingerprint=stat_fp)


def pair_fingerprints(dataset, row, manifest_sha):
    """Content + stat + K fingerprints for resume safety (inference-side files only)."""
    inp = parse_inputs(dataset, row)
    return _fingerprint_bundle(dataset, row, manifest_sha, inp, lambda k, p: sha256_file(p))


def pair_fingerprints_cached(dataset, row, manifest_sha, hash_cache):
    """Same full content fingerprint with per-path SHA cache for main-process reuse checks."""
    inp = parse_inputs(dataset, row)
    def h(k, p):
        key = str(p.resolve())
        if key not in hash_cache:
            hash_cache[key] = sha256_file(p)
        return hash_cache[key]
    return _fingerprint_bundle(dataset, row, manifest_sha, inp, h)


def pair_stat_fingerprint(dataset, row, manifest_sha):
    """Lightweight stat/row/K/stat fingerprint matching pair_fingerprints() (stat only)."""
    inp = parse_inputs(dataset, row)
    # compute stat/K bundle without hashing file contents
    files = _input_file_paths(dataset, row, inp)
    row_sha = sha256_json(row)
    code_fp, _ = code_fingerprint()
    stat = {}
    for k, p in files.items():
        st = p.stat()
        stat[k] = dict(path=str(p.resolve()), size=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    K_sha = sha256_json(np.asarray(inp['K'], dtype=np.float64).tolist())
    stat_fp = sha256_json(dict(dataset=dataset, manifest_sha256=manifest_sha,
                               row_sha256=row_sha, stat=stat, K_sha256=K_sha))
    return dict(code_fingerprint=code_fp, manifest_sha256=manifest_sha,
                row_sha256=row_sha, K_sha256=K_sha, stat_fingerprint=stat_fp)
