"""D4-PriorFusion: training-free, GT-free single-pose inference helpers.

Only two original structural fields are loaded:
  source structural_cache/src (point_cache_2500)
  target structural_cache/tgt_conf_adap_v2 (filled_target_field)
SP's normal-prior rotations + normal-conditioned FFT translation peaks are
used ONLY to initialize D4 Stage-1 DE population slots. All candidates are
produced by D4 (DE raw + weighted ICP/Umeyama proposal refine + Stage2) and
scored by the frozen D5 composite likelihood as the sole final selector.
No extra dense fields, no SP branch/subpool/quota, no M_dual channels/weights,
no GT and no threshold classification.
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
from scipy.optimize import differential_evolution
from scipy.spatial.transform import Rotation as Rot

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.freereg_coarsepose.continuous_global import ContinuousObjective
from experiments.freereg_biedge.baseline_fixes import umeyama_points
from experiments.freereg_coarsepose.eval_agreement_v2 import valid_T
from experiments.freereg_swapview.structural_prior_proposal import (
    N_ROT_STARTS, NORMAL_SAMPLES, NORMAL_KAPPA, NORMAL_MAXITER, NORMAL_SEED,
    CORR_VOXEL, CORR_SMOOTH, CORR_NORMAL_W, CORR_PEAKS,
    CORR_DIVERSITY_SCALE, CORR_TRANS_BOUND,
    normal_prior_rotations, correlation_peaks,
)
from experiments.freereg_swapview.anchor_d5_selector import (
    D5_OBJ_SEL, D5_OBJ_SEARCH, D5_SEARCH_WEIGHT, D5_SG, D5_ST,
)

D4PRIOR_VERSION = 'd4prior_fusion_v1_20261222'
ARMS = ('D4_BASE', 'D4_EXP', 'D4_INIT_RAND', 'D4_PRIOR_NOROT',
        'D4_PRIOR_NOFFT', 'D4_MAIN', 'D4_FULL_FALLBACK')
DEFAULT_ARM = 'D4_MAIN'
INIT_PRIOR_SLOTS = 30
D4_SEEDS_EXPANDED = (0, 1, 2, 3)
D4_SIGMAS = (0.20, 0.12)
D4_MAXITER = 35
D4_POPSIZE = 10
D4_TRANS_BOUND = 2.0
D4_REFINE_ITERS = 25
D4_STAGE2_TOP = 4
D4_STAGE2_MAXITER = 25
D4_STAGE2_POPSIZE = 10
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
    '7scenes_val': dict(
        n_pairs=322,
        base=ROOT / 'output/freereg_swapview/d1a_val_confirm/base',
        inference_manifest=ROOT / 'output/freereg_d4prior/val322_inference_manifest.json',
        fields=('pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud'),
        gt_manifest=ROOT / 'output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json',
    ),
    '7scenes_dev28': dict(
        n_pairs=28,
        base=ROOT / 'output/freereg_swapview/d1a_val_confirm/base',
        inference_manifest=ROOT / 'output/freereg_d4prior/val322_dev28_inference_manifest.json',
        fields=('pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud'),
        gt_manifest=None,
    ),
}
FILE_PREFIX = {'7scenes': '7s', 'scannet': 'sn', 'rgbdv2': 'rgbdv2',
               '7scenes_val': 'val322', '7scenes_dev28': 'dev28'}
OUT = ROOT / 'output/freereg_d4prior'

CODE_FILES = (
    'experiments/freereg_d4prior/d4prior_common.py',
    'experiments/freereg_d4prior/run_pose_d4prior.py',
    'experiments/freereg_d4prior/run_fallback_pose.py',
    'experiments/freereg_d4prior/eval_d4prior.py',
    'experiments/freereg_d4prior/check_target_fallback.py',
    'experiments/freereg_mvf_d4d5/mvf_common.py',
    'experiments/freereg_mvf_d4d5/run_mvf_d4d5.py',
    'experiments/freereg_mvf_d4d5/test_mvf_units.py',
    'experiments/freereg_multirep/multirep_common.py',
    'experiments/freereg_coarsepose/continuous_global.py',
    'experiments/freereg_coarsepose/eval_agreement_v2.py',
    'experiments/freereg_coarsepose/target_rendered_field.py',
    'experiments/freereg_coarsepose/thresholdfree_features.py',
    'experiments/freereg_swapview/structural_prior_proposal.py',
    'experiments/freereg_swapview/fixed_field_proposal.py',
    'experiments/freereg_swapview/anchor_d5_selector.py',
    'experiments/freereg_swapview/swapview_common.py',
    'experiments/freereg_swapview/d1d3_core.py',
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


def ensure_output_path(path):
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
        python=sys.version.split()[0], numpy=np.__version__,
        platform=platform.platform(), code=recs,
        arm_constants=dict(arms=list(ARMS), d4_version=D4PRIOR_VERSION,
                           init_prior_slots=INIT_PRIOR_SLOTS,
                           d4_seeds_expanded=list(D4_SEEDS_EXPANDED),
                           d4_sigmas=list(D4_SIGMAS),
                           d4_maxiter=D4_MAXITER, d4_popsize=D4_POPSIZE,
                           d4_trans_bound=D4_TRANS_BOUND,
                           d4_refine_iters=D4_REFINE_ITERS,
                           d4_stage2_top=D4_STAGE2_TOP,
                           d4_stage2_maxiter=D4_STAGE2_MAXITER,
                           d4_stage2_popsize=D4_STAGE2_POPSIZE,
                           dedup_atol=DEDUP_ATOL),
        d5=dict(obj_sel=D5_OBJ_SEL, obj_search=D5_OBJ_SEARCH,
                search_weight=D5_SEARCH_WEIGHT, sg=D5_SG, st=D5_ST),
        prior=dict(n_rot_starts=N_ROT_STARTS, normal_samples=NORMAL_SAMPLES,
                   normal_kappa=NORMAL_KAPPA, normal_maxiter=NORMAL_MAXITER,
                   normal_seed=NORMAL_SEED, corr_voxel=CORR_VOXEL,
                   corr_smooth=CORR_SMOOTH, corr_normal_w=CORR_NORMAL_W,
                   corr_peaks=CORR_PEAKS,
                   corr_diversity_scale=CORR_DIVERSITY_SCALE,
                   corr_trans_bound=CORR_TRANS_BOUND),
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


def validate_pair_id(pid):
    if not isinstance(pid, str) or not pid or len(pid) > 128:
        raise ValueError('bad pair_id')
    if pid in ('.', '..') or '..' in pid or '/' in pid or '\\' in pid:
        raise ValueError(f'unsafe pair_id {pid!r}')
    import re as _re
    if not _re.match(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$', pid):
        raise ValueError(f'unsafe pair_id {pid!r}')
    return pid


def load_inference_manifest(dataset, manifest_path=None):
    spec = dataset_spec(dataset)
    path = Path(manifest_path) if manifest_path else spec['inference_manifest']
    doc = read_json(path)
    if not isinstance(doc, dict) or not isinstance(doc.get('pairs'), list):
        raise ValueError(f'{dataset}: inference manifest must have pairs list')
    rows = doc['pairs']
    if len(rows) != spec['n_pairs']:
        raise ValueError(f'{dataset}: expected {spec["n_pairs"]} pairs, got {len(rows)}')
    allowed = set(spec['fields'])
    forbidden = {'source_pose', 'target_pose', 'overlap', 'source_depth_gt',
                 'depth_file', 'T_gt', 'T_gt_c2i', 'T_gt_i2c', 'cloud_to_image',
                 'notes', 'image_pose', 'cloud_pose'}
    ids = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f'{dataset}: row {i} must be dict')
        keys = set(r.keys())
        if keys != allowed:
            raise ValueError(f'{dataset}: row {i} fields mismatch: {sorted(keys)} != {sorted(allowed)}')
        if keys & forbidden:
            raise ValueError(f'{dataset}: row {i} has forbidden GT fields')
        try:
            validate_pair_id(r.get('pair_id'))
        except ValueError:
            raise ValueError(f'{dataset}: bad pair_id row {i}')
        for k in ('image_file', 'cloud_file', 'target_cloud'):
            if not isinstance(r.get(k), str) or not r[k]:
                raise ValueError(f'{dataset}: bad {k} row {i}')
        if dataset in ('scannet', 'rgbdv2'):
            if not isinstance(r.get('intrinsics'), str) or not r['intrinsics']:
                raise ValueError(f'{dataset}: bad intrinsics row {i}')
        if dataset == 'rgbdv2':
            if not isinstance(r.get('source_rgb'), str) or not r['source_rgb']:
                raise ValueError('rgbdv2: bad source_rgb')
        ids.append(r['pair_id'])
    if len(set(ids)) != len(ids):
        raise ValueError(f'{dataset}: duplicate pair_id in inference manifest')
    return path, rows


def parse_inputs(dataset, row):
    spec = dataset_spec(dataset)
    base = Path(spec['base'])
    image_rel = row['image_file']; cloud_rel = row['cloud_file']
    if dataset in ('7scenes', '7scenes_val', '7scenes_dev28'):
        K = K7.copy()
    else:
        K = np.loadtxt(row['intrinsics'], dtype=np.float64).reshape(3, 3)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError(f'{dataset}: invalid camera intrinsics')
    paths = dict(
        base=base,
        src_cache=base / 'structural_cache/src' / image_rel.replace('.png', '.npz'),
        tgt_cache=base / 'structural_cache/tgt_conf_adap_v2' / cloud_rel.replace('.npy', '.npz'),
        target_cloud=Path(row['target_cloud']),
    )
    for k in ('src_cache', 'tgt_cache', 'target_cloud'):
        if not paths[k].is_file():
            raise FileNotFoundError(f'{dataset}: missing {k}: {paths[k]}')
    return dict(K=K, paths=paths)


def _load_struct_cache(path, label):
    path = Path(path)
    z = np.load(path)
    for k in ('P', 'NP', 'wP'):
        if k not in z.files:
            raise ValueError(f'{label}: missing {k}')
    P = np.asarray(z['P'], dtype=np.float64)
    N = np.asarray(z['NP'], dtype=np.float64)
    w = np.asarray(z['wP'], dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or N.shape != P.shape or w.shape != (len(P),):
        raise ValueError(f'{label}: bad shapes {P.shape} {N.shape} {w.shape}')
    if len(P) == 0 or not (np.isfinite(P).all() and np.isfinite(N).all() and np.isfinite(w).all()):
        raise ValueError(f'{label}: empty/nonfinite cache')
    return P, N, w


@lru_cache(maxsize=2048)
def _cache_sha256(path_str):
    return sha256_file(path_str)


def pair_fingerprints(dataset, row, manifest_sha):
    inp = parse_inputs(dataset, row)
    row_sha = sha256_json({k: row[k] for k in DATASETS[dataset]['fields']})
    K_sha = hashlib.sha256(np.ascontiguousarray(inp['K'], dtype=np.float64).tobytes()).hexdigest()
    src_sha = _cache_sha256(str(inp['paths']['src_cache']))
    tgt_sha = _cache_sha256(str(inp['paths']['tgt_cache']))
    content = dict(dataset=dataset, pair_id=row['pair_id'], row_sha256=row_sha,
                   K_sha256=K_sha, src_cache_sha256=src_sha,
                   tgt_cache_sha256=tgt_sha)
    return dict(code_fingerprint=code_fingerprint()[0],
                manifest_sha256=manifest_sha, row_sha256=row_sha,
                K_sha256=K_sha, cache_sha256=sha256_json(dict(src=src_sha, tgt=tgt_sha)),
                input_fingerprint=sha256_json(content),
                stat_fingerprint=sha256_json(dict(
                    src=str(inp['paths']['src_cache']), tgt=str(inp['paths']['tgt_cache']),
                    target_cloud=str(inp['paths']['target_cloud']))))


def pair_fingerprints_cached(dataset, row, manifest_sha, cache=None):
    key = (dataset, row['pair_id'], manifest_sha)
    if cache is not None and key in cache:
        return cache[key]
    fp = pair_fingerprints(dataset, row, manifest_sha)
    if cache is not None:
        cache[key] = fp
    return fp


# ---------------- prior hypothesis generation ----------------

def _oriented_unit_normals_full(P, N):
    """Row-aligned oriented unit normals for FFT; invalid rows are zero."""
    P = np.asarray(P, dtype=np.float64); N = np.asarray(N, dtype=np.float64)
    nrm = np.linalg.norm(N, axis=1)
    ok = np.isfinite(nrm) & (nrm > 1e-12) & np.isfinite(N).all(axis=1) & np.isfinite(P).all(axis=1)
    U = np.zeros_like(N, dtype=np.float64)
    if ok.any():
        U[ok] = N[ok] / nrm[ok, None]
        flip = np.sum(U * P, axis=1) > 0.0
        U[flip] = -U[flip]
    return U, ok


def _oriented_unit_normals(P, N):
    U, ok = _oriented_unit_normals_full(P, N)
    return U[ok]


def _prior_local_weights(w):
    w = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    s = float(w.sum())
    if not np.isfinite(s) or s <= 1e-12:
        raise StageError('prior', 'degenerate/zero prior weights')
    return w / s


def _random_prior_x(count=512, seed=12345):
    rng = np.random.RandomState(int(seed))
    X = []
    for _ in range(int(count)):
        rv = rng.uniform(-np.pi, np.pi, size=3)
        t = rng.uniform(-CORR_TRANS_BOUND, CORR_TRANS_BOUND, size=3)
        X.append(np.r_[rv, t])
    return np.asarray(X, dtype=np.float64)


def build_prior_poses(P_s, NP_s, w_s, P_t, NP_t, w_t, arm):
    """Return prior state vectors x=[rotvec,t] for DE initialization only.

    No scoring/ranking pool and no candidate retention happen here.
    """
    if arm == 'D4_INIT_RAND':
        return _random_prior_x(count=N_ROT_STARTS * CORR_PEAKS, seed=12345), dict(kind='random')
    if arm not in ('D4_MAIN', 'D4_PRIOR_NOROT', 'D4_PRIOR_NOFFT'):
        return None, dict(kind='none')
    Ns_full, valid_s = _oriented_unit_normals_full(P_s, NP_s)
    Nt_full, valid_t = _oriented_unit_normals_full(P_t, NP_t)
    Ns_valid = Ns_full[valid_s]
    Nt_valid = Nt_full[valid_t]
    if len(Ns_valid) < 2 or len(Nt_valid) < 2:
        raise StageError('prior', 'too few valid oriented unit normals')
    ws = _prior_local_weights(w_s)
    wt = _prior_local_weights(w_t)
    optimize = (arm != 'D4_PRIOR_NOROT')
    rots = normal_prior_rotations(Ns_valid, Nt_valid, optimize=bool(optimize),
                                  rng_mode='independent')
    if not rots:
        raise StageError('prior', 'normal prior returned no rotations')
    out = []
    if arm == 'D4_PRIOR_NOFFT':
        rng = np.random.RandomState(int(NORMAL_SEED) + 101)
        for r in rots:
            R = np.asarray(r['R'], dtype=np.float64)
            rv = Rot.from_matrix(R).as_rotvec()
            for _j in range(int(CORR_PEAKS)):
                t = rng.uniform(-CORR_TRANS_BOUND, CORR_TRANS_BOUND, size=3)
                out.append(np.r_[rv, t])
    else:
        for r in rots:
            R = np.asarray(r['R'], dtype=np.float64)
            vals, peaks = correlation_peaks(R, P_s, ws, Ns_full, P_t, wt, Nt_full)
            rv = Rot.from_matrix(R).as_rotvec()
            for t in np.asarray(peaks, dtype=np.float64):
                out.append(np.r_[rv, t])
    if not out:
        raise StageError('prior', 'prior hypothesis list empty')
    X = np.asarray(out, dtype=np.float64)
    if not np.isfinite(X).all():
        raise StageError('prior', 'nonfinite prior hypotheses')
    return X, dict(kind=arm, n_rotations=len(rots), n_hypotheses=len(X),
                   n_source_normals=int(valid_s.sum()), n_target_normals=int(valid_t.sum()),
                   normal_optimize=bool(optimize), translation_prior=(
                       'random' if arm == 'D4_PRIOR_NOFFT' else 'fft_corr'))


# ---------------- D4 search (DE + weighted ICP + Stage2) ----------------

def _clip_pose_x(x, trans_bound):
    x = np.asarray(x, dtype=np.float64).copy()
    x[3:6] = np.clip(x[3:6], -float(trans_bound), float(trans_bound))
    return x


def _d4_search(P, NP, wP, Q, NQ, wQ, *, arm, timer=None):
    t_start = time.perf_counter()
    seeds = D4_SEEDS_EXPANDED if arm != 'D4_BASE' else (0, 1)
    t_prior0 = time.perf_counter()
    prior_X, prior_meta = build_prior_poses(P, NP, wP, Q, NQ, wQ, arm)
    prior_s = float(time.perf_counter() - t_prior0)
    obj_search = ContinuousObjective(P, NP, wP, Q, NQ, wQ, **D5_OBJ_SEARCH)
    obj_sel = ContinuousObjective(P, NP, wP, Q, NQ, wQ, **D5_OBJ_SEL)
    trans_bound = float(D4_TRANS_BOUND)
    bounds = [(-np.pi, np.pi)] * 3 + [(-trans_bound, trans_bound)] * 3
    cands = [(float(obj_sel.score(np.zeros(6))), np.eye(4, dtype=np.float64), 'identity')]
    run_idx = 0
    t_de = 0.0; t_ref = 0.0
    for seed in seeds:
        for sg in D4_SIGMAS:
            t1 = time.perf_counter()
            popsize_eff = max(int(D4_POPSIZE), 1) * 6
            init = np.empty((popsize_eff, 6), dtype=np.float64)
            init[0] = 0.0
            rng_i = np.random.RandomState(int(seed) * 17 + int(sg * 1000))
            for k in range(1, popsize_eff):
                init[k, :3] = rng_i.uniform(-np.pi, np.pi, 3)
                init[k, 3:6] = rng_i.uniform(-trans_bound, trans_bound, 3)
            step = max(3, popsize_eff // 6)
            for k in range(1, popsize_eff, step):
                init[k, :3] = rng_i.normal(0, 0.15, 3)
                init[k, 3:6] = rng_i.normal(0, 0.15, 3)
            n_slots = int(min(INIT_PRIOR_SLOTS, max(0, popsize_eff - 1)))
            if prior_X is not None and n_slots > 0:
                n_prior = len(prior_X)
                for k in range(1, 1 + n_slots):
                    idx = (run_idx * INIT_PRIOR_SLOTS + (k - 1)) % n_prior
                    init[k] = _clip_pose_x(prior_X[idx], trans_bound)
            res = differential_evolution(
                lambda x, s=sg: -obj_search.score(x, s), bounds=bounds,
                maxiter=D4_MAXITER, popsize=D4_POPSIZE, tol=1e-3,
                mutation=(0.5, 1.0), recombination=0.7, polish=False,
                updating='immediate', seed=int(seed * 101 + int(sg * 1000)),
                init=init)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rot.from_rotvec(res.x[:3]).as_matrix()
            T[:3, 3] = res.x[3:6]
            cands.append((float(obj_sel.score(res.x)), T, f'de_raw_s{seed}_sg{sg}'))
            t_de += time.perf_counter() - t1
            t1 = time.perf_counter()
            Tr = obj_search.refine_icp(res.x, iters=D4_REFINE_ITERS, allow_scale=False)
            if not valid_T(Tr):
                raise StageError('d4', f'invalid refined T seed={seed} sg={sg}')
            xr = obj_search.to_x(Tr)
            cands.append((float(obj_sel.score(xr)), np.asarray(Tr, dtype=np.float64),
                          f'de_icp_s{seed}_sg{sg}'))
            t_ref += time.perf_counter() - t1
            run_idx += 1
    # Preserve original solve_continuous candidate ordering/competition:
    # sort raw/refined/identity candidates by D4 sel score desc; Stage2 top K.
    cands_sorted = sorted(cands, key=lambda z: -z[0])
    order = list(range(min(int(D4_STAGE2_TOP), len(cands_sorted))))
    t_s2_0 = time.perf_counter()
    stage2 = []
    for ci, idx in enumerate(order):
        sc, T, _lab = cands_sorted[idx]
        rv = Rot.from_matrix(T[:3, :3]).as_rotvec()
        def ev_t(z, rv=rv):
            return -obj_sel.score(np.concatenate([rv, z]))
        res = differential_evolution(
            ev_t, [(-trans_bound, trans_bound)] * 3,
            maxiter=D4_STAGE2_MAXITER, popsize=D4_STAGE2_POPSIZE,
            seed=ci, polish=False, tol=1e-3, updating='immediate')
        Tn = np.eye(4, dtype=np.float64)
        Tn[:3, :3] = T[:3, :3].copy()
        Tn[:3, 3] = res.x
        stage2.append((Tn, f'stage2_{ci}'))
    stage2_s = float(time.perf_counter() - t_s2_0)
    # original solve_continuous ordering: Stage2 final + sorted raw/refined/identity
    all_Ts = [T for T, _ in stage2] + [T for _, T, _ in cands_sorted]
    labels = [lab for _, lab in stage2] + [lab for _, _, lab in cands_sorted]
    sel_scores = None
    return all_Ts, labels, sel_scores, prior_X, prior_meta, dict(
        de_s=float(t_de), refine_s=float(t_ref), prior_s=float(prior_s),
        stage2_s=float(stage2_s), total_s=float(time.perf_counter() - t_start))


# ---------------- D5 sole final selector ----------------

def _dedup_Ts(Ts, atol=DEDUP_ATOL):
    kept = []; kept_idx = []; kept_T = []
    for i, T in enumerate(Ts):
        T = np.asarray(T, dtype=np.float64)
        if not valid_T(T):
            raise StageError('d5', 'invalid candidate T in dedup')
        hit = False
        for U in kept_T:
            if np.allclose(T, U, rtol=0.0, atol=float(atol)):
                hit = True
                break
        if not hit:
            kept.append(T); kept_idx.append(int(i)); kept_T.append(T)
    return kept, kept_idx


def d5_select(Ts, P, NP, wP, Q, NQ, wQ):
    t0 = time.perf_counter()
    Ts_u, kept_idx = _dedup_Ts(Ts)
    obj_search = ContinuousObjective(P, NP, wP, Q, NQ, wQ, **D5_OBJ_SEARCH)
    obj_sel = ContinuousObjective(P, NP, wP, Q, NQ, wQ, **D5_OBJ_SEL)
    scores = []
    for T in Ts_u:
        x = obj_sel.to_x(T)
        s_sel = float(obj_sel.score(x, D5_SG, D5_ST))
        s_search = float(obj_search.score(x, D5_SG, D5_ST))
        scores.append(s_sel + D5_SEARCH_WEIGHT * s_search)
    if not np.isfinite(scores).all():
        raise StageError('d5', 'nonfinite D5 score')
    bi = int(np.argmax(scores))
    return Ts_u[bi], dict(
        n_candidates=len(Ts_u), selected_index=bi,
        selected_score=float(scores[bi]), scores=[float(s) for s in scores],
        kept_indices=list(kept_idx), d5_s=float(time.perf_counter() - t0))


def infer_pair(dataset, row, arm=DEFAULT_ARM, debug=False):
    if arm not in ARMS:
        raise ValueError(f'unknown arm {arm!r}')
    t_all = time.perf_counter(); stage_times = {}; stage = 'input'
    try:
        t0 = time.perf_counter()
        inp = parse_inputs(dataset, row)
        P_s, NP_s, w_s = _load_struct_cache(inp['paths']['src_cache'], 'src_cache')
        P_t, NP_t, w_t = _load_struct_cache(inp['paths']['tgt_cache'], 'tgt_cache')
        stage_times['input'] = float(time.perf_counter() - t0)
        stage = 'd4'
        Ts, labels, sel_scores, prior_X, prior_meta, d4_t = _d4_search(
            P_s, NP_s, w_s, P_t, NP_t, w_t, arm=arm)
        stage_times['d4'] = float(time.perf_counter() - t0) - stage_times['input']
        stage_times.update({f'd4_{k}': float(v) for k, v in d4_t.items()})
        stage = 'd5'
        T_out, d5m = d5_select(Ts, P_s, NP_s, w_s, P_t, NP_t, w_t)
        stage_times['d5'] = float(d5m['d5_s'])
        kept_idx = d5m['kept_indices']
        labels_u = [labels[i] for i in kept_idx]
        if not valid_T(T_out):
            raise StageError('output', 'invalid selected T')
        stage_times['output'] = 0.0
        stage_times['total'] = float(time.perf_counter() - t_all)
        rec = dict(
            pair_id=row['pair_id'], scene=row.get('scene'), status='ok',
            T=np.asarray(T_out, dtype=np.float64),
            arm=arm, selected_index=int(d5m['selected_index']),
            selected_score=float(d5m['selected_score']),
            n_candidates=int(d5m['n_candidates']),
            prior_meta=prior_meta,
            n_prior_hypotheses=(0 if prior_X is None else int(len(prior_X))),
            stage_timing_s={str(k): float(v) for k, v in stage_times.items()},
            wall_s=float(time.perf_counter() - t_all),
        )
        if debug:
            rec['debug'] = dict(labels=labels_u,
                                kept_indices=[int(x) for x in kept_idx],
                                d5_scores=d5m['scores'])
        return rec
    except StageError:
        raise
    except Exception as e:
        raise StageError(stage, f'{type(e).__name__}: {e}', traceback.format_exc())
