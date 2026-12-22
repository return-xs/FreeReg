"""SSCOF M0 exploratory observation audit: build source/target layout cards.

Training-free/no task training. Source cards come from frozen SAM3 raw owner
map + DA3 depth; target cards come from colorless point cloud geometry only
(fixed-K k-means clusters or dense voxel occupancy peaks; no semantics/labels).
GT is used ONLY in the offline audit/metrics (GT pose vs near/far controls and
frozen bank candidate diagnostic). No default change; no module/formula deploy.

Outputs parseable JSON with:
  - card statistics (counts/weights/owner cells),
  - naive unlabeled layout distance under GT vs near/far controls,
  - frozen-bank candidate ranking diagnostic (selected RR/RRE/RTE/bad, AUC,
    repairs/regressions vs frozen baseline) for each construction pair,
  - target k-means seed stability (K=32 seed0 vs seed1).
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import get_K, T_gt_s2t, MANSN
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
from experiments.freereg_instancefield.instance_field_probe import (
    load_formal, candidate_bank_Ts, build_control_transforms,
)

STRIDE = 4
OWNER_FORMULA_VERSION = 'sscof_owner_v1_20261221_fullinterp_exactgrid_argmax'
SRC_TOPKS = (16, 32)
TGT_KMEANS_KS = (16, 32, 64)
VOXEL_RES = 16
VOXEL_TOP = 32
SUB_BUDGET = 3000
SEED = 0
SAMPLE_SEED = 0
FROZEN_RULE = 'PICF-P1-20261220'
FROZEN_N = 72
FROZEN_N7 = 56
FROZEN_NSN = 16
TGT_VARIANTS = tuple([f'kmeans{k}' for k in TGT_KMEANS_KS] + ['kmeans32_seed1', 'voxel32'])



def _md5(s):
    return hashlib.md5(s.encode()).hexdigest()


def _expected_frozen_pairs():
    """Deterministic frozen 72-pair list (PICF-P1-20261220) from source manifests."""
    dev = json.load(open(ROOT / 'output/freereg_swapview/independent_pairs.json'))['pairs']
    ids7 = [r['pair_id'] for r in dev]
    if len(ids7) != FROZEN_N7 or len(set(ids7)) != FROZEN_N7:
        raise ValueError('canonical 7Scenes dev56 manifest changed')
    sn = json.load(open(MANSN))['pairs']
    by_scene = defaultdict(list)
    for r in sn:
        by_scene[r['scene']].append(r)
    scenes = sorted(by_scene, key=lambda sc: _md5(FROZEN_RULE + ':' + sc))[:FROZEN_NSN]
    sn_pairs = []
    for sc in scenes:
        pick = sorted(by_scene[sc], key=lambda r: _md5(FROZEN_RULE + ':' + r['pair_id']))[0]
        sn_pairs.append(pick['pair_id'])
    if len(sn_pairs) != FROZEN_NSN or len(set(sn_pairs)) != FROZEN_NSN:
        raise ValueError('ScanNet frozen rule did not yield 16 distinct scenes')
    return [('7scenes', p) for p in ids7] + [('scannet', p) for p in sn_pairs]


def validate_frozen_pairs(payload):
    """Validate fixed 72-pair manifest before any --limit slicing."""
    if payload.get('rule') != FROZEN_RULE:
        raise ValueError(f'pilot rule mismatch: {payload.get("rule")!r} != {FROZEN_RULE!r}')
    pairs = payload.get('pairs')
    if not isinstance(pairs, list) or len(pairs) != FROZEN_N:
        raise ValueError('pilot pair count != 72')
    if payload.get('n') != FROZEN_N or payload.get('n_7scenes') != FROZEN_N7 or payload.get('n_scannet') != FROZEN_NSN:
        raise ValueError('pilot header counts mismatch 72/56/16')
    n7 = sum(1 for r in pairs if r.get('dataset') == '7scenes')
    nsn = sum(1 for r in pairs if r.get('dataset') == 'scannet')
    if n7 != FROZEN_N7 or nsn != FROZEN_NSN:
        raise ValueError(f'pilot composition mismatch {n7}/{nsn} != 56/16')
    ids = [(r.get('dataset'), r.get('pair_id')) for r in pairs]
    if len(set(ids)) != FROZEN_N or len({r.get('pair_id') for r in pairs}) != FROZEN_N:
        raise ValueError('pilot pair ids are not 72 unique pairs')
    if ids != _expected_frozen_pairs():
        raise ValueError('pilot list differs from frozen PICF-P1-20261220 list')
    return pairs


def _validate_owner_cache(fm, arrs, source_rgb, source_da3, nH, nW):
    """Validate source owner cache metadata and arrays before use."""
    from experiments.freereg_objlayout.source_owner_cards import PROMPTS, PER_PROMPT_SLOTS, _slots_exact
    if fm.get('formula_version') != OWNER_FORMULA_VERSION:
        raise ValueError(f'owner cache version mismatch {fm.get("formula_version")}')
    if str(Path(fm.get('source_rgb_resolved', fm.get('source_rgb', ''))).resolve()) != str(Path(source_rgb).resolve()):
        raise ValueError('owner source RGB mismatch')
    if (fm.get('stride') != STRIDE or not _slots_exact(fm.get('raw_query_slots'), 4000) or
            not _slots_exact(fm.get('expected_query_slots'), 4000)):
        raise ValueError('owner stride/query-slot metadata mismatch')
    pp = fm.get('per_prompt')
    pp_ok = (isinstance(pp, list) and len(pp) == len(PROMPTS) and
             all(isinstance(x, (list, tuple)) and len(x) == 2 and
                 x[0] == PROMPTS[i] and _slots_exact(x[1], PER_PROMPT_SLOTS)
                 for i, x in enumerate(pp)))
    if not pp_ok:
        raise ValueError('owner per_prompt slot contract mismatch')
    if str(Path(fm.get('source_da3', '')).resolve()) != str(Path(source_da3).resolve()):
        raise ValueError('owner source_da3 mismatch')
    if list(fm.get('grid_shape', [])) != [nH, nW]:
        raise ValueError(f'owner meta grid_shape mismatch {fm.get("grid_shape")} != {[nH, nW]}')
    for k in ('owner_map', 'best_weight', 'valid_src'):
        if k not in arrs:
            raise ValueError(f'owner cache missing array {k}')
    owner = np.asarray(arrs['owner_map'])
    best = np.asarray(arrs['best_weight'])
    vraw = np.asarray(arrs['valid_src'])
    gs = (nH, nW)
    if owner.shape != gs or best.shape != gs or vraw.shape != gs:
        raise ValueError(f'owner/best/valid grid shape mismatch {(owner.shape, best.shape, vraw.shape)} != {gs}')
    if not np.issubdtype(owner.dtype, np.integer):
        raise ValueError(f'owner_map dtype not integer: {owner.dtype}')
    if not np.issubdtype(vraw.dtype, np.integer):
        raise ValueError(f'valid_src dtype not integer: {vraw.dtype}')
    if not np.isin(vraw, (0, 1)).all():
        raise ValueError('valid_src contains values outside {0,1}')
    if not np.isfinite(best).all() or (best < 0).any():
        raise ValueError('nonfinite/negative best_weight')
    if (owner < 0).any() or (owner >= 4000).any():
        raise ValueError('owner id out of [0,4000)')
    return owner, best, vraw.astype(bool)


def validate_bank_contract(bank, bTs):
    """Validate frozen bank index list / candidate transform array correspondence."""
    if len(bank) == 0 or len(bank) != len(bTs):
        raise ValueError(f'bank/bTs length mismatch {len(bank)} vs {len(bTs)}')
    A = np.asarray(bTs, float)
    if A.shape != (len(bank), 4, 4) or not np.isfinite(A).all():
        raise ValueError(f'bank transforms invalid shape/finite: {A.shape}')
    return A


def _empty_cards():
    return dict(centers=np.zeros((0, 3)), weights=np.zeros(0), extents=np.zeros((0, 3)))


def _blank_combos(src_by, tgt_by, reason):
    """All pre-registered combos as explicit invalid/None records (no silent drop)."""
    combos = {}
    for sname, sc in src_by.items():
        for tname, tc in tgt_by.items():
            combo = f'{sname}__{tname}'
            combos[combo] = dict(
                status='invalid', reason=reason,
                n_src_cards=int(len(sc['centers'])), n_tgt_cards=int(len(tc['centers'])),
                layout_d_gt=None, layout_d_near_ctrl_mean=None, layout_d_far_ctrl_mean=None,
                gt_diff_near=None, gt_diff_far=None, gt_wins_frac_near=None,
                layout_d_bank=None, layout_argmin=None, controls={})
    return combos



def _cards_out(cd):
    return dict(centers=np.asarray(cd['centers'], float).tolist(),
                weights=np.asarray(cd['weights'], float).tolist(),
                extents=np.asarray(cd['extents'], float).tolist(),
                ids=np.asarray(cd.get('ids', []), int).tolist(),
                n_owner_cells=cd.get('n_owner_cells'))


def _build_empty_cloud_record(ds, pid, scene, fr, owner, valid, src_by):
    """Build explicit 20-combo invalid record for an empty target cloud (no scale/pose)."""
    tgt_by = {name: _empty_cards() for name in TGT_VARIANTS}
    inner = fr['selection']['selection']
    bank = list(map(int, inner['bank_pool_indices']))
    sel_pool = int(inner['selected_pool_index'])
    if sel_pool not in bank:
        raise ValueError(f'{ds}/{pid}: baseline selected pool/bank mapping mismatch')
    sel_j = bank.index(sel_pool)
    bm = fr['branches']['new_multiev']['metric']
    orc = int(fr['proposal_coverage']['new_bank_14']['oracle_RR1'])
    return dict(dataset=ds, pair_id=pid, scene=scene,
                oracle=orc,
                baseline_RR=int(bm['RR']),
                baseline_selected_pool=int(sel_pool),
                baseline_selected_bank_index=int(sel_j),
                bank_pool_indices=[int(x) for x in bank],
                metrics=dict(RR=[], RRE=[], RTE=[]),
                source_cards={k: _cards_out(v) for k, v in src_by.items()},
                target_cards={k: _cards_out(v) for k, v in tgt_by.items()},
                n_owner_cells_total=int(len(np.unique(owner[valid]))),
                source_variant_names=list(src_by.keys()),
                target_variant_names=list(tgt_by.keys()),
                combos=_blank_combos(src_by, tgt_by, 'empty_target_cloud'))

def _owner_key(ds, scene, rgb_path):
    digest = hashlib.sha1(str(Path(rgb_path).resolve()).encode()).hexdigest()[:16]
    return (ds, scene, digest)


def _backproject_source(Ds, K, stride=STRIDE):
    H, W = Ds.shape
    ys = np.arange(0, H, stride); xs = np.arange(0, W, stride)
    Dc = np.asarray(Ds[np.ix_(ys, xs)], np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    X = np.stack([(xx - K[0, 2]) / K[0, 0] * Dc,
                  (yy - K[1, 2]) / K[1, 1] * Dc, Dc], axis=-1)
    valid = np.isfinite(Dc) & (Dc > 0.0)
    return X, valid, ys, xs


def _cards_from_labels(X, labels, weights, k):
    """Cluster means/weights/extents; keep strictly positive mass (no tiny cutoff)."""
    X = np.asarray(X, np.float64)
    labels = np.asarray(labels, np.int64)
    weights = np.asarray(weights, np.float64)
    centers = []; wts = []; exts = []
    for c in range(int(k)):
        m = labels == c
        if not m.any():
            continue
        w = weights[m]
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError('invalid cluster weights')
        ws = float(w.sum())
        if ws <= 0.0:
            continue   # strictly zero-mass empty cluster only
        P = X[m]
        cen = (P * w[:, None]).sum(0) / ws
        Zm = P - cen
        cov = (Zm * w[:, None]).T @ Zm / ws
        ev = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        centers.append(cen); wts.append(ws); exts.append(np.sqrt(ev[::-1]))
    if not centers:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
    return np.asarray(centers), np.asarray(wts), np.asarray(exts)


def source_cards(owner_map, best_weight, Ds, K, k_top=16, valid_src=None):
    """SAM3 raw owner cells -> top-K visible object/region cards (no semantics).

    Vectorized grouping; only top-K cell covariances are computed.
    """
    X, valid, ys, xs = _backproject_source(Ds, K)
    own = np.asarray(owner_map, np.int32)
    best = np.asarray(best_weight, np.float64)
    v = (own >= 0) & np.isfinite(X).all(-1) & valid
    if valid_src is not None:
        v = v & np.asarray(valid_src, bool)
    if not v.any():
        return dict(centers=np.zeros((0, 3)), weights=np.zeros(0), extents=np.zeros((0, 3)),
                    ids=np.zeros(0, int), n_owner_cells=0)
    ownv = own[v]; P = X[v]; w = best[v]
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('invalid owner pixel weights')
    ids, inv = np.unique(ownv, return_inverse=True)
    ws = np.bincount(inv, weights=w)
    if not np.isfinite(ws).all() or (ws < 0).any():
        raise ValueError('invalid owner cell mass')
    good = ws > 0.0   # strict zero-mass only; positive tiny mass retained
    ids = ids[good]; ws = ws[good]
    if len(ids) == 0:
        return dict(centers=np.zeros((0, 3)), weights=np.zeros(0), extents=np.zeros((0, 3)),
                    ids=np.zeros(0, int), n_owner_cells=0)
    # map old inv to compact good ids
    remap = -np.ones(len(good), dtype=np.int64)
    remap[np.flatnonzero(good)] = np.arange(int(good.sum()))
    inv2 = remap[inv]
    keep = inv2 >= 0
    ownv = ownv[keep]; P = P[keep]; w = w[keep]; inv2 = inv2[keep]
    # vectorized weighted centers
    mu = np.stack([np.bincount(inv2, weights=P[:, d] * w) for d in range(3)], 1) / ws[:, None]
    order_all = np.argsort(-ws, kind='stable')[:int(k_top)]
    # sorted group slices only for top-K covariances
    ordix = np.argsort(inv2, kind='stable')
    inv_s = inv2[ordix]; P_s = P[ordix]; w_s = w[ordix]
    bounds = np.searchsorted(inv_s, np.arange(len(ids) + 1))
    cen = []; wts = []; exts = []; flat = []
    for g in order_all:
        sl = slice(int(bounds[g]), int(bounds[g + 1]))
        Pg = P_s[sl]; wg = w_s[sl]; ws_g = float(ws[g])
        c = mu[g]
        Z = Pg - c
        cov = (Z * wg[:, None]).T @ Z / ws_g
        ev = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        cen.append(c); wts.append(ws_g); exts.append(np.sqrt(ev[::-1])); flat.append(int(ids[g]))
    return dict(centers=np.asarray(cen, float), weights=np.asarray(wts, float),
                extents=np.asarray(exts, float), ids=np.asarray(flat, int),
                n_owner_cells=int(len(ids)))


def source_geo_cards(X, valid, k=16, seed=SEED):
    """K-means geometry-only source control (same fixed-K clustering as target)."""
    P = np.asarray(X, np.float64)[np.asarray(valid, bool)]
    P = P[np.isfinite(P).all(1)]
    if len(P) == 0:
        return dict(centers=np.zeros((0, 3)), weights=np.zeros(0), extents=np.zeros((0, 3)))
    rng = np.random.RandomState(SAMPLE_SEED)
    if len(P) > SUB_BUDGET:
        idx = np.sort(rng.choice(len(P), SUB_BUDGET, replace=False)); P = P[idx]
    k_eff = min(int(k), len(P))
    labels = KMeans(n_clusters=k_eff, random_state=int(seed), n_init=1).fit_predict(P)
    c, w, e = _cards_from_labels(P, labels, np.ones(len(P)), k_eff)
    return dict(centers=c, weights=w, extents=e)


def target_cards(Q, method='kmeans', k=16, seed=SEED, sub_budget=SUB_BUDGET):
    """Colorless target cloud -> geometric proto-cards (no semantics/labels)."""
    Q = np.asarray(Q, np.float64)
    if Q.ndim != 2 or Q.shape[1] != 3:
        raise ValueError('target cloud must have shape (N,3)')
    Q = Q[np.isfinite(Q).all(1)]
    rng = np.random.RandomState(SAMPLE_SEED)  # sampling seed fixed; seed only changes clustering
    if len(Q) > sub_budget:
        idx = np.sort(rng.choice(len(Q), int(sub_budget), replace=False)); Q = Q[idx]
    if len(Q) == 0:
        return dict(centers=np.zeros((0, 3)), weights=np.zeros(0), extents=np.zeros((0, 3)))
    if method == 'kmeans':
        k_eff = min(int(k), len(Q))
        labels = KMeans(n_clusters=k_eff, random_state=int(seed), n_init=1).fit_predict(Q)
        c, w, e = _cards_from_labels(Q, labels, np.ones(len(Q)), k_eff)
        return dict(centers=c, weights=w, extents=e)
    if method == 'voxel':
        lo = Q.min(0); hi = Q.max(0)
        diag = float(np.linalg.norm(hi - lo)) or 1.0
        cell = diag / float(VOXEL_RES)
        ijk = np.floor((Q - lo) / max(cell, 1e-9)).astype(np.int64)
        uniq, inv, counts = np.unique(ijk, axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(-counts, kind='stable')[:int(VOXEL_TOP)]
        cards = []
        for oi in order:
            m = inv == oi
            P = Q[m]
            if len(P) == 0:
                continue
            c = P.mean(0)
            Z = P - c
            cov = Z.T @ Z / max(len(P), 1)
            ev = np.maximum(np.linalg.eigvalsh(cov), 0.0)
            cards.append((c, float(len(P)), np.sqrt(ev[::-1])))
        if not cards:
            return dict(centers=np.zeros((0, 3)), weights=np.zeros(0), extents=np.zeros((0, 3)))
        return dict(centers=np.asarray([x[0] for x in cards]),
                    weights=np.asarray([x[1] for x in cards]),
                    extents=np.asarray([x[2] for x in cards]))
    raise ValueError(method)


def layout_distance(src, tgt, T, target_scale):
    """Symmetric nearest-centroid layout distance; T maps source->target frame."""
    if len(src['centers']) == 0 or len(tgt['centers']) == 0:
        return None
    St = src['centers'] @ np.asarray(T, float)[:3, :3].T + np.asarray(T, float)[:3, 3]
    D = cdist(St, tgt['centers'])
    ds = np.min(D, axis=1); dt = np.min(D, axis=0)
    sw = src['weights']; tw = tgt['weights']
    a = float(np.average(ds, weights=sw)); b = float(np.average(dt, weights=tw))
    return float(0.5 * (a + b) / max(float(target_scale), 1e-9))


def _bad(y, j):
    return float((float(y['RRE'][j]) >= 5.0) or (float(y['RTE'][j]) >= 0.1))


def _agg_combo(rows, combo):
    """Aggregate per-dataset scene-macro diagnostics for one (source,target) combo.

    Invalid/missing composites stay in the RR/bad denominator as RR=0/bad=1,
    count toward oracle top1 denominator and regression where applicable, and
    are excluded only from RRE/RTE/repair/AUC/control means; invalid poses
    likewise count RR=0/bad=1 and are excluded from RRE/RTE means. Scene-macro
    averaging is used for every metric.
    """
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r['scene']].append(r)
    scs = sorted(by_scene)
    def macro_scene(vals_by_scene):
        vv = [float(np.mean(v)) for v in vals_by_scene if len(v)]
        return float(np.mean(vv)) if vv else None
    def safe_float(x):
        if x is None: return None
        try: x = float(x)
        except Exception: return None
        return x if np.isfinite(x) else None
    per_metric = {k: [] for k in ('RR', 'RRE', 'RTE', 'bad')}
    auc_by_scene = []
    top1_by_scene = []
    repairs = 0; regressions = 0; skipped = 0; selected_valid = 0
    gt_near_by_scene = []; gt_far_by_scene = []; win_near_by_scene = []
    n_src = []; n_tgt = []
    for sc in scs:
        sub = by_scene[sc]
        m_rr = []; m_rre = []; m_rte = []; m_bad = []; aucs = []
        gt_n = []; gt_f = []; win_n = []
        top1_n = 0; top1_ok = 0; orc_n = 0
        for r in sub:
            rec = r['combos'].get(combo)
            invalid = (rec is None or rec.get('status') != 'ok' or rec.get('layout_argmin') is None)
            j = None
            if not invalid:
                j = int(rec['layout_argmin'])
                invalid = (j < 0 or j >= len(r['metrics']['RR']))
            if invalid:
                skipped += 1
                m_rr.append(0.0)
                m_bad.append(1.0)
                if r['oracle'] == 1:
                    orc_n += 1
                if r['baseline_RR'] == 1:
                    regressions += 1
                continue
            y = r['metrics']
            rre_j = safe_float(y['RRE'][j]); rte_j = safe_float(y['RTE'][j])
            pose_valid = (rre_j is not None) and (rte_j is not None)
            rr_j = safe_float(y['RR'][j])
            m_rr.append(float(rr_j) if (pose_valid and rr_j is not None) else 0.0)
            if pose_valid:
                selected_valid += 1
                m_rre.append(rre_j); m_rte.append(rte_j)
                m_bad.append(1.0 if (rre_j >= 5.0 or rte_j >= 0.1) else 0.0)
            else:
                m_bad.append(1.0)
            if r['oracle'] == 1:
                orc_n += 1
                top1_ok += int((pose_valid and rr_j == 1.0))
                vals = rec.get('layout_d_bank', [])
                labels = y['RR']
                if len(vals) == len(labels) and all(v is not None for v in vals):
                    scv = -np.asarray([float(v) for v in vals], float)
                    lab = np.asarray([1 if (safe_float(x) == 1.0) else 0 for x in labels], int)
                    if np.isfinite(scv).all() and (lab == 1).any() and (lab == 0).any():
                        p = scv[lab == 1]; q = scv[lab == 0]
                        aucs.append(float(np.mean((p[:, None] > q[None, :]) + 0.5 * (p[:, None] == q[None, :]))))
            if r['baseline_RR'] == 0 and pose_valid and rr_j == 1.0: repairs += 1
            if r['baseline_RR'] == 1 and not (pose_valid and rr_j == 1.0): regressions += 1
            gn = safe_float(rec.get('gt_diff_near')); gf = safe_float(rec.get('gt_diff_far'))
            wn = safe_float(rec.get('gt_wins_frac_near'))
            if gn is not None: gt_n.append(gn)
            if gf is not None: gt_f.append(gf)
            if wn is not None: win_n.append(wn)
            ns = rec.get('n_src_cards'); nt = rec.get('n_tgt_cards')
            if ns is not None: n_src.append(float(ns))
            if nt is not None: n_tgt.append(float(nt))
        per_metric['RR'].append(m_rr); per_metric['RRE'].append(m_rre)
        per_metric['RTE'].append(m_rte); per_metric['bad'].append(m_bad)
        auc_by_scene.append(aucs); top1_by_scene.append((top1_ok, orc_n))
        gt_near_by_scene.append(gt_n); gt_far_by_scene.append(gt_f); win_near_by_scene.append(win_n)
    # scene-macro top1 given oracle
    top_vals = [ok / n for ok, n in top1_by_scene if n > 0]
    return dict(
        n_pairs=len(rows), n_scenes=len(scs), n_skipped=int(skipped),
        selected_RR_scene_macro=macro_scene(per_metric['RR']),
        selected_RRE_mean_scene_macro=macro_scene(per_metric['RRE']),
        selected_RRE_median_scene_macro=float(np.mean([float(np.median(v)) for v in per_metric['RRE'] if len(v)])) if any(len(v) for v in per_metric['RRE']) else None,
        selected_RTE_mean_scene_macro=macro_scene(per_metric['RTE']),
        selected_RTE_median_scene_macro=float(np.mean([float(np.median(v)) for v in per_metric['RTE'] if len(v)])) if any(len(v) for v in per_metric['RTE']) else None,
        bad_rate_scene_macro=macro_scene(per_metric['bad']),
        bad_total=int(sum(int(round(x)) for v in per_metric['bad'] for x in v)),
        n_selected_pose_valid=int(selected_valid),
        within_pair_AUC_scene_macro=macro_scene(auc_by_scene),
        n_auc_defined_scenes=int(sum(1 for a in auc_by_scene if len(a))),
        n_auc_oracle_pairs=int(sum(len(a) for a in auc_by_scene)),
        top1_RR_given_oracle_scene_macro=float(np.mean(top_vals)) if top_vals else None,
        top1_RR_given_oracle_pooled=(float(sum(o for o, n in top1_by_scene) / sum(n for o, n in top1_by_scene))
                                     if sum(n for o, n in top1_by_scene) > 0 else None),
        paired_repairs_vs_baseline=int(repairs), paired_regressions_vs_baseline=int(regressions),
        layout_gt_minus_near_ctrl_mean=macro_scene(gt_near_by_scene),
        layout_gt_minus_far_ctrl_mean=macro_scene(gt_far_by_scene),
        layout_gt_lt_near_frac=macro_scene(win_near_by_scene),
        mean_src_cards_used=float(np.mean(n_src)) if n_src else None,
        mean_tgt_cards_used=float(np.mean(n_tgt)) if n_tgt else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=str(ROOT / 'output/freereg_instancefield/pilot_pairs.json'))
    ap.add_argument('--owner-dir', default=str(ROOT / 'output/freereg_objlayout/source_owner'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_objlayout/m0_layout_audit.json'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--topk', default='16,32')
    args = ap.parse_args()
    pilot_payload = json.load(open(args.pairs))
    pj = validate_frozen_pairs(pilot_payload)
    if args.limit:
        pj = pj[:int(args.limit)]
    topks = [int(x) for x in args.topk.split(',')]
    formal = {ds: load_formal(ds) for ds in ('7scenes', 'scannet')}
    ctrl_T = build_control_transforms()
    rows = []
    timing = dict(owner_load=0.0, source_cards=0.0, target_cards=0.0, eval=0.0)
    t_all = time.time()
    for pi, row in enumerate(pj):
        ds = row['dataset']; pid = row['pair_id']; scene = row['scene']
        rows_d, am, d4m, spm = formal[ds]; fr = rows_d[pid]
        K = get_K(ds, row); pp = ROOT / 'output/freereg_coarsepose'
        dpath = pp / ('7scenes' if ds == '7scenes' else 'scannet_2d3d') / 'da3' / row['image_file'].replace('.png', '.npy')
        Ds = np.load(dpath).astype(np.float32)
        Q_raw = np.load(row['target_cloud']).astype(np.float64)
        digest = hashlib.sha1(str(Path(row['source_rgb']).resolve()).encode()).hexdigest()[:16]
        opath = Path(args.owner_dir) / ds / scene / digest
        t0 = time.time()
        z = np.load(opath / 'owner.npz'); fm = json.load(open(opath / 'meta.json'))
        timing['owner_load'] += time.time() - t0
        H, W = Ds.shape; nH = (H + STRIDE - 1) // STRIDE; nW = (W + STRIDE - 1) // STRIDE
        try:
            arrs = {k: z[k] for k in z.files}
            owner, best, valid = _validate_owner_cache(fm, arrs, row['source_rgb'], dpath, nH, nW)
        except ValueError as e:
            raise ValueError(f'{ds}/{pid}: {e}') from e
        t0 = time.time()
        Xs, vs, ys, xs = _backproject_source(Ds, K)
        src_by = {}
        for kk in topks:
            src_by[f'sam3_top{kk}'] = source_cards(owner, best, Ds, K, kk, valid)
            src_by[f'geo_top{kk}'] = source_geo_cards(Xs, vs & valid, k=kk, seed=SEED)
        timing['source_cards'] += time.time() - t0
        Q = np.asarray(Q_raw, np.float64)
        if Q.ndim != 2 or Q.shape[1] != 3:
            raise ValueError(f'{ds}/{pid}: target cloud shape {Q.shape} != (N,3)')
        Q = Q[np.isfinite(Q).all(1)]
        if len(Q) == 0:
            # keep pair: all pre-registered combos explicit invalid/None; no scale/pose metrics
            record = _build_empty_cloud_record(ds, pid, scene, fr, owner, valid, src_by)
            rows.append(record)
            print('pair %s/%s empty target cloud -> invalid/None combos' % (ds, pid), flush=True)
            continue
        t0 = time.time()
        tgt_by = {}
        for kk in TGT_KMEANS_KS:
            tgt_by[f'kmeans{kk}'] = target_cards(Q, 'kmeans', kk, seed=SEED)
        tgt_by['kmeans32_seed1'] = target_cards(Q, 'kmeans', 32, seed=1)
        tgt_by['voxel32'] = target_cards(Q, 'voxel', k=VOXEL_TOP, seed=SEED)
        if tuple(tgt_by.keys()) != TGT_VARIANTS:
            raise ValueError(f'{ds}/{pid}: target variant list mismatch {list(tgt_by)} != {list(TGT_VARIANTS)}')
        timing['target_cards'] += time.time() - t0
        qhi = Q.max(0); qlo = Q.min(0); tgt_scale = float(np.linalg.norm(qhi - qlo)) or 1.0
        T_gt_s2t_row = T_gt_s2t(row)
        bank, bTs, inner = candidate_bank_Ts(ds, pid, fr, am, d4m, spm)
        bTs = validate_bank_contract(bank, bTs)
        sel_pool = int(inner['selected_pool_index'])
        if sel_pool not in bank:
            raise ValueError(f'{ds}/{pid}: baseline selected pool/bank mapping mismatch')
        sel_j = bank.index(sel_pool)
        if sel_j < 0 or sel_j >= len(bank) or bank[sel_j] != sel_pool:
            raise ValueError(f'{ds}/{pid}: baseline selected pool/bank mapping mismatch')
        if not np.isfinite(T_gt_s2t_row).all() or abs(np.linalg.det(T_gt_s2t_row[:3, :3])) < 1e-12:
            raise ValueError(f'{ds}/{pid}: invalid GT transform for offline audit')
        T_gt_c2i = np.linalg.inv(T_gt_s2t_row)
        S = _S4(Q)
        cm = _cand_metrics(bTs, T_gt_c2i, S)
        bm = fr['branches']['new_multiev']['metric']
        if not (np.isfinite(float(bm['RRE'])) and np.isfinite(float(bm['RTE']))):
            raise ValueError(f'{ds}/{pid}: nonfinite archived baseline metric')
        if (int(cm['RR'][sel_j]) != int(bm['RR']) or
                abs(float(cm['RRE'][sel_j]) - float(bm['RRE'])) > 1e-6 or
                abs(float(cm['RTE'][sel_j]) - float(bm['RTE'])) > 1e-6):
            raise ValueError(f'{ds}/{pid}: baseline bank reconstruction mismatch RR/RRE/RTE')
        if not np.isfinite(cm['RRE'][sel_j]) or not np.isfinite(cm['RTE'][sel_j]):
            raise ValueError(f'{ds}/{pid}: nonfinite archived selected pose metric')
        def _clean(v, kind=float):
            v = kind(v)
            return v if (kind is int or np.isfinite(float(v))) else None
        metrics = dict(
            RR=[int(x) if np.isfinite(float(x)) else 0 for x in cm['RR']],
            RRE=[float(x) if np.isfinite(float(x)) else None for x in cm['RRE']],
            RTE=[float(x) if np.isfinite(float(x)) else None for x in cm['RTE']])
        record = dict(dataset=ds, pair_id=pid, scene=scene,
                      oracle=int(cm['RR'].max() == 1),
                      baseline_RR=int(cm['RR'][sel_j]),
                      baseline_selected_pool=int(sel_pool),
                      baseline_selected_bank_index=int(sel_j),
                      bank_pool_indices=[int(x) for x in bank],
                      metrics=metrics,
                      source_cards={k: _cards_out(v) for k, v in src_by.items()},
                      target_cards={k: _cards_out(v) for k, v in tgt_by.items()},
                      n_owner_cells_total=int(len(np.unique(owner[valid]))),
                      combos={})
        t0 = time.time()
        for sname, sc in src_by.items():
            for tname, tc in tgt_by.items():
                combo = f'{sname}__{tname}'
                ns = int(len(sc['centers'])); nt = int(len(tc['centers']))
                d_gt = layout_distance(sc, tc, T_gt_s2t_row, tgt_scale)
                ctrl_d = {}; dn = []; df = []
                for cname, ckind, Td in ctrl_T:
                    cc = Td @ T_gt_s2t_row
                    dd = layout_distance(sc, tc, cc, tgt_scale)
                    ctrl_d[cname] = float(dd) if (dd is not None and np.isfinite(dd)) else None
                    if dd is not None and np.isfinite(dd):
                        if ckind.startswith('near'): dn.append(float(dd))
                        if ckind.startswith('far'): df.append(float(dd))
                d_bank_raw = [layout_distance(sc, tc, T, tgt_scale) for T in bTs]
                d_bank = [float(x) if (x is not None and np.isfinite(x)) else None for x in d_bank_raw]
                status = 'ok'; reason = ''
                if ns == 0 or nt == 0:
                    status = 'invalid'; reason = 'empty_cards'
                elif d_gt is None or not np.isfinite(d_gt):
                    status = 'invalid'; reason = 'nonfinite_gt_distance'
                elif any(x is None for x in d_bank):
                    status = 'invalid'; reason = 'nonfinite_bank_distance'
                rec = dict(
                    status=status, reason=reason,
                    n_src_cards=ns, n_tgt_cards=nt,
                    layout_d_gt=float(d_gt) if (d_gt is not None and np.isfinite(d_gt)) else None,
                    layout_d_near_ctrl_mean=float(np.mean(dn)) if dn else None,
                    layout_d_far_ctrl_mean=float(np.mean(df)) if df else None,
                    gt_diff_near=float(d_gt - np.mean(dn)) if (status == 'ok' and dn) else None,
                    gt_diff_far=float(d_gt - np.mean(df)) if (status == 'ok' and df) else None,
                    gt_wins_frac_near=float(np.mean([d_gt < x for x in dn])) if (status == 'ok' and dn) else None,
                    layout_d_bank=d_bank,
                    layout_argmin=int(np.argmin(np.asarray(d_bank, float))) if status == 'ok' else None,
                    controls=ctrl_d,
                )
                record['combos'][combo] = rec
        timing['eval'] += time.time() - t0
        record['source_variant_names'] = list(src_by.keys())
        record['target_variant_names'] = list(tgt_by.keys())
        rows.append(record)
        if (pi + 1) % 8 == 0:
            print('processed %d/%d elapsed %.1fs' % (pi + 1, len(pj), time.time() - t_all), flush=True)
    timing['total_main_s'] = float(time.time() - t_all)

    datasets = ('7scenes', 'scannet')
    summaries = {}
    for ds in datasets:
        ds_rows = [r for r in rows if r['dataset'] == ds]
        if not ds_rows: continue
        combos = sorted(set().union(*[set(r['combos'].keys()) for r in ds_rows]))
        summaries[ds] = {c: _agg_combo(ds_rows, c) for c in combos}
        # seed stability of target kmeans32 on bank layout argmin (valid recs)
        agree = 0; n = 0
        for r in ds_rows:
            for sname in sorted(r.get('source_variant_names', [])):
                a = r['combos'].get(f'{sname}__kmeans32'); b = r['combos'].get(f'{sname}__kmeans32_seed1')
                if a and b and a.get('status') == 'ok' and b.get('status') == 'ok' and a.get('layout_argmin') is not None and b.get('layout_argmin') is not None:
                    n += 1; agree += int(a['layout_argmin'] == b['layout_argmin'])
        summaries[ds]['_stability'] = dict(kmeans32_seed0_vs_seed1_argmin_agreement=float(agree / n) if n else None, n=n)
    out = dict(config=dict(protocol='SSCOF-M0-obs-audit-20261221', n_pairs=len(rows),
                           pilot_manifest=args.pairs, pilot_rule=FROZEN_RULE,
                           pilot_n_manifest=FROZEN_N, limit=int(args.limit),
                           stride=STRIDE, owner_formula=OWNER_FORMULA_VERSION,
                           source_topks=topks, target_kmeans_ks=list(TGT_KMEANS_KS),
                           voxel_res=VOXEL_RES, voxel_top=VOXEL_TOP,
                           sub_budget=SUB_BUDGET, seed=SEED,
                           note='exploratory observation audit ONLY; no default change; GT only offline evaluator/controls; no oracle upper bound; kmeans/voxel are geometry-only observation groupings; source_geo vs target kmeans changes sampling and weighting vs SAM3 owner cards; kmeans32_seed1 only changes clustering seed (sampling fixed); voxel constants are exploratory budget not instance peaks'),
               summaries=summaries, timing=timing, rows=rows)
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1, allow_nan=False)
    print('\nSAVED', outp, 'elapsed %.1fs' % timing['total_main_s'])
    for ds in datasets:
        if ds not in summaries: continue
        print('\n===', ds, '===')
        def _f(v):
            return 'NA' if v is None else ('%.4f' % v)
        order = sorted([(k, v) for k, v in summaries[ds].items() if k != '_stability'],
                       key=lambda kv: (-(kv[1]['selected_RR_scene_macro'] if kv[1]['selected_RR_scene_macro'] is not None else -1), kv[0]))
        for k, v in order[:24]:
            print('%-36s RR %s RRE %s RTE %s bad %s AUC %s rep/reg %d/%d skip %d GTnear %s GTfar %s winNear %s' % (
                k, _f(v['selected_RR_scene_macro']), _f(v['selected_RRE_mean_scene_macro']),
                _f(v['selected_RTE_mean_scene_macro']), _f(v['bad_rate_scene_macro']),
                _f(v['within_pair_AUC_scene_macro']), v['paired_repairs_vs_baseline'],
                v['paired_regressions_vs_baseline'], v['n_skipped'],
                _f(v['layout_gt_minus_near_ctrl_mean']), _f(v['layout_gt_minus_far_ctrl_mean']),
                _f(v['layout_gt_lt_near_frac'])))
        print('stability', summaries[ds].get('_stability'))
    print('timing', json.dumps(timing, indent=1))


if __name__ == '__main__':
    main()
