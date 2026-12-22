"""IABEF pilot probe (Instance-Area-Balanced Evidence Field, 2026-12-21).

Training-free, frozen default unchanged. Uses only source RGB + frozen SAM3 raw
soft masks (area weight fields extracted separately) and colorless target cloud
geometry. GT is used ONLY in the offline evaluator/observability diagnostics,
never in weights or scoring.

Core contract:
  B  = frozen masked-bilinear interpolation operator of FixedSourceViewObjective
  M  = source normal validity/weight vn_s
  q_t= w_eff_norm(t), dot_t = frozen normal dot (original source normal sample)
  w_t_new = q_t * B[M * w_inst](x_t)
  normal_dot_area = sum_t w_t_new dot_t / (sum_t w_t_new + 1e-12)
When w_inst == 1 this equals frozen normal_dot (score and selection).
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.structure_representations import (
    build_representation_inputs,
)
from experiments.freereg_swapview.fixed_field_proposal import NORMAL_EPS
from experiments.freereg_swapview.swapview_common import get_K, paths, T_gt_s2t
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
from experiments.freereg_d1d.d1d_multievidence_selector import (
    D1D_CHANNEL_ORDER, D1D_WEIGHTS, D1D_ZSCORE_STD_EPS,
    D1D_SOURCE_REP, D1D_TARGET_REP,
)
from experiments.freereg_instancefield.instance_field_probe import (
    load_formal, candidate_bank_Ts, channel_eval_dataset,
    conditional_residual, _zscore, build_control_transforms,
)
from experiments.freereg_instancefield.sam3_area_weight import (
    PROMPTS as SAM3_PROMPTS, FORMULA_VERSION as AREA_FORMULA_VERSION,
    EPS_AREA as AREA_EPS_AREA, STRIDE as AREA_STRIDE, SAM3_CKPT as AREA_CKPT,
)

STRIDE = 4
DELTA = 1e-6
EPS_AREA = 1e-6
MIX = 0.5
SPATIAL_SHIFT = (5, 7)
GRID_BLOCK = 8
RANDOM_DELETE_SEED = 0
RANDOM_DELETE_FRAC = 0.25
PRIMARY_ENDPOINT = 'combined_replace_normal_dot_area'
PRIMARY_SINGLE_CHANNEL = 'normal_dot_area'
GRID_PSEUDO_BLOCKS = 128
STRESS_MODES = ('rand', 'lowdot', 'block', 'empty')


def normalize_weight_field(b, valid, delta=DELTA, mix=MIX):
    """b_tilde=(b+delta)/(mean_valid(b)+delta); w=mix*b_tilde+(1-mix)*1."""
    b = np.asarray(b, np.float64)
    valid = np.asarray(valid, bool)
    if not valid.any():
        bt = np.ones_like(b, dtype=np.float64)
        return bt, np.ones_like(b, dtype=np.float64)
    mean_b = float(np.mean(b[valid]))
    bt = (b + float(delta)) / (mean_b + float(delta))
    w = float(mix) * bt + (1.0 - float(mix))
    return bt, w


def _valid_permute(w, valid, mode):
    """Permutation of weights only within the valid source domain.

    This preserves the valid-domain value multiset (unlike whole-grid roll
    across invalid cells). `spatial` uses a fixed valid-domain cyclic shift;
    `shuffle` uses a fixed-seed within-valid permutation.
    """
    w = np.asarray(w, np.float64)
    valid = np.asarray(valid, bool)
    out = np.ones_like(w, np.float64)
    if not valid.any():
        return out
    vals = w[valid]
    if mode == 'spatial':
        if valid.all():
            return np.roll(w, shift=SPATIAL_SHIFT, axis=(0, 1))
        out[valid] = np.roll(vals, shift=37)
    elif mode == 'shuffle':
        rng = np.random.RandomState(0)
        out[valid] = vals[rng.permutation(len(vals))]
    else:
        raise ValueError(mode)
    return out


def _area_matched_grid_pseudo(query_areas, query_scores, valid, delta=DELTA, mix=MIX):
    """Deterministic semantic-free pseudo query partition with matched count/area/conf.

    Uses ALL raw query (area, confidence) pairs (count-matched), draws for each
    query a soft rectangle of approximately the same valid-domain area at a
    deterministic pseudo-location (overlap allowed; max aggregation), and applies
    the exact same r_k=c_k*m_k/(A_k+EPS_AREA), b=max_k r_k, normalization/mix.
    Requires query_areas/query_scores (missing cache is an explicit error; no
    silent uniform fallback). Returns (w_grid, stats).
    """
    nH, nW = valid.shape
    valid = np.asarray(valid, bool)
    if query_areas is None or query_scores is None:
        raise ValueError('query_areas/query_scores required for area-matched grid pseudo control')
    qa = np.asarray(query_areas, np.float64)
    qs = np.asarray(query_scores, np.float64)
    if qa.ndim != 1 or qs.ndim != 1 or len(qa) != len(qs) or len(qa) == 0:
        raise ValueError('bad query area/score arrays for grid pseudo control')
    ok = np.isfinite(qa) & np.isfinite(qs) & (qa > 0.0)
    # keep full query-slot count; invalid entries contribute nothing but count reported
    b_grid = np.zeros((nH, nW), np.float64)
    rng = np.random.RandomState(0)
    rel_err = []
    coverage = np.zeros((nH, nW), bool)
    n_placed = n_valid = 0
    for k in range(len(qa)):
        if not ok[k]:
            continue
        A_req = float(qa[k]); c = float(qs[k])
        # rectangle dimensions matching requested valid-domain soft area
        w = int(round(np.sqrt(max(A_req, 1.0) * nW / max(nH, 1))))
        w = max(1, min(nW, w))
        h = max(1, min(nH, int(round(max(A_req, 1.0) / w))))
        y = int(rng.randint(0, nH - h + 1)) if h < nH else 0
        x = int(rng.randint(0, nW - w + 1)) if w < nW else 0
        vv = valid[y:y + h, x:x + w]
        n_cells = int(vv.sum())
        if n_cells <= 0:
            continue
        # soft mask m=1 on rectangle; same formula with valid-domain area + EPS
        density = c / (float(n_cells) + EPS_AREA)
        sl = b_grid[y:y + h, x:x + w]
        np.maximum(sl, density, out=sl)
        coverage[y:y + h, x:x + w] |= vv
        n_placed += 1
        n_valid += n_cells
        rel_err.append(abs(float(n_cells) - A_req) / (A_req + EPS_AREA))
    if n_placed == 0:
        if not valid.any():
            _, w_grid = normalize_weight_field(np.zeros_like(b_grid), valid, delta=delta, mix=mix)
            return w_grid, dict(n_queries=int(len(qa)), n_placed=0, valid_frac=0.0,
                                area_rel_err_median=None, area_rel_err_mean=None,
                                valid_coverage=0.0, note='empty valid source domain')
        raise ValueError('no pseudo query rectangle intersects valid source domain')
    _, w_grid = normalize_weight_field(b_grid, valid, delta=delta, mix=mix)
    stats = dict(n_queries=int(len(qa)), n_placed=int(n_placed),
                 valid_frac=float(valid.mean()) if valid.size else 0.0,
                 area_rel_err_median=float(np.median(rel_err)),
                 area_rel_err_mean=float(np.mean(rel_err)),
                 area_rel_err_p90=float(np.percentile(rel_err, 90)),
                 valid_coverage=float(coverage[valid].mean()) if valid.any() else 0.0,
                 note='all raw query slots used with matched (A,c) pairs; rectangle area on valid domain; same A+EPS formula; approximate shape')
    return w_grid, stats


def build_weight_fields(b_area, b_noarea, valid, query_areas=None, query_scores=None,
                        return_stats=False):
    """Return dict of frozen source weight fields (and optionally grid stats)."""
    b_area = np.asarray(b_area, np.float64)
    b_noarea = np.asarray(b_noarea, np.float64)
    valid = np.asarray(valid, bool)
    bt_area, w_area = normalize_weight_field(b_area, valid)
    bt_noarea, w_noarea = normalize_weight_field(b_noarea, valid)
    w_grid, grid_stats = _area_matched_grid_pseudo(query_areas, query_scores, valid)
    fields = {
        'uniform': np.ones_like(w_area, np.float64),
        'area': w_area,
        'noarea': w_noarea,
        'pure': bt_area,
        'spatial': _valid_permute(w_area, valid, 'spatial'),
        'shuffle': _valid_permute(w_area, valid, 'shuffle'),
        'grid': w_grid,
    }
    return (fields, grid_stats) if return_stats else fields


def _fixed_score(num, M_src):
    """Fixed-source-denominator score; zero source mass returns zero (frozen convention)."""
    num = np.asarray(num, np.float64)
    if float(M_src) <= 0.0:
        return np.zeros_like(num, np.float64)
    return num / (float(M_src) + 1e-12)


def _normal_dot_base(obj, Ts, weight_field=None, sample_mask=None):
    """Compute frozen normal dot (or weighted B[M*w] variant), dot unchanged.

    Contract (review CRITICAL-2):
      B=obj._sample_masked; M=obj.vn_s; q_t=w_eff_norm(t); dot_t original
      w_t_new = q_t * B[M * w_inst](x_t)
      normal_dot_area = sum w_t_new dot_t / (sum w_t_new + 1e-12)
    When w_inst==1 -> exact frozen normal_dot. Returns base/weighted arrays and
    exact numerators (used for fixed-denominator controls/stress).
    """
    Ts = np.asarray(Ts, np.float64)
    if Ts.ndim == 2:
        Ts = Ts[None]
    T_s2t, Xs, z, Nts, gx, gy, w_eff = obj._project(Ts)
    w_eff_norm = w_eff / max(obj.w_sum, 1e-12)
    ns, den_n = obj._sample_masked(obj.N_s_unit, obj.vn_s, gx, gy)
    nn = np.linalg.norm(ns, axis=-1)
    unit_ns = ns / np.sqrt(nn[..., None] ** 2 + NORMAL_EPS ** 2)
    nts_n = np.linalg.norm(Nts, axis=-1)
    dot = np.sum(Nts * unit_ns, axis=-1) / np.sqrt(nts_n ** 2 + NORMAL_EPS ** 2)
    dot = np.clip(dot, -1.0, 1.0)
    if sample_mask is not None:
        keep = np.asarray(sample_mask, bool)[None, :]
        if keep.shape[1] != dot.shape[1]:
            raise ValueError('sample_mask length mismatch')
        w_eff_norm = w_eff_norm * keep
    wn = w_eff_norm * den_n
    sw = np.sum(wn, axis=1)
    num_base = np.sum(wn * dot, axis=1)
    base = num_base / (sw + 1e-12)
    out = dict(base=base, num_base=num_base, support_base=sw, dot=dot,
               w_eff_norm=w_eff_norm, den_n=den_n, gx=gx, gy=gy)
    if weight_field is not None:
        w = np.asarray(weight_field, np.float64)
        if w.shape != (obj.nH, obj.nW):
            raise ValueError(f'weight field shape {w.shape} != {(obj.nH, obj.nW)}')
        if not np.isfinite(w).all():
            raise ValueError('nonfinite weight field')
        _, den_w = obj._sample_masked(obj.N_s_unit, obj.vn_s * w, gx, gy)
        wn_w = w_eff_norm * den_w
        sw_w = np.sum(wn_w, axis=1)
        num_w = np.sum(wn_w * dot, axis=1)
        out['weighted'] = num_w / (sw_w + 1e-12)
        out['num_weighted'] = num_w
        out['support_weighted'] = sw_w
    return out


def _stress_masks(dot):
    """Pre-registered deletion masks over target structural samples."""
    n = int(dot.shape[1])
    if n <= 0:
        return {m: np.zeros(0, bool) for m in STRESS_MODES}
    n_del = min(n, max(1, int(round(RANDOM_DELETE_FRAC * n))))
    rng = np.random.RandomState(RANDOM_DELETE_SEED)
    keep_rand = np.ones(n, bool)
    if n_del >= n:
        keep_rand[:] = False
    else:
        keep_rand[rng.choice(n, n_del, replace=False)] = False
    mean_dot = np.mean(dot, axis=0)
    n_low = min(n, max(1, int(round(RANDOM_DELETE_FRAC * n))))
    keep_low = np.ones(n, bool)
    if n_low >= n:
        keep_low[:] = False
    else:
        keep_low[np.argsort(mean_dot, kind='stable')[:n_low]] = False
    keep_block = np.ones(n, bool)
    n_blk = min(n, max(1, int(round(RANDOM_DELETE_FRAC * n))))
    start = max(0, (n - n_blk) // 2)
    keep_block[start:min(n, start + n_blk)] = False
    return dict(rand=keep_rand, lowdot=keep_low, block=keep_block,
                empty=np.zeros(n, bool))


def eval_variants(obj, Ts, fields, M_src, include_stress=True):
    """Return raw variant scores per candidate (arrays keyed by name)."""
    b = _normal_dot_base(obj, Ts, weight_field=None)
    scores = {
        'normal_dot_uniform': b['base'],
        'normal_dot_uniform_fixed': _fixed_score(b['num_base'], M_src),
    }
    supports = {'rho_n_uniform': b['support_base']}
    for name in ('area', 'noarea', 'pure', 'spatial', 'shuffle', 'grid'):
        wf = fields[name]
        r = _normal_dot_base(obj, Ts, weight_field=wf)
        scores[f'normal_dot_{name}'] = r['weighted']
        scores[f'normal_dot_{name}_fixed'] = _fixed_score(r['num_weighted'], M_src)
        supports[f'rho_n_{name}'] = r['support_weighted']
        if include_stress and name == 'area':
            masks = _stress_masks(b['dot'])
            for mode in STRESS_MODES:
                keep = masks[mode]
                r_a = _normal_dot_base(obj, Ts, weight_field=wf, sample_mask=keep)
                r_u = _normal_dot_base(obj, Ts, weight_field=None, sample_mask=keep)
                scores[f'normal_dot_area_del_{mode}'] = r_a['weighted']
                scores[f'normal_dot_uniform_del_{mode}'] = r_u['base']
                scores[f'normal_dot_area_del_{mode}_fixed'] = _fixed_score(r_a['num_weighted'], M_src)
                scores[f'normal_dot_uniform_del_{mode}_fixed'] = _fixed_score(r_u['num_base'], M_src)
                supports[f'rho_n_area_del_{mode}'] = r_a['support_weighted']
                supports[f'rho_n_uniform_del_{mode}'] = r_u['support_base']
    for k, v in scores.items():
        if not np.isfinite(v).all():
            raise ValueError(f'nonfinite score variant {k}')
    for k, v in supports.items():
        if not np.isfinite(v).all():
            raise ValueError(f'nonfinite support {k}')
    return scores, supports


def score_map_from_raw(rows, raw_key):
    return {r['pair_id']: np.asarray(r['iabef_raw'][raw_key], float) for r in rows}


def paired_diff_dataset(rows, score_map_a, score_map_b, n_boot=1000, seed=0):
    """Scene-macro paired metric differences A - B with scene bootstrap 95% CI.

    Offline evaluator only; uses GT metrics already in row['metrics']. Handles
    invalid pose candidates: invalid counts as bad=1, RR=0, and is excluded
    from RRE/RTE means; valid counts are disclosed. Does not alter selection.
    """
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r['scene']].append(r)
    scs = sorted(by_scene)
    out = dict(n_pairs=len(rows), n_scenes=len(scs), metrics={})

    def pose_valid(y, j):
        return bool(np.isfinite(float(y['RRE'][j])) and np.isfinite(float(y['RTE'][j])))

    for metric in ('RR', 'RRE', 'RTE', 'bad'):
        av_scene = []; bv_scene = []
        scene_deltas = []
        n_valid_a = n_valid_b = 0
        for sc in scs:
            av = []; bv = []
            for r in by_scene[sc]:
                pid = r['pair_id']; y = r['metrics']
                ja = int(np.argmax(np.asarray(score_map_a[pid], float)))
                jb = int(np.argmax(np.asarray(score_map_b[pid], float)))
                va = pose_valid(y, ja); vb = pose_valid(y, jb)
                n_valid_a += int(va); n_valid_b += int(vb)
                if metric == 'RR':
                    a = float(y['RR'][ja]) if va else 0.0
                    b = float(y['RR'][jb]) if vb else 0.0
                    av.append(a); bv.append(b)
                elif metric == 'RRE':
                    if va: av.append(float(y['RRE'][ja]))
                    if vb: bv.append(float(y['RRE'][jb]))
                elif metric == 'RTE':
                    if va: av.append(float(y['RTE'][ja]))
                    if vb: bv.append(float(y['RTE'][jb]))
                else:
                    a = 1.0 if not va else float((float(y['RRE'][ja]) >= 5.0) or (float(y['RTE'][ja]) >= 0.1))
                    b = 1.0 if not vb else float((float(y['RRE'][jb]) >= 5.0) or (float(y['RTE'][jb]) >= 0.1))
                    av.append(a); bv.append(b)
            ma = float(np.mean(av)) if av else None
            mb = float(np.mean(bv)) if bv else None
            av_scene.append(ma); bv_scene.append(mb)
            if ma is not None and mb is not None:
                scene_deltas.append(float(ma - mb))
        deltas = np.asarray(scene_deltas, float)
        ci = None
        if len(deltas):
            rng = np.random.RandomState(seed)
            boots = [float(np.mean(deltas[rng.randint(0, len(deltas), len(deltas))])) for _ in range(n_boot)]
            ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        out['metrics'][metric] = dict(
            scene_macro_a=float(np.mean([x for x in av_scene if x is not None])) if any(x is not None for x in av_scene) else None,
            scene_macro_b=float(np.mean([x for x in bv_scene if x is not None])) if any(x is not None for x in bv_scene) else None,
            mean_diff_a_minus_b=float(np.mean(deltas)) if len(deltas) else None,
            scene_bootstrap95_CI=ci,
            n_scenes_defined_for_diff=int(len(deltas)),
            n_valid_pose_candidates_a=int(n_valid_a), n_valid_pose_candidates_b=int(n_valid_b),
            per_scene_delta=[float(x) for x in deltas])
    return out


def _stress_summary_pair(raw_scores, supports, combos):
    """Per-pair offline delete-stress diagnostics for area/uniform and combo."""
    out = {}
    for prefix in ('area', 'uniform'):
        base_dyn = np.asarray(raw_scores[f'normal_dot_{prefix}'], float)
        base_fix = np.asarray(raw_scores[f'normal_dot_{prefix}_fixed'], float)
        top_dyn = int(np.argmax(base_dyn)) if len(base_dyn) else None
        top_fix = int(np.argmax(base_fix)) if len(base_fix) else None
        margin_dyn = float(base_dyn[top_dyn] - np.partition(base_dyn, -2)[-2]) if len(base_dyn) > 1 else None
        margin_fix = float(base_fix[top_fix] - np.partition(base_fix, -2)[-2]) if len(base_fix) > 1 else None
        sb = np.asarray(supports[f'rho_n_{prefix}'], float)
        for mode in STRESS_MODES:
            dd = np.asarray(raw_scores[f'normal_dot_{prefix}_del_{mode}'], float)
            df = np.asarray(raw_scores[f'normal_dot_{prefix}_del_{mode}_fixed'], float)
            sd = np.asarray(supports[f'rho_n_{prefix}_del_{mode}'], float)
            sup_ratio = np.divide(sd, sb, out=np.zeros_like(sd), where=sb > 1e-12)
            out[f'{prefix}_del_{mode}'] = dict(
                dynamic_selection_flip=bool(len(dd) and top_dyn is not None and int(np.argmax(dd)) != top_dyn),
                fixed_selection_flip=bool(len(df) and top_fix is not None and int(np.argmax(df)) != top_fix),
                baseline_dynamic_top1=top_dyn, baseline_fixed_top1=top_fix,
                baseline_dynamic_margin=margin_dyn, baseline_fixed_margin=margin_fix,
                dynamic_delta_mean=float(np.mean(dd - base_dyn)) if len(dd) else 0.0,
                dynamic_delta_maxabs=float(np.max(np.abs(dd - base_dyn))) if len(dd) else 0.0,
                fixed_delta_mean=float(np.mean(df - base_fix)) if len(df) else 0.0,
                fixed_delta_maxabs=float(np.max(np.abs(df - base_fix))) if len(df) else 0.0,
                support_ratio_mean=float(np.mean(sup_ratio)) if len(sup_ratio) else 0.0,
                support_ratio_min=float(np.min(sup_ratio)) if len(sup_ratio) else 0.0,
                support_ratio_max=float(np.max(sup_ratio)) if len(sup_ratio) else 0.0)
    # combined primary deletion selection flips (if available)
    base_comb = np.asarray(combos.get('combined_replace_normal_dot_area', []), float)
    top_bc = int(np.argmax(base_comb)) if len(base_comb) else None
    for mode in STRESS_MODES:
        key = f'combined_replace_normal_dot_area_del_{mode}'
        if key in combos and len(base_comb):
            dc = np.asarray(combos[key], float)
            out[f'combined_del_{mode}'] = dict(
                selection_flip=bool(int(np.argmax(dc)) != top_bc),
                baseline_top1=top_bc,
                delta_mean=float(np.mean(dc - base_comb)),
                delta_maxabs=float(np.max(np.abs(dc - base_comb))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=str(ROOT / 'output/freereg_instancefield/pilot_pairs.json'))
    ap.add_argument('--area-fields', default=str(ROOT / 'output/freereg_instancefield/area_fields'))
    ap.add_argument('--out', default=str(ROOT / 'output/freereg_instancefield/iabef_results.json'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--skip-controls', action='store_true')
    ap.add_argument('--skip-stress', action='store_true')
    args = ap.parse_args()
    pj = json.load(open(args.pairs))['pairs']
    if args.limit:
        pj = pj[:int(args.limit)]
    formal = {ds: load_formal(ds) for ds in ('7scenes', 'scannet')}
    ctrl_T = build_control_transforms()
    all_rows = []; gt_obs = []; score_maps_all = {}
    timing = dict(field_load_s=0.0, build_rep_s=0.0, eval_s=0.0, controls_s=0.0)
    t_all = time.time()
    for pi, row in enumerate(pj):
        ds = row['dataset']; pid = row['pair_id']; scene = row['scene']
        rows_d, am, d4m, spm = formal[ds]; fr = rows_d[pid]
        K = get_K(ds, row); pp = paths(ds, row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        H, W = Ds.shape
        Q = np.load(row['target_cloud']).astype(np.float64)
        rgb_res = str(Path(row['source_rgb']).resolve())
        digest = hashlib.sha1(rgb_res.encode()).hexdigest()[:16]
        apath = Path(args.area_fields) / ds / scene / digest
        tl = time.time()
        z = np.load(apath / 'area.npz'); fm = json.load(open(apath / 'meta.json'))
        if str(Path(fm.get('source_rgb', '')).resolve()) != rgb_res:
            raise ValueError(f'{ds}/{pid}: area cache key mismatch {fm.get("source_rgb")} vs {row["source_rgb"]}')
        dpath_exp = ROOT / 'output/freereg_coarsepose' / ('7scenes' if ds == '7scenes' else 'scannet_2d3d') / 'da3' / row['image_file'].replace('.png', '.npy')
        for mk, mv in (('formula_version', AREA_FORMULA_VERSION),
                       ('stride', AREA_STRIDE), ('eps_area', AREA_EPS_AREA),
                       ('checkpoint', str(AREA_CKPT)), ('prompts', SAM3_PROMPTS),
                       ('inference_mode', True), ('postprocess_filter', False),
                       ('raw_forward_grounding', True)):
            if fm.get(mk) != mv:
                raise ValueError(f'{ds}/{pid}: area cache meta {mk}={fm.get(mk)!r} != {mv!r}')
        if str(Path(fm.get('source_da3', '')).resolve()) != str(Path(dpath_exp).resolve()):
            raise ValueError(f'{ds}/{pid}: area cache source_da3 mismatch {fm.get("source_da3")} vs {dpath_exp}')
        exp_grid = [(H + STRIDE - 1) // STRIDE, (W + STRIDE - 1) // STRIDE]
        if list(fm.get('grid_shape', [])) != exp_grid:
            raise ValueError(f'{ds}/{pid}: area cache grid_shape {fm.get("grid_shape")} != {exp_grid}')
        b_area = np.asarray(z['b_area'], np.float64)
        b_noarea = np.asarray(z['b_noarea'], np.float64)
        valid_src = np.asarray(z['valid_src'], bool)
        query_areas = np.asarray(z['query_areas'], float) if 'query_areas' in z.files else None
        query_scores = np.asarray(z['query_scores'], float) if 'query_scores' in z.files else None
        timing['field_load_s'] += time.time() - tl
        if not (np.isfinite(b_area).all() and np.isfinite(b_noarea).all()):
            raise ValueError(f'{ds}/{pid}: nonfinite area fields')
        t0 = time.time()
        obj, data = build_representation_inputs(
            Ds, Q, K, H, W, source_rep=D1D_SOURCE_REP, target_rep=D1D_TARGET_REP)
        timing['build_rep_s'] += time.time() - t0
        if b_area.shape != (obj.nH, obj.nW) or b_noarea.shape != (obj.nH, obj.nW):
            raise ValueError(f'{ds}/{pid}: area grid {b_area.shape} != {(obj.nH, obj.nW)}')
        if valid_src.shape != (obj.nH, obj.nW):
            raise ValueError(f'{ds}/{pid}: valid grid shape mismatch')
        # align valid_masks: source structural valid cells are obj.vn_s>0; area
        # extraction valid_src should equal obj.vc_s (checked to catch coordinate drift)
        vc_s = np.asarray(obj.vc_s, bool)
        if not np.array_equal(valid_src, vc_s):
            raise ValueError(f'{ds}/{pid}: SAM3 area valid_src != structural vc_s')
        fields, grid_pseudo_stats = build_weight_fields(b_area, b_noarea, valid_src, query_areas, query_scores, return_stats=True)
        for fk, fv in fields.items():
            if not np.isfinite(fv).all():
                raise ValueError(f'{ds}/{pid}: nonfinite weight field {fk}')
        M_src = float(np.sum(obj.vn_s))
        if not np.isfinite(M_src) or M_src < 0:
            raise ValueError(f'{ds}/{pid}: bad M_src={M_src}')
        bank, bTs, inner = candidate_bank_Ts(ds, pid, fr, am, d4m, spm)
        T_gt_s2t_row = T_gt_s2t(row)
        T_gt_c2i = np.linalg.inv(T_gt_s2t_row)
        S = _S4(Q)
        cm = _cand_metrics(bTs, T_gt_c2i, S)
        sel_pool = int(inner['selected_pool_index']); sel_j = bank.index(sel_pool)
        bm = fr['branches']['new_multiev']['metric']
        if int(cm['RR'][sel_j]) != int(bm['RR']) or abs(float(cm['RRE'][sel_j]) - float(bm['RRE'])) > 1e-6:
            raise ValueError(f'{ds}/{pid} bank reconstruction mismatch with archived selected metric')
        t1 = time.time()
        # exact frozen component parity check for baseline normal_dot
        comp = obj.score_components(bTs)
        ex_norm = np.asarray(comp['normal_dot'], float)
        raw_scores, supports = eval_variants(obj, bTs, fields, M_src, include_stress=not args.skip_stress)
        if 'normal_dot_uniform' not in raw_scores:
            raise RuntimeError('missing primary uniform')
        if np.max(np.abs(raw_scores['normal_dot_uniform'] - ex_norm)) > 1e-8:
            raise ValueError(f'{ds}/{pid}: uniform normal_dot parity mismatch maxabs={np.max(np.abs(raw_scores["normal_dot_uniform"] - ex_norm))}')
        if not np.array_equal(np.argsort(raw_scores['normal_dot_uniform']), np.argsort(ex_norm)) and len(ex_norm) > 1:
            # equal scores tie ordering should still agree under deterministic argsort
            raise ValueError(f'{ds}/{pid}: uniform normal_dot ranking mismatch')
        # existing z reconstruction
        ex_z = {}
        for k in D1D_CHANNEL_ORDER:
            v = inner.get('candidate_z_scores', {}).get(k)
            if v is None or len(v) != len(bank):
                v = _zscore(np.asarray([inner['channels_all'][k][i] for i in bank], float))
            ex_z[k] = np.asarray(v, float)
        for k, v in ex_z.items():
            if not np.isfinite(np.asarray(v, float)).all():
                raise ValueError(f'{ds}/{pid}: nonfinite archived z channel {k}')
        if not np.isfinite(ex_norm).all():
            raise ValueError(f'{ds}/{pid}: nonfinite frozen normal_dot')
        comb = np.asarray(inner['candidate_combined_scores'], float)
        if not np.isfinite(comb).all():
            raise ValueError(f'{ds}/{pid}: nonfinite archived combined')
        if len(comb) != len(bank) or int(np.argmax(comb)) != sel_j:
            raise ValueError(f'{ds}/{pid} combined score reconstruction mismatch')
        # archived raw channel finite/parity check when available
        arch_nd_raw = None
        if 'normal_dot' in inner.get('channels_all', {}):
            arr = np.asarray([inner['channels_all']['normal_dot'][i] for i in bank], float)
            if not np.isfinite(arr).all():
                raise ValueError(f'{ds}/{pid}: nonfinite archived normal_dot channel')
            if np.max(np.abs(arr - ex_norm)) > 1e-8:
                raise ValueError(f'{ds}/{pid}: archived normal_dot != frozen component maxabs={np.max(np.abs(arr - ex_norm))}')
            arch_nd_raw = arr
        recomb = sum(D1D_WEIGHTS[k] * ex_z[k] for k in D1D_CHANNEL_ORDER)
        if not np.isfinite(recomb).all():
            raise ValueError(f'{ds}/{pid}: nonfinite combined reconstruction')
        comb_recon_err = float(np.max(np.abs(recomb - comb)))
        if comb_recon_err > 1e-8:
            raise ValueError(f'{ds}/{pid}: combined reconstruction error {comb_recon_err} > 1e-8')
        for sk, sv in list(raw_scores.items()) + list(supports.items()):
            if not np.isfinite(np.asarray(sv, float)).all():
                raise ValueError(f'{ds}/{pid}: nonfinite score/support {sk}')
        new_z = {}
        for name, raw in list(raw_scores.items()):
            if name.startswith('normal_dot_'):
                new_z[name] = _zscore(raw)
        z_uniform_diff = float(np.max(np.abs(new_z['normal_dot_uniform'] - ex_z['normal_dot'])))
        if z_uniform_diff > 1e-8:
            raise ValueError(f'{ds}/{pid}: uniform z mismatch vs archived normal_dot maxabs={z_uniform_diff}')
        # combined replacement (frozen weights, only normal_dot z replaced)
        combos = {}
        for name in np.unique([n for n in raw_scores if n.startswith('normal_dot_')]):
            if name in new_z:
                combos['combined_replace_' + name] = comb + D1D_WEIGHTS['normal_dot'] * (
                    new_z[name] - ex_z['normal_dot'])
        combos['combined_uniform_reconstructed'] = recomb
        comb_uniform = comb + D1D_WEIGHTS['normal_dot'] * (new_z['normal_dot_uniform'] - ex_z['normal_dot'])
        if int(np.argmax(comb_uniform)) != sel_j:
            raise ValueError(f'{ds}/{pid}: uniform combined selection mismatch')
        if float(np.max(np.abs(comb_uniform - comb))) > 1e-8:
            raise ValueError(f'{ds}/{pid}: uniform combined score mismatch')
        stress = _stress_summary_pair(raw_scores, supports, combos) if not args.skip_stress else {}
        timing['eval_s'] += time.time() - t1
        metrics = dict(RR=cm['RR'].astype(int), RRE=cm['RRE'].astype(float), RTE=cm['RTE'].astype(float))
        rec = dict(dataset=ds, pair_id=pid, scene=scene,
                   oracle=int(cm['RR'].max() == 1),
                   selected_RR=int(cm['RR'][sel_j]),
                   bank_pool_indices=bank,
                   existing_z={k: np.asarray(v, float).tolist() for k, v in ex_z.items()},
                   existing_combined=comb.tolist(),
                   existing_normal_dot_frozen=ex_norm.tolist(),
                   comb_recon_maxabs=comb_recon_err,
                   iabef_raw={k: np.asarray(v, float).tolist() for k, v in raw_scores.items()},
                   iabef_z={k: np.asarray(v, float).tolist() for k, v in new_z.items()},
                   combined_variants={k: np.asarray(v, float).tolist() for k, v in combos.items()},
                   supports={k: np.asarray(v, float).tolist() for k, v in supports.items()},
                   stress=stress,
                   uniform_z_diff=z_uniform_diff,
                   uniform_selection_equal=True,
                   metrics=dict(RR=metrics['RR'].tolist(), RRE=metrics['RRE'].tolist(),
                                RTE=metrics['RTE'].tolist()),
                   sam3=dict(raw_query_count=fm.get('raw_query_count'),
                             t_infer_s=fm.get('t_infer_s'), t_load_s=fm.get('t_load_s')),
                   field_stats=dict(valid_frac=float(np.mean(valid_src)),
                                    b_area_mean_valid=float(np.mean(b_area[valid_src])) if valid_src.any() else 0.0,
                                    b_noarea_mean_valid=float(np.mean(b_noarea[valid_src])) if valid_src.any() else 0.0,
                                    w_area_mean_valid=float(np.mean(fields['area'][valid_src])) if valid_src.any() else 1.0,
                                    w_noarea_mean_valid=float(np.mean(fields['noarea'][valid_src])) if valid_src.any() else 1.0,
                                    M_src=M_src, valid_any=bool(valid_src.any()),
                                    grid_pseudo=grid_pseudo_stats))
        all_rows.append(rec)
        # offline GT observability: GT vs near/far controls for main variants
        if not args.skip_controls:
            t2 = time.time()
            keys_main = ['normal_dot_uniform', 'normal_dot_area', 'normal_dot_noarea',
                         'normal_dot_spatial', 'normal_dot_shuffle', 'normal_dot_grid',
                         'normal_dot_area_fixed', 'normal_dot_uniform_fixed']
            gt_scores, _ = eval_variants(obj, T_gt_s2t_row[None], fields, M_src, include_stress=False)
            ctrls = []
            for cname, ckind, Td in ctrl_T:
                cs, _ = eval_variants(obj, (Td @ T_gt_s2t_row)[None], fields, M_src, include_stress=False)
                ctrls.append(dict(name=cname, kind=ckind,
                                  **{k: float(cs[k][0]) for k in keys_main}))
            gt_obs.append(dict(dataset=ds, pair_id=pid, scene=scene,
                               gt={k: float(gt_scores[k][0]) for k in keys_main},
                               controls=ctrls))
            timing['controls_s'] += time.time() - t2
        if (pi + 1) % 8 == 0:
            print('processed %d/%d elapsed %.1fs' % (pi + 1, len(pj), time.time() - t_all), flush=True)
    timing['total_main_s'] = float(time.time() - t_all)

    # ===== aggregate channel evaluations =====
    datasets = ('7scenes', 'scannet')
    channel_results = {}
    for ds in datasets:
        ds_rows = [r for r in all_rows if r['dataset'] == ds]
        if not ds_rows:
            continue
        score_maps = {
            'existing_combined': {r['pair_id']: np.asarray(r['existing_combined'], float) for r in ds_rows},
            'existing_normal_dot': {r['pair_id']: np.asarray(r['existing_z']['normal_dot'], float) for r in ds_rows},
        }
        for k in D1D_CHANNEL_ORDER:
            score_maps['existing_' + k] = {r['pair_id']: np.asarray(r['existing_z'][k], float) for r in ds_rows}
        # raw and z have same candidate ranking; use z for consistency with existing
        for name in ds_rows[0]['iabef_z']:
            score_maps['iabef_' + name] = {r['pair_id']: np.asarray(r['iabef_z'][name], float) for r in ds_rows}
        # raw fixed-denom scores too (rank may differ from z? z monotone per pair, same)
        for name in ds_rows[0]['iabef_raw']:
            if name.endswith('_fixed') and name not in score_maps:
                score_maps['iabef_raw_' + name] = {r['pair_id']: np.asarray(r['iabef_raw'][name], float) for r in ds_rows}
        for cname in ds_rows[0]['combined_variants']:
            score_maps[cname] = {r['pair_id']: np.asarray(r['combined_variants'][cname], float) for r in ds_rows}
        # conditional residual explanatory (not selector)
        feat_keys = ['combined'] + list(D1D_CHANNEL_ORDER) + ['rho_n_uniform', 'rho_n_area']
        for tgt_key in ('normal_dot_area', 'normal_dot_noarea'):
            # use existing_combined as 'combined' via helper expected fields
            rows_compat = []
            for r in ds_rows:
                rr = dict(r)
                rr['new_z'] = {k: np.asarray(v, float) for k, v in r['iabef_z'].items()}
                rr['supports'] = {k: np.asarray(v, float) for k, v in r['supports'].items()}
                rows_compat.append(rr)
            res = conditional_residual(rows_compat, tgt_key, feat_keys)
            if res is not None:
                score_maps['iabef_cond_' + tgt_key] = res
        channel_results[ds] = {name: channel_eval_dataset(ds_rows, sc, {}) for name, sc in score_maps.items()}
        score_maps_all[ds] = score_maps

    # ===== paired scene-macro diffs + bootstrap CI (offline evaluator only) =====
    paired_diffs = {}
    comparison_specs = [
        ('primary_vs_uniform', 'combined_replace_normal_dot_area', 'combined_replace_normal_dot_uniform'),
        ('primary_vs_noarea', 'combined_replace_normal_dot_area', 'combined_replace_normal_dot_noarea'),
        ('primary_vs_spatial', 'combined_replace_normal_dot_area', 'combined_replace_normal_dot_spatial'),
        ('primary_vs_grid', 'combined_replace_normal_dot_area', 'combined_replace_normal_dot_grid'),
        ('primary_vs_existing_combined', 'combined_replace_normal_dot_area', 'existing_combined'),
        ('single_area_vs_uniform', 'iabef_normal_dot_area', 'iabef_normal_dot_uniform'),
        ('single_area_vs_noarea', 'iabef_normal_dot_area', 'iabef_normal_dot_noarea'),
        ('single_area_vs_spatial', 'iabef_normal_dot_area', 'iabef_normal_dot_spatial'),
        ('single_area_vs_grid', 'iabef_normal_dot_area', 'iabef_normal_dot_grid'),
        ('area_fixed_vs_uniform_fixed', 'iabef_normal_dot_area_fixed', 'iabef_normal_dot_uniform_fixed'),
    ]
    for ds in datasets:
        if ds not in score_maps_all:
            continue
        ds_rows = [r for r in all_rows if r['dataset'] == ds]
        sm = score_maps_all[ds]
        pd = {}
        for tag, ka, kb in comparison_specs:
            if ka in sm and kb in sm:
                pd[tag] = paired_diff_dataset(ds_rows, sm[ka], sm[kb])
        paired_diffs[ds] = pd

    # ===== summarize GT observability =====
    obs_summary = {}
    if gt_obs:
        for ds in datasets:
            sub = [x for x in gt_obs if x['dataset'] == ds]
            if not sub:
                continue
            keys = list(sub[0]['gt'].keys())
            comps = {}
            for k in keys:
                vals = {}
                for kind in ('near', 'far'):
                    diffs = []
                    for x in sub:
                        cs = [c[k] for c in x['controls'] if c['kind'].startswith(kind)]
                        if cs:
                            diffs.append(x['gt'][k] - float(np.mean(cs)))
                    vals[kind] = dict(
                        mean_gt_minus_ctrl=float(np.mean(diffs)) if diffs else None,
                        median_gt_minus_ctrl=float(np.median(diffs)) if diffs else None,
                        frac_gt_gt_ctrl=float(np.mean([d > 0 for d in diffs])) if diffs else None)
                comps[k] = dict(gt_mean=float(np.mean([x['gt'][k] for x in sub])), **vals)
            obs_summary[ds] = dict(n_pairs=len(sub), components=comps)

    sam3_inf = [r['sam3'].get('t_infer_s') for r in all_rows if r['sam3'].get('t_infer_s') is not None]
    sam3_load = [r['sam3'].get('t_load_s') for r in all_rows if r['sam3'].get('t_load_s') is not None]
    timing_out = dict(**timing,
                      sam3_t_infer_s_mean=float(np.mean(sam3_inf)) if sam3_inf else None,
                      sam3_t_infer_s_median=float(np.median(sam3_inf)) if sam3_inf else None,
                      sam3_t_load_s_mean=float(np.mean(sam3_load)) if sam3_load else None,
                      sam3_t_load_s_min=float(np.min(sam3_load)) if sam3_load else None,
                      n_pair_rows=len(all_rows),
                      n_unique_source_frames=len(set((r['dataset'], r['source_rgb']) for r in pj)),
                      note='timing splits field load/build_rep/eval/controls; SAM3 extraction reported separately in area_fields meta; not claimed end-to-end FPS')
    out = dict(
        config=dict(protocol='PICF-IABEF-20261221', pilot_pairs=args.pairs,
                    n_pairs=len(all_rows), stride=STRIDE, delta=DELTA,
                    eps_area=EPS_AREA, mix=MIX, spatial_shift=list(SPATIAL_SHIFT),
                    grid_pseudo_count='all_raw_query_slots',
                    grid_pseudo_blocks_legacy=GRID_PSEUDO_BLOCKS,
                    grid_block_legacy=GRID_BLOCK,
                    stress_modes=list(STRESS_MODES),
                    random_delete_seed=RANDOM_DELETE_SEED,
                    random_delete_frac=RANDOM_DELETE_FRAC,
                    primary_endpoint=PRIMARY_ENDPOINT,
                    primary_single_channel=PRIMARY_SINGLE_CHANNEL,
                    formula_version='iabef_area_v2_20261221_fullinterp_exactgrid_a_plus_eps',
                    weights=D1D_WEIGHTS,
                    note='frozen default unchanged; GT only offline evaluator/observability; uniform w=1 reproduces frozen normal_dot score+selection; no threshold in scoring; spatial/shuffle preserve valid-domain distribution; grid pseudo area/conf quantile matched approximate'),
        channel_results_by_dataset=channel_results,
        paired_differences=paired_diffs,
        gt_observability=obs_summary,
        timing=timing_out,
        rows=all_rows,
        gt_obs=gt_obs,
    )
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=1)
    print('\nSAVED', outp, 'elapsed %.1fs' % timing['total_main_s'])
    for ds in datasets:
        if ds not in channel_results:
            continue
        print('\n=== %s (%d pairs) ===' % (ds, channel_results[ds]['existing_combined']['n_pairs']))
        names = ['existing_combined', 'existing_normal_dot', 'iabef_normal_dot_uniform',
                 'iabef_normal_dot_area', 'iabef_normal_dot_noarea', 'iabef_normal_dot_pure',
                 'iabef_normal_dot_spatial', 'iabef_normal_dot_shuffle', 'iabef_normal_dot_grid',
                 'iabef_normal_dot_area_fixed', 'iabef_normal_dot_uniform_fixed',
                 'combined_replace_normal_dot_uniform', 'combined_replace_normal_dot_area', 'combined_replace_normal_dot_noarea',
                 'combined_replace_normal_dot_spatial', 'combined_replace_normal_dot_grid',
                 'combined_replace_normal_dot_pure', 'iabef_cond_normal_dot_area']
        for name in names:
            if name in channel_results[ds]:
                r = channel_results[ds][name]
                print('%-38s RR %.4f RRE %.3f/%.3f RTE %.4f/%.4f bad %.4f/%d AUC %.4f top1 %.4f rep/reg %d/%d dRR %+0.4f CI[%+0.4f,%+0.4f]' % (
                    name, r['selected_RR_scene_macro'], r['selected_RRE_mean_scene_macro'],
                    r['selected_RRE_median_scene_macro'], r['selected_RTE_mean_scene_macro'],
                    r['selected_RTE_median_scene_macro'], r['bad_rate_scene_macro'], r['bad_total'],
                    r['within_pair_AUC_scene_macro'] or 0, r['top1_RR_given_oracle_scene_macro'] or 0,
                    r['paired_repairs_vs_combined'], r['paired_regressions_vs_combined'],
                    r['delta_RR_scene_macro_vs_combined'],
                    r['delta_RR_scene_bootstrap95_CI'][0], r['delta_RR_scene_bootstrap95_CI'][1]))
    print('\nGT observability:', json.dumps(obs_summary, indent=1))
    print('timing', json.dumps(timing, indent=1))


if __name__ == '__main__':
    main()
