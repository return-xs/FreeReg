"""Phase-2 (GT-only) AGENTS v2 evaluator for RGBD-v2 FreeReg DA3+prune B.

All Phase-1 contracts (input provenance, target render parity, feature file
hashes, match metadata/indices) are validated BEFORE the GT manifest is read.
Then both pre-registered layer variants are evaluated on fixed 231 pairs.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))
from common import (
    OUT, INPUTS_META, FEATURES_META, MATCHES, MATCH_CONFIGS, VARIANT_LAYERS,
    PRUNE_TAU, PRUNE_GRID, PRUNE_MIN_EDGES, PRUNE_SEED, INFERENCE_MANIFEST,
    GT_MANIFEST, EXTRACT_CONFIG, EXTRACT_LAYERS, sha256_file, read_json,
    write_json, to_builtin, setup_import_paths, ensure_output_path,
)
setup_import_paths()
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_inference_manifest, load_gt_manifest, get_K, T_gt_c2i, N_EXPECTED,
)
from experiments.freereg_coarsepose.eval_agreement_v2 import (
    eval_freereg_pair, backproject_uv, pnp_ransac, rmse_points, rre_rte,
    IR_RADIUS, DEPTH_LIMIT, IR_FMR_THR, RMSE_THR, RRE_BAD, RTE_BAD, valid_T,
)
from binding import (
    verify_inputs_meta_full, verify_features_meta_full, validate_idx_pairs_json,
)


def _check_match_doc(matches_path, variant, expected_ids, inputs_meta_path, features_meta_path):
    path = Path(matches_path).resolve()
    md = read_json(path)
    meta = md.get('meta') or {}
    cfg_path = MATCH_CONFIGS[variant].resolve()
    if meta.get('stage') != 'match_prune' or meta.get('variant') != variant:
        raise ValueError(f'match meta stage/variant mismatch for {variant}')
    if meta.get('complete') is not True or meta.get('subset') is not False:
        raise ValueError(f'match meta is not complete official for {variant}')
    if int(meta.get('n_manifest', -1)) != N_EXPECTED or int(meta.get('n', -1)) != N_EXPECTED:
        raise ValueError(f'match meta n/n_manifest mismatch for {variant}')
    if int(meta.get('n_errors', -1)) != 0:
        raise ValueError(f'match meta has errors for {variant}')
    if meta.get('manifest_sha256') != sha256_file(INFERENCE_MANIFEST):
        raise ValueError(f'match meta manifest SHA mismatch for {variant}')
    if meta.get('inputs_meta_sha256') != sha256_file(inputs_meta_path):
        raise ValueError(f'match meta inputs meta SHA mismatch for {variant}')
    if meta.get('features_meta_sha256') != sha256_file(features_meta_path):
        raise ValueError(f'match meta features meta SHA mismatch for {variant}')
    if Path(meta.get('config', '')).resolve() != cfg_path or meta.get('config_sha256') != sha256_file(cfg_path):
        raise ValueError(f'match config binding mismatch for {variant}')
    if meta.get('check_layers') != VARIANT_LAYERS[variant]:
        raise ValueError(f'match check layers mismatch for {variant}')
    if meta.get('prune') != dict(tau=PRUNE_TAU, grid=PRUNE_GRID,
                                  min_edges=PRUNE_MIN_EDGES, seed=PRUNE_SEED):
        raise ValueError(f'match prune params mismatch for {variant}')
    if Path(meta.get('features_meta', '')).resolve() != Path(features_meta_path).resolve():
        raise ValueError(f'match features meta path mismatch for {variant}')
    if Path(meta.get('inputs_meta', '')).resolve() != Path(inputs_meta_path).resolve():
        raise ValueError(f'match inputs meta path mismatch for {variant}')
    pairs = md.get('pairs')
    if not isinstance(pairs, list) or len(pairs) != N_EXPECTED:
        raise ValueError(f'match pairs length mismatch for {variant}')
    ids = [p.get('pair_id') for p in pairs if isinstance(p, dict)]
    if len(ids) != N_EXPECTED or ids != list(expected_ids):
        raise ValueError(f'match pair id order/set mismatch for {variant}')
    norm = {}
    for p in pairs:
        pid = p['pair_id']
        if p.get('error') is not None:
            raise ValueError(f'match error present for {variant} {pid}')
        if not isinstance(p.get('kept'), list) or not isinstance(p.get('pps'), list):
            raise ValueError(f'match kept/pps missing for {variant} {pid}')
        pps = validate_idx_pairs_json(p['pps'], f'{variant}.{pid}.pps')
        kept = validate_idx_pairs_json(p['kept'], f'{variant}.{pid}.kept')
        if int(p.get('n_pps', -1)) != len(pps) or int(p.get('n_kept', -1)) != len(kept):
            raise ValueError(f'match count mismatch for {variant} {pid}')
        if len(kept) and not set(map(tuple, kept.tolist())).issubset(set(map(tuple, pps.tolist()))):
            raise ValueError(f'kept not subset of pps for {variant} {pid}')
        norm[pid] = (pps, kept)
    return md, norm


def _load_feature_arrays(fm, sources, targets):
    import torch
    src_feat = {}; tgt_feat = {}
    for rec in sources:
        p = Path(rec['path'])
        if not p.is_file() or sha256_file(p) != rec['sha256']:
            raise ValueError(f'source feature content changed before GT load: {rec["image_file"]}')
        it = torch.load(str(p), map_location='cpu')
        if list(it.get('rgb_df_f', {}).keys()) != EXTRACT_LAYERS:
            raise ValueError(f'source feature layer keys mismatch {rec["image_file"]}')
        u = np.asarray(it['rgb_kpts_uv'], dtype=np.int64)
        x = np.asarray(it['rgb_kpts_xyz'], dtype=np.float64)
        if u.ndim != 2 or u.shape[1] != 2 or x.shape != (len(u), 3) or not np.isfinite(x).all():
            raise ValueError(f'bad source keypoint shapes/content {rec["image_file"]}')
        src_feat[rec['image_file']] = u
    for rec in targets:
        p = Path(rec['path'])
        if not p.is_file() or sha256_file(p) != rec['sha256']:
            raise ValueError(f'target feature content changed before GT load: {rec["cloud_file"]}')
        it = torch.load(str(p), map_location='cpu')
        if list(it.get('dpt_df_f', {}).keys()) != EXTRACT_LAYERS:
            raise ValueError(f'target feature layer keys mismatch {rec["cloud_file"]}')
        x = np.asarray(it['dpt_kpts_xyz'], dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError(f'bad target keypoint shape/content {rec["cloud_file"]}')
        tgt_feat[rec['cloud_file']] = x
    return src_feat, tgt_feat


def _validate_indices(norm, src_feat, tgt_feat, inf_rows):
    for r in inf_rows:
        pid = r['pair_id']
        n_s = len(src_feat[r['image_file']]); n_t = len(tgt_feat[r['cloud_file']])
        for variant in ('l246', 'l046'):
            pps, kept = norm[variant][pid]
            for name, arr in (('pps', pps), ('kept', kept)):
                if len(arr) and ((arr[:, 0] < 0).any() or (arr[:, 0] >= n_s).any() or
                                 (arr[:, 1] < 0).any() or (arr[:, 1] >= n_t).any()):
                    raise ValueError(f'{variant} {pid} {name} indices out of range')


def _invalid_pair():
    return dict(num_corr=0, num_corr_pnp=0, num_corr_ir=0,
                IR=0.0, FMR=0, RR=0, pose_valid=False, RRE=None, RTE=None,
                bad_pose=True)


def _eval_pair_timed(pps, u_src, xyz_tgt, D_gt, K, T_gt, pcd):
    """Exact copy of eval_agreement_v2.eval_freereg_pair with PnP timing split."""
    t_pnp = 0.0
    t_all0 = time.perf_counter()
    if pps is None or len(pps) == 0:
        res = _invalid_pair()
        return res, 0.0, time.perf_counter() - t_all0
    pps = np.asarray(pps, int)
    if pps.ndim != 2 or pps.shape[1] != 2:
        raise ValueError('invalid pps shape')
    u_all_src = np.asarray(u_src, int); xyz_all = np.asarray(xyz_tgt, float)
    uv0 = u_all_src[pps[:, 0]]
    xt0 = xyz_all[pps[:, 1]]
    H, W = D_gt.shape[:2]
    corr_valid = ((uv0[:, 0] >= 0) & (uv0[:, 0] < W) &
                  (uv0[:, 1] >= 0) & (uv0[:, 1] < H) &
                  np.isfinite(xt0).all(1) & (np.abs(xt0).sum(1) > 0))
    uv_pnp = uv0[corr_valid].astype(np.float64)
    xt_pnp = xt0[corr_valid]
    num_pnp = int(len(uv_pnp))
    d_ir = D_gt[uv_pnp[:, 1].astype(int), uv_pnp[:, 0].astype(int)].astype(np.float64) if num_pnp else np.zeros(0)
    ir_mask = (d_ir > 0.0) & (d_ir <= DEPTH_LIMIT) & np.isfinite(d_ir)
    uv_ir = uv_pnp[ir_mask]; xt_ir = xt_pnp[ir_mask]; d_ir = d_ir[ir_mask]
    num_ir = int(len(uv_ir))
    if num_ir > 0:
        xsm = backproject_uv(uv_ir, d_ir, K)
        xt_img = xt_ir @ T_gt[:3, :3].T + T_gt[:3, 3]
        dist = np.linalg.norm(xt_img - xsm, axis=1)
        ins = int(np.sum(dist < IR_RADIUS))
        ir = float(ins / num_ir); fmr = int(ir >= IR_FMR_THR)
    else:
        ins = 0; ir = 0.0; fmr = 0
    out = dict(num_corr=num_pnp, num_corr_pnp=num_pnp, num_corr_ir=num_ir,
               n_inliers=ins, IR=ir, FMR=fmr, RR=0, pose_valid=False,
               RRE=None, RTE=None, bad_pose=True)
    if num_pnp >= 4:
        tp0 = time.perf_counter()
        T_est, _ = pnp_ransac(xt_pnp, uv_pnp, K)
        t_pnp += time.perf_counter() - tp0
        if T_est is not None:
            rmse = rmse_points(pcd, T_gt, T_est)
            rre, rte = rre_rte(T_gt, T_est)
            out.update(RR=int(rmse < RMSE_THR), rmse=rmse,
                       pose_valid=True, RRE=rre, RTE=rte,
                       bad_pose=bool(rre >= RRE_BAD or rte >= RTE_BAD))
    if num_pnp < 4 or not out['pose_valid']:
        out['bad_pose'] = True
    other = max(0.0, (time.perf_counter() - t_all0) - t_pnp)
    return out, float(t_pnp), float(other)


def _summarize(per_pair, pair_ids, scene_map):
    scenes = sorted(set(scene_map[p] for p in pair_ids))
    per_scene = []
    for sc in scenes:
        ids = [p for p in pair_ids if scene_map[p] == sc]
        rr = []; bad = []; irs = []; fmrs = []; rres = []; rtes = []
        n_valid = 0; nn_pnp = []; nn_ir = []
        for pid in ids:
            m = per_pair[pid]
            rr.append(float(m['RR']))
            bad.append(1.0 if m['bad_pose'] else 0.0)
            irs.append(float(m['IR'])); fmrs.append(float(m['FMR']))
            nn_pnp.append(float(m.get('num_corr_pnp', 0)))
            nn_ir.append(float(m.get('num_corr_ir', 0)))
            if bool(m.get('pose_valid')) and m.get('RRE') is not None and m.get('RTE') is not None:
                n_valid += 1
                rres.append(float(m['RRE'])); rtes.append(float(m['RTE']))
        d = dict(scene=sc, n=len(ids), n_valid=n_valid,
                 RR=float(np.mean(rr)), IR=float(np.mean(irs)), FMR=float(np.mean(fmrs)),
                 bad_pose_rate=float(np.mean(bad)), bad_pose_total=int(sum(bad)),
                 num_corr_pnp_mean=float(np.mean(nn_pnp)),
                 num_corr_ir_mean=float(np.mean(nn_ir)))
        if n_valid:
            d.update(RRE_mean=float(np.mean(rres)), RRE_median=float(np.median(rres)),
                     RTE_mean=float(np.mean(rtes)), RTE_median=float(np.median(rtes)))
        else:
            d.update(RRE_mean=None, RRE_median=None, RTE_mean=None, RTE_median=None)
        per_scene.append(d)
    valid_scenes = [x for x in per_scene if x['n_valid'] > 0]
    out = dict(
        n=len(pair_ids), n_scenes=len(scenes),
        n_valid_pairs=int(sum(x['n_valid'] for x in per_scene)),
        n_invalid_pairs=int(len(pair_ids) - sum(x['n_valid'] for x in per_scene)),
        n_valid_scenes=len(valid_scenes),
        IR=float(np.mean([x['IR'] for x in per_scene])),
        FMR=float(np.mean([x['FMR'] for x in per_scene])),
        RR=float(np.mean([x['RR'] for x in per_scene])),
        bad_pose_rate=float(np.mean([x['bad_pose_rate'] for x in per_scene])),
        bad_pose_total=int(sum(x['bad_pose_total'] for x in per_scene)),
        num_corr_pnp_mean=float(np.mean([x['num_corr_pnp_mean'] for x in per_scene])),
        num_corr_ir_mean=float(np.mean([x['num_corr_ir_mean'] for x in per_scene])),
        per_scene=per_scene,
    )
    for k in ('RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median'):
        vals = [x[k] for x in valid_scenes]
        out[k] = None if not vals else float(np.mean([float(v) for v in vals]))
    return out


def _fmt(x, nd=4):
    return 'N/A' if x is None else f'{float(x):.{nd}f}'


def _format_summary_line(k, v):
    return (f"{k} RR={_fmt(v['RR'], 6)} RRE={_fmt(v['RRE_mean'])}/{_fmt(v['RRE_median'])} "
            f"RTE={_fmt(v['RTE_mean'])}/{_fmt(v['RTE_median'])} bad={v['bad_pose_total']} "
            f"bad_rate={_fmt(v['bad_pose_rate'])} IR={_fmt(v['IR'])} FMR={_fmt(v['FMR'])} "
            f"valid={v['n_valid_pairs']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs-meta', default=str(INPUTS_META))
    ap.add_argument('--features-meta', default=str(FEATURES_META))
    ap.add_argument('--matches-l246', default=str(MATCHES / 'matches_l246.json'))
    ap.add_argument('--matches-l046', default=str(MATCHES / 'matches_l046.json'))
    ap.add_argument('--manifest', default=str(GT_MANIFEST))
    ap.add_argument('--out', default=str(OUT / 'rgbdv2_da3ref_eval.json'))
    a = ap.parse_args()
    out_path = ensure_output_path(a.out)
    t_start = time.perf_counter()

    # ---- Phase-1 validation BEFORE any GT read ----
    t_pre0 = time.perf_counter()
    inf_rows = load_inference_manifest(INFERENCE_MANIFEST)
    expected_ids = [r['pair_id'] for r in inf_rows]
    if len(expected_ids) != N_EXPECTED:
        raise ValueError('inference manifest size mismatch')
    inputs_meta_path = Path(a.inputs_meta)
    features_meta_path = Path(a.features_meta)
    im, _, _ = verify_inputs_meta_full(inf_rows, inputs_meta_path, rerender_check=True)
    fm, src_fm, tgt_fm = verify_features_meta_full(
        inf_rows, im, inputs_meta_path, features_meta_path,
        require_complete=True, check_file_hashes=True)
    match_docs = {}
    match_norm = {}
    for variant, path in [('l246', Path(a.matches_l246)), ('l046', Path(a.matches_l046))]:
        md, norm = _check_match_doc(path, variant, expected_ids, inputs_meta_path, features_meta_path)
        match_docs[variant] = md
        match_norm[variant] = norm
    prevalidate_s = time.perf_counter() - t_pre0

    # Features are inference-visible; load/hashes and range-check all indices
    # before the GT boundary so malformed Phase-1 outputs fail before GT access.
    t_feat0 = time.perf_counter()
    src_feat, tgt_feat = _load_feature_arrays(fm, fm['sources'], fm['targets'])
    _validate_indices(match_norm, src_feat, tgt_feat, inf_rows)
    feature_load_s = time.perf_counter() - t_feat0

    # ---- Phase-2 GT manifest loaded only after all Phase-1 contracts pass ----
    t_gt0 = time.perf_counter()
    gt_top = json.load(open(a.manifest))
    if gt_top.get('inference_manifest_sha256') != sha256_file(INFERENCE_MANIFEST):
        raise ValueError('GT manifest inference_manifest_sha256 mismatch')
    gt_rows = load_gt_manifest(a.manifest)
    if [r['pair_id'] for r in gt_rows] != expected_ids:
        raise ValueError('GT manifest pair id order/set mismatch')
    for gr, ir in zip(gt_rows, inf_rows):
        for k in ('pair_id', 'scene', 'image_file', 'cloud_file', 'target_cloud',
                  'intrinsics', 'source_rgb'):
            if gr.get(k) != ir[k]:
                raise ValueError(f'GT manifest whitelist field {k} differs from inference row {gr["pair_id"]}')
    scene_map = {r['pair_id']: r['scene'] for r in gt_rows}
    gt_load_s = time.perf_counter() - t_gt0

    # GT file loading + evaluation loop
    t_gf0 = time.perf_counter()
    D_cache = {}; Q_cache = {}
    t_file0 = time.perf_counter()
    for r in gt_rows:
        if r['image_file'] not in D_cache:
            arr = np.array(Image.open(r['source_depth_gt']))
            if arr.shape != (480, 640):
                raise ValueError(f'bad GT depth shape {r["source_depth_gt"]}')
            D_cache[r['image_file']] = arr.astype(np.float64) / 1000.0
        if r['cloud_file'] not in Q_cache:
            Q_cache[r['cloud_file']] = np.load(r['target_cloud']).astype(np.float64)
    gt_file_load_s = time.perf_counter() - t_file0
    all_results = {v: {} for v in ('l246', 'l046')}
    pair_timing = {v: dict(pnp=0.0, other=0.0) for v in ('l246', 'l046')}
    pair_out = []
    t_eval0 = time.perf_counter()
    for r in gt_rows:
        pid = r['pair_id']; sc = r['scene']
        D_gt = D_cache[r['image_file']]
        pcd = Q_cache[r['cloud_file']]
        K = get_K(r)
        T_gt = T_gt_c2i(r)
        T_man = np.asarray(r['T_gt_c2i'], dtype=np.float64)
        if not np.allclose(T_gt, T_man, atol=1e-9):
            raise ValueError(f'T_gt manifest mismatch {pid}')
        u_src = src_feat[r['image_file']]
        xyz_tgt = tgt_feat[r['cloud_file']]
        row_out = dict(pair_id=pid, scene=sc)
        for variant in ('l246', 'l046'):
            pps, kept = match_norm[variant][pid]
            res, tp, to = _eval_pair_timed(kept, u_src, xyz_tgt, D_gt, K, T_gt, pcd)
            # cross-check timed copy against unified evaluator
            ref = eval_freereg_pair(kept, u_src, xyz_tgt, D_gt, K, T_gt, pcd)
            for k in ('num_corr', 'num_corr_pnp', 'num_corr_ir', 'IR', 'FMR', 'RR',
                      'pose_valid', 'RRE', 'RTE', 'bad_pose'):
                if (res[k] is None) != (ref[k] is None) or (res[k] is not None and res[k] != ref[k]):
                    raise ValueError(f'timed evaluator mismatch {variant} {pid} {k}: {res[k]} vs {ref[k]}')
            if int(res.get('n_inliers', 0)) != int(ref.get('n_inliers', 0)):
                raise ValueError(f'timed evaluator mismatch {variant} {pid} n_inliers')
            pair_timing[variant]['pnp'] += tp
            pair_timing[variant]['other'] += to
            if not all(np.isfinite([res[k] for k in ('IR', 'RR', 'FMR')])):
                raise ValueError(f'nonfinite eval result {variant} {pid}')
            res = to_builtin(res)
            all_results[variant][pid] = res
            row_out['da3_prune_' + variant] = res
        pair_out.append(row_out)
        if len(pair_out) % 50 == 0:
            print('eval', len(pair_out), '/', len(gt_rows), flush=True)
    eval_loop_s = time.perf_counter() - t_eval0
    eval_wall_s = time.perf_counter() - t_gf0
    summaries = {}
    for variant in ('l246', 'l046'):
        summaries['da3_prune_' + variant] = _summarize(all_results[variant], expected_ids, scene_map)
    out = dict(
        dataset='rgbdv2',
        protocol=dict(
            n=len(gt_rows), n_scenes=len(set(scene_map.values())),
            fixed_denominator=len(gt_rows),
            IR_radius=IR_RADIUS, depth_limit=DEPTH_LIMIT, IR_FMR_thr=IR_FMR_THR,
            RMSE_thr=RMSE_THR, RRE_bad=RRE_BAD, RTE_bad=RTE_BAD,
            PnP='cv2.solvePnPRansac SOLVEPNP_P3P iters=50000 reproj=8.0',
            GT='cloud_to_image = inv(image_pose) @ cloud_pose; T_gt from poses',
            aggregation='per-scene mean (RR/IR/FMR/RRE mean/RTE mean/bad rate) and per-scene median (RRE/RTE) then equal-weight macro across scenes; bad_pose_total summed',
            note='num_corr_pnp = valid pixel/finite target count for PnP; num_corr_ir = additionally filtered by 0<GT depth<=6m; timed copy cross-checked per pair against eval_freereg_pair',
        ),
        methods=summaries,
        meta=dict(
            complete=True,
            manifest=str(a.manifest), manifest_sha256=sha256_file(a.manifest),
            inference_manifest=str(INFERENCE_MANIFEST),
            inference_manifest_sha256=sha256_file(INFERENCE_MANIFEST),
            inputs_meta=str(inputs_meta_path), inputs_meta_sha256=sha256_file(inputs_meta_path),
            features_meta=str(features_meta_path), features_meta_sha256=sha256_file(features_meta_path),
            matches_l246=str(Path(a.matches_l246)), matches_l246_sha256=sha256_file(a.matches_l246),
            matches_l046=str(Path(a.matches_l046)), matches_l046_sha256=sha256_file(a.matches_l046),
            config_l246=str(MATCH_CONFIGS['l246']), config_l246_sha256=sha256_file(MATCH_CONFIGS['l246']),
            config_l046=str(MATCH_CONFIGS['l046']), config_l046_sha256=sha256_file(MATCH_CONFIGS['l046']),
            variant_layers=VARIANT_LAYERS,
            prune=dict(tau=PRUNE_TAU, grid=PRUNE_GRID, min_edges=PRUNE_MIN_EDGES, seed=PRUNE_SEED),
            train_free=True, gt_in_phase1=False,
            timing=dict(
                prevalidate_s=float(prevalidate_s), feature_load_s=float(feature_load_s),
                gt_load_s=float(gt_load_s), gt_file_load_s=float(gt_file_load_s),
                eval_loop_s=float(eval_loop_s), gt_phase_wall_s=float(eval_wall_s),
                pnp_s_l246=float(pair_timing['l246']['pnp']),
                pnp_s_l046=float(pair_timing['l046']['pnp']),
                other_eval_s_l246=float(pair_timing['l246']['other']),
                other_eval_s_l046=float(pair_timing['l046']['other']),
                wall_s=float(time.perf_counter() - t_start)),
            env=dict(platform=platform.platform(), cpu_count=os.cpu_count()),
        ),
        pairs=pair_out,
    )
    write_json(out_path, to_builtin(out))
    print('DONE eval wall=%.1fs prevalidate=%.2fs feat_lod=%.2fs gt_load=%.2fs gt_files=%.2fs loop=%.2fs out=%s' %
          (out['meta']['timing']['wall_s'], prevalidate_s, feature_load_s, gt_load_s,
           gt_file_load_s, eval_loop_s, out_path), flush=True)
    for k, v in summaries.items():
        print(_format_summary_line(k, v), flush=True)


if __name__ == '__main__':
    main()
