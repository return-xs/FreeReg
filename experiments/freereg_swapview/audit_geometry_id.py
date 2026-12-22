"""Geometric + original-ID contract audit for SwapView-TF global proposal.

Offline diagnostic only: GT poses/depth are used exclusively to audit coordinate,
camera, projection and ID contracts.  Nothing here is used by the inference path.
No training, no tuned thresholds, no RoMa, no FreeReg branch/cache usage beyond
the shared TF-Global v2 D1-D3 operators.
"""
from __future__ import annotations
import argparse, json, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, T_gt_s2t, source_cloud_from_depth,
    native_source_field, rendered_field, edge_field, render_raw_depth,
    source_cloud_from_depth, structural_points_from_depth, render_raw_depth_ids,
)
from experiments.freereg_coarsepose.eval_agreement_v2 import (
    eval_ours_pair, rmse_points, rre_rte, valid_T,
)

K7 = np.array([[585.0, 0.0, 320.0], [0.0, 585.0, 240.0], [0.0, 0.0, 1.0]], float)
K525 = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]], float)
NAMED = ['pair_c91d4984432b707a10e2ba56', 'pair_55d58e2b3d7148e951dbb0a9',
         'pair_698034788292ca6efe14467b', 'pair_be727188231b449cb025af91',
         'pair_cf3b829139d15150eaf92128', 'pair_0b88beee9b95a9b70944da30']


def _q(a, levels=(0.05, 0.5, 0.95)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return None
    return {str(p): float(np.quantile(a, p)) for p in levels}


def _rot_angle_deg(T):
    R = np.asarray(T, float)[:3, :3]
    x = 0.5 * (np.trace(R.T @ R) - 1.0)
    return float(np.degrees(np.arccos(np.clip(x, -1.0, 1.0))))


def audit_pair(ds, row):
    rec = dict(pair_id=row['pair_id'], scene=row['scene'], overlap=float(row.get('overlap', 0.0)))
    try:
        pp = paths(ds, row); K = get_K(ds, row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        rec['shapes'] = dict(da3=list(Ds.shape), cloud=list(Q.shape), K=K.tolist())
        # ---- pose contract ----
        ps = np.asarray(row['source_pose'], float); pt = np.asarray(row['target_pose'], float)
        T_c2i = np.linalg.inv(ps) @ pt
        T_s2t = np.linalg.inv(T_c2i)
        rec['pose'] = dict(
            source_orth_err=float(np.abs(ps[:3, :3].T @ ps[:3, :3] - np.eye(3)).max()),
            target_orth_err=float(np.abs(pt[:3, :3].T @ pt[:3, :3] - np.eye(3)).max()),
            source_det=float(np.linalg.det(ps[:3, :3])),
            target_det=float(np.linalg.det(pt[:3, :3])),
            c2i_orth_err=float(np.abs(T_c2i[:3, :3].T @ T_c2i[:3, :3] - np.eye(3)).max()),
            c2i_det=float(np.linalg.det(T_c2i[:3, :3])),
            # independent code path: if poses are camera->world, s2t = inv(P_t)@P_s
            T_s2t_pose_path_diff=float(np.abs(T_s2t - (np.linalg.inv(pt) @ ps)).max()),
            note_T_s2t_vs_inv_T_c2i_is_algebraic_identity='not an independent check',
            gt_self_rre_deg=_rot_angle_deg(np.linalg.inv(T_s2t)),
            gt_self_rre_note='self-comparison non-zero iff pose matrix non-orthonormal; not an additive error floor',
        )
        if ds == '7scenes' and 'T_gt' in row:
            rec['pose']['manifest_T_gt_vs_T_s2t'] = float(np.abs(np.asarray(row['T_gt'], float) - T_s2t).max())
        if ds == 'scannet' and 'cloud_to_image' in row:
            rec['pose']['manifest_cloud_to_image_vs_T_c2i'] = float(np.abs(np.asarray(row['cloud_to_image'], float) - T_c2i).max())
        # ---- target cloud ----
        okq = np.isfinite(Q).all(1) & (Q[:, 2] > 1e-6)
        zq = Q[okq, 2]
        uq = K[0, 0] * Q[okq, 0] / np.maximum(zq, 1e-9) + K[0, 2]
        vq = K[1, 1] * Q[okq, 1] / np.maximum(zq, 1e-9) + K[1, 2]
        inq = (uq >= 0) & (uq < W) & (vq >= 0) & (vq < H)
        rec['target_cloud'] = dict(
            n=int(len(Q)), finite_frac=float(np.isfinite(Q).all(1).mean()),
            z_pos_frac=float((Q[:, 2] > 1e-6).mean()),
            z_quantiles=_q(zq), proj_inbounds_frac=float(inq.mean()) if okq.any() else 0.0,
        )
        # ---- source depth + scale ----
        Ds_ok = np.isfinite(Ds) & (Ds > 0)
        rec['source_da3'] = dict(
            finite_frac=float(np.isfinite(Ds).mean()), pos_frac=float(Ds_ok.mean()),
            quantiles=_q(Ds[Ds_ok]),
        )
        if row.get('source_depth_gt') and Path(row['source_depth_gt']).exists():
            import cv2
            Dgt = cv2.imread(row['source_depth_gt'], cv2.IMREAD_UNCHANGED)
            if Dgt is not None:
                Dgt = Dgt.astype(np.float64) / 1000.0
                both = Ds_ok & (Dgt > 0) & (Dgt < 10)
                ratio = Ds[both] / Dgt[both]
                rec['source_depth_gt'] = dict(
                    valid_frac=float((Dgt > 0).mean()), overlap_frac=float(both.mean()),
                    ratio_median=float(np.median(ratio)) if ratio.size else None,
                    ratio_q05_q95=_q(ratio, (0.05, 0.95)),
                    log_corr=float(np.corrcoef(np.log(Ds[both]), np.log(Dgt[both]))[0, 1]) if both.sum() > 10 else None,
                )
                # K hypothesis check on a deterministic subsample of GT depth pixels
                yy, xx = np.nonzero(both)
                if len(yy) > 20000:
                    step = int(np.ceil(len(yy) / 20000))
                    yy = yy[::step]; xx = xx[::step]
                d = Dgt[yy, xx]
                tree = cKDTree(Q[okq])
                kres = {}
                for nm, KK in [('K585', K), ('K525', K525)] if ds == '7scenes' else [('K_manifest', K)]:
                    X = np.stack([(xx - KK[0, 2]) / KK[0, 0] * d,
                                  (yy - KK[1, 2]) / KK[1, 1] * d, d], 1)
                    Xt = X @ T_s2t[:3, :3].T + T_s2t[:3, 3]
                    dist, _ = tree.query(Xt)
                    kres[nm] = dict(median=float(np.median(dist)),
                                    frac_lt_0p05=float((dist < 0.05).mean()),
                                    frac_lt_0p10=float((dist < 0.10).mean()),
                                    q10=_q(dist, (0.10, 0.90)))
                # wrong pose control (identity T_s2t)
                X = np.stack([(xx - K[0, 2]) / K[0, 0] * d,
                              (yy - K[1, 2]) / K[1, 1] * d, d], 1)
                Xid = X @ np.eye(3).T
                dist_id, _ = tree.query(Xid)
                kres['identity_control'] = dict(median=float(np.median(dist_id)),
                                                frac_lt_0p05=float((dist_id < 0.05).mean()))
                rec['gt_alignment'] = kres
        # ---- raw render + original ID contract ----
        Dt, supp_t, spacing_t, win_id, coll = render_raw_depth_ids(Q, K, H, W, radius=2)
        Dt_ref, supp_ref, spacing_ref = render_raw_depth(Q, K, H, W, radius=2)
        win_vals = win_id[win_id >= 0]
        z_from_id = Q[win_vals, 2] if len(win_vals) else np.zeros(0)
        D_at_id = Dt[win_id >= 0]
        rec['id_render'] = dict(
            depth_vs_reference_max_abs=float(np.abs(Dt - Dt_ref).max()),
            spacing_diff=float(abs(spacing_t - spacing_ref)),
            support_frac=float(supp_t.mean()),
            depth_nonzero_frac=float((Dt > 0).mean()),
            unique_winners=int(len(np.unique(win_vals))),
            valid_winner_pixels=int((win_id >= 0).sum()),
            invalid_winner_but_depth_pixels=int(((win_id < 0) & (Dt > 0)).sum()),
            depth_vs_winner_z_max_abs=float(np.abs(D_at_id - z_from_id).max()) if len(z_from_id) else 0.0,
            collision_pixels=int((coll > 1).sum()),
            max_collision=int(coll.max()),
        )
        # ---- native edge fields + structural points provenance ----
        Es, info_s = native_source_field(Ds, K, stride=4)
        dist_supp = ndi.distance_transform_edt(~supp_t).astype(np.float32)
        conf_t = np.exp(-0.5 * (dist_supp / max(3.5 * spacing_t, 1e-6)) ** 2)
        Et, feat_t, conf_t_s, vc_t = edge_field(Dt, K, stride=4, conf_map=conf_t)
        vc = feat_t['vc']
        Xt = feat_t['X'][vc].astype(np.float64)
        wt = Et[vc].astype(np.float64)
        ys0 = feat_t['ys0']; xs0 = feat_t['xs0']
        yy_c, xx_c = np.meshgrid(ys0, xs0, indexing='ij')
        coarse_win = win_id[yy_c, xx_c][vc]
        okid = coarse_win >= 0
        # nearest target cloud distance for structural points (provenance geometry)
        tree_t = cKDTree(Q[okq])
        d_nn, _ = tree_t.query(Xt)
        # GT source-view projection of target structural points (offline diagnostic)
        Xt_s = Xt @ T_c2i[:3, :3].T + T_c2i[:3, 3]
        zt = Xt_s[:, 2]
        ut = K[0, 0] * Xt_s[:, 0] / np.maximum(zt, 1e-9) + K[0, 2]
        vt = K[1, 1] * Xt_s[:, 1] / np.maximum(zt, 1e-9) + K[1, 2]
        in_s = (zt > 0) & (ut >= 0) & (ut < W) & (vt >= 0) & (vt < H)
        src_valid_px = np.isfinite(Ds) & (Ds > 0)
        if in_s.any():
            ui = np.clip(np.round(ut[in_s]).astype(int), 0, W - 1)
            vi = np.clip(np.round(vt[in_s]).astype(int), 0, H - 1)
            on_src_valid = float(src_valid_px[vi, ui].mean())
        else:
            on_src_valid = 0.0
        rec['fields'] = dict(
            source_edge_sum=float(Es.sum()), source_edge_nonzero_frac=float((Es > 0).mean()),
            target_edge_sum=float(Et.sum()), target_valid_coarse=int(vc.sum()),
            target_points=int(len(Xt)), target_weight_sum=float(wt.sum()),
            target_weight_quantiles=_q(wt), target_id_valid_frac=float(okid.mean()) if len(okid) else 0.0,
            target_structural_nn_median=float(np.median(d_nn)) if len(d_nn) else None,
            gt_projected_in_source_frac=float(in_s.mean()),
            gt_projected_on_source_valid_frac=on_src_valid,
            source_support=float(info_s['support_frac']),
        )
        # ---- evaluation convention sanity ----
        Tgt_s2t = T_s2t
        Tgt_c2i = T_c2i
        ev = eval_ours_pair(Tgt_s2t, Tgt_c2i, Q)
        rec['eval_contract'] = dict(
            gt_as_ours_vs_inv_gt=dict(RR=ev['RR'], rmse=ev['rmse'], RRE=ev['RRE'], RTE=ev['RTE'], pose_valid=ev['pose_valid']),
            rmse_direct=rmse_points(Q, Tgt_c2i, np.linalg.inv(Tgt_s2t)),
        )
        return rec
    except Exception:
        rec['error'] = traceback.format_exc()
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='7scenes', choices=['7scenes', 'scannet'])
    ap.add_argument('--pairs-file', default=None)
    ap.add_argument('--n-sample', type=int, default=12)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    if a.pairs_file:
        ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
        if a.n_sample > 0:
            # deterministic spread over the fixed sample list
            step = max(len(ids) // a.n_sample, 1)
            ids = ids[::step][:a.n_sample]
    else:
        ids = NAMED if a.dataset == '7scenes' else sorted(man)[:a.n_sample]
    t0 = time.time(); rows = []
    for i, pid in enumerate(ids):
        rec = audit_pair(a.dataset, man[pid])
        rows.append(rec)
        if 'error' in rec:
            print(i, pid, 'ERROR', rec['error'].splitlines()[-1], flush=True)
        else:
            print(i, pid, rec['scene'], 'orth', round(rec['pose']['c2i_orth_err'], 6),
                  'K585med', round(rec.get('gt_alignment', {}).get('K585', {}).get('median', float('nan')), 4),
                  'idOK', rec['id_render']['depth_vs_winner_z_max_abs'] < 1e-5,
                  'nXt', rec['fields']['target_points'], flush=True)
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(dataset=a.dataset, pairs=ids, n=len(ids),
                             note='offline geometric/ID audit; GT used only for audit; K7=585 convention'),
                   rows=rows, wall_s=time.time() - t0), open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
