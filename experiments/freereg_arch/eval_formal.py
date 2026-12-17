"""Independent GT-only evaluator for formal A/B/C sealed outputs.

- Manifest is the fixed expected-pair set (denominator); missing pair records
  count as failure/abstain (never silently removed).
- Primary structural correspondence metrics: fit-time frozen 3D corner
  coords under GT rigid T, position <= 0.15 m AND every matched incident-edge
  pair in the frozen assignment has direction residual <= 15 deg (missing or
  <2 matched directions => invalid). Unique physical correspondences only;
  duplicates reported separately.
- Secondary official-style pixel-gtd metric (FreeReg pipeline/gen_eval.py
  convention, no +0.5 uv offset), reported separately with invalid/dup counts.
- Pose RR/RRE/RTE; abstain counts in RR denominator; missing/error records
  also count fail; RRE/RTE reported over non-abstain with coverage.
- FPS = N_pairs / sum(pair_total_time_s) only when all pair times exist.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))

DATASET_CFG = {
    'scannet': dict(ir_thres=0.3, rr_r=20.0, rr_t=0.5,
                    depth_min=0.01, depth_max=15.0, depth_scale=1000.0),
    '3dmatch': dict(ir_thres=0.3, rr_r=20.0, rr_t=0.5,
                    depth_min=0.01, depth_max=10.0, depth_scale=1000.0),
    'kitti': dict(ir_thres=3.0, rr_r=10.0, rr_t=3.0,
                  depth_min=0.5, depth_max=80.0, depth_scale=1.0),
}


def _bp(K, u, v, d):
    return np.array([(u - K[0, 2]) / K[0, 0] * d,
                     (v - K[1, 2]) / K[1, 1] * d, d], float)


def load_gt_for_row(row, dcfg):
    Ps = np.loadtxt(row['source_pose'])
    Pt = np.loadtxt(row['target_pose'])
    T_gt = np.linalg.inv(Pt) @ Ps
    gs = np.array(Image.open(row['source_gtd'])).astype(np.float32) / dcfg['depth_scale']
    gt_ = np.array(Image.open(row['target_gtd'])).astype(np.float32) / dcfg['depth_scale']
    from experiments.freereg_arch.data_io import load_intrinsics_from_files
    Ks, Kt = load_intrinsics_from_files(
        (gs.shape[0], gs.shape[1], 3), gt_.shape,
        row['source_pix_calib'], row['target_pix_calib'])
    return T_gt, gs, gt_, Ks, Kt


def eval_corr(corrs, T_gt, gs, gt_, Ks, Kt, dcfg):
    Rg = T_gt[:3, :3]; tg = T_gt[:3, 3]
    out = dict(ir=0.0, inliers=0, n_out=0, n_entries=len(corrs),
               duplicates=0, ir_pos=0.0, n_pos_ok=0,
               ir_dir=0.0, inliers_dir=0,
               dir_missing=0, dir_posmax_mean=0.0,
               ir_gt=0.0, in_gt=0, fmr_gt=False, fmr=False,
               n_pix_unique=0, n_pix_valid=0, n_pix_invalid=0,
               n_pix_dup=0, n_pix_nan=0)
    if not corrs:
        return out
    Hs, Ws = gs.shape; Ht, Wt = gt_.shape
    seen_struct = set()
    seen_pix = set()
    n_unique = 0
    n_pos = n_dir_ok = 0
    dir_missing = 0
    dir_maxes = []
    n_pix_valid = n_pix_true = n_pix_invalid = 0
    n_pix_nan = 0
    for c in corrs:
        # unique physical structural correspondence key
        key = None
        xs = np.asarray(c.get('xs', [np.nan] * 3), float)
        xt = np.asarray(c.get('xt', [np.nan] * 3), float)
        if np.isfinite(xs).all() and np.isfinite(xt).all():
            key = ('3d', tuple(np.round(xs, 4).tolist()),
                   tuple(np.round(xt, 4).tolist()))
        else:
            ps = c.get('pix_s', [np.nan, np.nan])
            pt = c.get('pix_t', [np.nan, np.nan])
            key = ('pix', tuple(np.round(ps, 2).tolist()),
                   tuple(np.round(pt, 2).tolist()))
        if key in seen_struct:
            out['duplicates'] += 1
        else:
            seen_struct.add(key)
            n_unique += 1
            if np.isfinite(xs).all() and np.isfinite(xt).all():
                sd = float(np.linalg.norm(Rg @ xs + tg - xt))
                if sd <= 0.15:
                    n_pos += 1
                    dps = c.get('dir_pairs_s') or []
                    dpt = c.get('dir_pairs_t') or []
                    if len(dps) >= 2 and len(dpt) == len(dps):
                        ds = np.asarray(dps, float) @ Rg.T
                        dt = np.asarray(dpt, float)
                        ds = ds / np.maximum(np.linalg.norm(ds, axis=1,
                                                            keepdims=True), 1e-9)
                        dt = dt / np.maximum(np.linalg.norm(dt, axis=1,
                                                            keepdims=True), 1e-9)
                        ang = np.degrees(np.arccos(np.clip(
                            np.sum(ds * dt, axis=1), -1, 1)))
                        mx = float(np.max(ang))
                        dir_maxes.append(mx)
                        if mx <= 15.0:
                            n_dir_ok += 1
                    else:
                        dir_missing += 1
        # official-style pixel-gtd (unique pixel pairs)
        ps = c.get('pix_s', [np.nan, np.nan])
        pt = c.get('pix_t', [np.nan, np.nan])
        if not (np.isfinite(ps).all() and np.isfinite(pt).all()):
            n_pix_nan += 1
            n_pix_invalid += 1
            continue
        us, vs = int(round(ps[0])), int(round(ps[1]))
        ut, vt = int(round(pt[0])), int(round(pt[1]))
        if not (0 <= us < Ws and 0 <= vs < Hs and 0 <= ut < Wt and 0 <= vt < Ht):
            n_pix_invalid += 1
            continue
        pk = (us, vs, ut, vt)
        if pk in seen_pix:
            out['n_pix_dup'] += 1
            continue
        seen_pix.add(pk)
        dsc = float(gs[vs, us]); dtc = float(gt_[vt, ut])
        if not (np.isfinite(dsc) and np.isfinite(dtc) and
                dcfg['depth_min'] < dsc < dcfg['depth_max'] and
                dcfg['depth_min'] < dtc < dcfg['depth_max']):
            n_pix_invalid += 1
            continue
        Xs = _bp(Ks, float(us), float(vs), dsc)
        Xt = _bp(Kt, float(ut), float(vt), dtc)
        dist = float(np.linalg.norm(Rg @ Xs + tg - Xt))
        n_pix_valid += 1
        if dist < dcfg['ir_thres']:
            n_pix_true += 1
    ir = n_dir_ok / max(n_unique, 1)
    irgt = (n_pix_true / n_pix_valid) if n_pix_valid > 0 else 0.0
    pos_ir = float(n_pos / max(n_unique, 1))
    out.update(
        ir=pos_ir, inliers=int(n_pos), n_out=int(n_unique),
        n_pos_ok=int(n_pos), ir_pos=pos_ir,
        ir_dir=float(ir), inliers_dir=int(n_dir_ok),
        dir_missing=int(dir_missing),
        dir_posmax_mean=(float(np.mean(dir_maxes)) if dir_maxes else None),
        ir_gt=float(irgt), in_gt=int(n_pix_true),
        fmr_gt=bool(irgt > 0.05), fmr=bool(pos_ir > 0.05),
        n_pix_unique=int(len(seen_pix)), n_pix_valid=int(n_pix_valid),
        n_pix_invalid=int(n_pix_invalid), n_pix_nan=int(n_pix_nan))
    return out


def aggregate_config(config, by_pair, rows_by_id, gts, dcfg):
    pair_rows = []
    n = len(rows_by_id)
    n_missing = 0
    for pid, row in rows_by_id.items():
        rec = by_pair.get(pid, {}).get(config)
        if rec is None:
            n_missing += 1
            pair_rows.append(dict(pair_id=pid, scene=row['scene'],
                                  abstain=True, missing=True, rr=False,
                                  ir=0.0, inliers=0, ir_gt=0.0,
                                  fmr=False, fmr_gt=False))
            continue
        T_pred = rec.get('T')
        T = None if T_pred is None else np.asarray(T_pred, float)
        T_gt, gs, gt_, Ks, Kt = gts[pid]
        if T is None or not rec.get('has_pose', False):
            pm = dict(abstain=True, rre=None, rte=None, rr=False,
                      pred_scale=None)
            pms = dict(abstain=True, rre=None, rte=None, rr=False)
        else:
            from experiments.freereg_biedge.eval_protocol import pose_metrics
            pm = pose_metrics(T_gt, T, dcfg['rr_r'], dcfg['rr_t'])
            pms = pose_metrics(T_gt, T, 5.0, 0.2)
        cm = eval_corr(rec.get('correspondences', []), T_gt, gs, gt_,
                       Ks, Kt, dcfg)
        blocks = rec.get('blocks', [])
        decisions = [b.get('decision') for b in blocks]
        majors = [((b.get('major') or {}).get('major')
                   if isinstance(b.get('major'), dict) else b.get('major'))
                  for b in blocks]
        pair_rows.append(dict(
            pair_id=pid, scene=row['scene'], abstain=bool(pm['abstain']),
            missing=False, error=rec.get('error'),
            rre=pm['rre'], rte=pm['rte'], rr=bool(pm['rr']),
            strict_rr=bool(pms.get('rr', False)),
            pred_scale=pm.get('pred_scale'),
            **{k: cm[k] for k in ('ir', 'inliers', 'n_out', 'n_entries',
                                  'duplicates', 'ir_pos', 'n_pos_ok',
                                  'ir_dir', 'inliers_dir',
                                  'dir_missing', 'ir_gt', 'in_gt',
                                  'fmr_gt', 'fmr', 'n_pix_unique',
                                  'n_pix_valid', 'n_pix_invalid',
                                  'n_pix_dup', 'n_pix_nan')},
            n_blocks=len(blocks), decisions=decisions, majors=majors,
            total_time_s=rec.get('pair_total_time_s'),
            run_time_s=rec.get('total_time_s'),
            total_proposals=rec.get('total_proposals'),
            total_triples_sampled=rec.get('total_triples_sampled'),
            total_triples_valid=rec.get('total_triples_valid'),
            total_branch_calls=rec.get('total_branch_calls'),
        ))
    rr = sum(1 for r in pair_rows if r.get('rr')) / max(n, 1)
    strict_rr = sum(1 for r in pair_rows if r.get('strict_rr')) / max(n, 1)
    rres = [r['rre'] for r in pair_rows if r.get('rre') is not None]
    rtes = [r['rte'] for r in pair_rows if r.get('rte') is not None]
    times = [r.get('total_time_s') for r in pair_rows]
    timing_complete = bool(all(t is not None and np.isfinite(float(t)) and
                               float(t) >= 0 for t in times))
    irs = [r.get('ir', 0.0) for r in pair_rows]
    ins = [r.get('inliers', 0) for r in pair_rows]
    fmrs = [1.0 if r.get('fmr') else 0.0 for r in pair_rows]
    out = dict(
        n_pairs=n, n_missing=n_missing,
        complete_records=bool(n_missing == 0),
        n_pose=len(rres), n_abstain=n - len(rres),
        n_errors=sum(1 for r in pair_rows if r.get('error')),
        IR=float(np.mean(irs)) if irs else None,
        IN=float(np.mean(ins)) if ins else None,
        FMR=float(np.mean(fmrs)) if fmrs else None,
        IR_pos=float(np.mean([r.get('ir_pos', 0.0) for r in pair_rows])),
        IR_dir=float(np.mean([r.get('ir_dir', 0.0) for r in pair_rows])),
        IR_gt=float(np.mean([r.get('ir_gt', 0.0) for r in pair_rows])),
        IN_gt=float(np.mean([r.get('in_gt', 0) for r in pair_rows])),
        FMR_gt=float(np.mean([1.0 if r.get('fmr_gt') else 0.0
                              for r in pair_rows])),
        RR=float(rr), strict_RR=float(strict_rr),
        RRE_mean=float(np.mean(rres)) if rres else None,
        RRE_med=float(np.median(rres)) if rres else None,
        RTE_mean=float(np.mean(rtes)) if rtes else None,
        RTE_med=float(np.median(rtes)) if rtes else None,
        time_mean_s=(float(np.mean(times)) if timing_complete else None),
        FPS=(float(n / sum(times)) if timing_complete and sum(times) > 0
             else None),
        timing_complete=timing_complete,
        duplicates=sum(r.get('duplicates', 0) for r in pair_rows),
        dir_missing=sum(r.get('dir_missing', 0) for r in pair_rows),
        pairs=pair_rows,
    )
    by_scene = defaultdict(list)
    for r in pair_rows:
        by_scene[r.get('scene', '?')].append(r)
    out['per_scene'] = {
        sc: dict(n=len(v),
                 IR=float(np.mean([x.get('ir', 0.0) for x in v])),
                 RR=float(np.mean([1.0 if x.get('rr') else 0.0 for x in v])),
                 RRE_mean=(float(np.mean([x['rre'] for x in v
                                          if x.get('rre') is not None]))
                           if any(x.get('rre') is not None for x in v)
                           else None),
                 RTE_mean=(float(np.mean([x['rte'] for x in v
                                          if x.get('rte') is not None]))
                           if any(x.get('rte') is not None for x in v)
                           else None))
        for sc, v in by_scene.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sealed', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--dataset', default='scannet')
    args = ap.parse_args()
    dcfg = DATASET_CFG[args.dataset]
    sealed = json.load(open(args.sealed))
    man = json.load(open(sealed['manifest']))
    rows_by_id = {r['pair_id']: r for r in man['pairs']}
    gts = {pid: load_gt_for_row(row, dcfg) for pid, row in rows_by_id.items()}
    from experiments.freereg_biedge.eval_protocol import pose_metrics
    id_rr = id_strict = 0
    id_rre, id_rte = [], []
    for pid, (T_gt, gs, gt_, Ks, Kt) in gts.items():
        I = np.eye(4)
        pm = pose_metrics(T_gt, I, dcfg['rr_r'], dcfg['rr_t'])
        pms = pose_metrics(T_gt, I, 5.0, 0.2)
        id_rr += int(pm['rr']); id_strict += int(pms.get('rr', False))
        id_rre.append(pm['rre']); id_rte.append(pm['rte'])
    identity = dict(n=len(gts), RR=id_rr / max(len(gts), 1),
                    strict_RR=id_strict / max(len(gts), 1),
                    RRE_mean=float(np.mean(id_rre)),
                    RTE_mean=float(np.mean(id_rte)))
    summary = {}
    configs = sealed.get('config_order', list(sealed['configs'].keys()))
    for cfg in configs:
        summary[cfg] = aggregate_config(cfg, sealed['results'], rows_by_id,
                                        gts, dcfg)
    equiv = None
    if 'A_dual1' in configs and 'C_dual1' in configs:
        same = True
        diffs = []
        reasons = []
        n_pose_pairs = n_abstain_pairs = 0
        for pid in rows_by_id:
            a = sealed['results'].get(pid, {}).get('A_dual1')
            c = sealed['results'].get(pid, {}).get('C_dual1')
            if a is None or c is None:
                same = False; diffs.append(pid); reasons.append('missing'); continue
            if a.get('error') or c.get('error'):
                same = False; diffs.append(pid); reasons.append('error'); continue
            if not a.get('has_pose') and not c.get('has_pose'):
                n_abstain_pairs += 1
                if [b.get('decision') for b in a.get('blocks', [])] != \
                        [b.get('decision') for b in c.get('blocks', [])]:
                    same = False; diffs.append(pid); reasons.append('abstain_log')
                continue
            if not a.get('has_pose') or not c.get('has_pose'):
                same = False; diffs.append(pid); reasons.append('pose_presence'); continue
            Ta = a.get('T'); Tc = c.get('T')
            if not np.allclose(np.asarray(Ta, float), np.asarray(Tc, float),
                               atol=1e-8):
                same = False; diffs.append(pid); reasons.append('T'); continue
            ca = a.get('correspondences', []); cc = c.get('correspondences', [])
            ka = [(x['s'], x['t'], tuple(x.get('assign', [])))
                  for x in ca]
            kc = [(x['s'], x['t'], tuple(x.get('assign', [])))
                  for x in cc]
            if ka != kc:
                same = False; diffs.append(pid); reasons.append('corr'); continue
            n_pose_pairs += 1
        equiv = dict(equivalent=bool(same and len(rows_by_id) > 0),
                     diff_pairs=diffs, reasons=sorted(set(reasons)),
                     n_pairs=len(rows_by_id),
                     n_pose_pairs=n_pose_pairs,
                     n_abstain_pairs=n_abstain_pairs)
    out = dict(manifest=sealed['manifest'],
               manifest_name=sealed.get('manifest_name'),
               dataset=args.dataset, thresholds=dcfg,
               identity_baseline=identity,
               A_C_k1_equivalence=equiv,
               summary=summary,
               config_defs=sealed.get('configs'),
               meta=sealed.get('meta'))
    outp = Path(args.out) if args.out else Path(args.sealed).with_name(
        f"metrics_{sealed.get('manifest_name', 'sealed')}.json")
    json.dump(out, open(outp, 'w'), indent=1, ensure_ascii=False)
    print('identity', identity)
    if equiv:
        print('A/C k1 equivalence:', equiv['equivalent'],
              'diff_pairs', len(equiv['diff_pairs']), equiv['reasons'])
    print(f"{'config':24s} {'IR':>6s} {'IN':>5s} {'FMR':>5s} {'IRgtd':>6s} "
          f"{'RR':>5s} {'RRE':>6s} {'RTE':>6s} {'nP':>3s} {'miss':>4s} "
          f"{'err':>3s} {'FPS':>6s}")
    for cfg in configs:
        s = summary[cfg]
        def f(v, p=3):
            return '-' if v is None else f'{v:.{p}f}'
        print(f"{cfg:24s} {f(s['IR']):>6s} {f(s['IN'],2):>5s} "
              f"{f(s['FMR'],2):>5s} {f(s['IR_gt']):>6s} "
              f"{f(s['RR'],2):>5s} {f(s['RRE_mean'],1):>6s} "
              f"{f(s['RTE_mean']):>6s} {s['n_pose']:3d} "
              f"{s['n_missing']:4d} {s['n_errors']:3d} {f(s['FPS']):>6s}")
    print('saved', outp)


if __name__ == '__main__':
    main()
