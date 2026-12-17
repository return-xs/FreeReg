"""Independent GT-only evaluator for sealed EdgePX outputs.

Metrics (manifest denominator = fixed expected pair set; missing/error/abstain
are failure/zero for aggregate correspondence metrics):
  IR  = per-pair fraction of unique physical edge-point correspondences whose
        3D position error under GT RIGID transform is <= 0.15 m (truth = matches
        emitted by the method; duplicates removed by rounded (xs,xt) key);
  IN  = mean number of true unique correspondences per pair;
  FMR = fraction of pairs with IR > 0.05;
  IR_dir = fraction of unique correspondences with pos<=0.15m AND undirected
        tangent residual <= 15 deg (separate metric from P0 corner IR_dir);
  IR_gtd/IN_gtd/FMR_gtd = official-style pixel-gtd metric (0.3m, no +0.5 uv);
  RR/RRE/RTE at 20 deg / 0.5 m over ALL manifest pairs (abstain fails);
  strict_RR at 5 deg / 0.2 m diagnostic (not primary);
  FPS = n_pairs / sum(pair_total_time_s) when timings complete.
Selectors are reported separately: accepted (G0 gate+support), top_gate and
top_inl diagnostics. Gate decision is frozen in the sealed file; evaluator
never changes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))

from experiments.freereg_arch.data_io import load_intrinsics_from_files, load_intrinsics_from_files as _lif
from experiments.freereg_biedge.eval_protocol import pose_metrics

CFG = dict(ir_pos_thr=0.15, ir_dir_thr=15.0, ir_gtd_thr=0.3,
           rr_r=20.0, rr_t=0.5, strict_r=5.0, strict_t=0.2,
           depth_min=0.01, depth_max=15.0, depth_scale=1000.0)


def _bp(K, u, v, d):
    return np.array([(u - K[0, 2]) / K[0, 0] * d,
                     (v - K[1, 2]) / K[1, 1] * d, d], float)


def load_gt(row):
    Ps = np.loadtxt(row['source_pose'])
    Pt = np.loadtxt(row['target_pose'])
    T_gt = np.linalg.inv(Pt) @ Ps
    gs = np.array(Image.open(row['source_gtd'])).astype(np.float32) / CFG['depth_scale']
    gt_ = np.array(Image.open(row['target_gtd'])).astype(np.float32) / CFG['depth_scale']
    Ks, Kt = load_intrinsics_from_files(
        (gs.shape[0], gs.shape[1], 3), gt_.shape,
        row['source_pix_calib'], row['target_pix_calib'])
    return T_gt, gs, gt_, Ks, Kt


def eval_corr(corrs, T_gt, gs, gt_, Ks, Kt):
    out = dict(n_entries=len(corrs or []), n_unique=0, duplicates=0,
               n_pos=0, ir=0.0, inliers=0, fmr=False,
               n_dir_ok=0, ir_dir=0.0,
               n_pix_unique=0, n_pix_valid=0, n_pix_invalid=0,
               n_pix_nan=0, n_pix_dup=0, n_gt_true=0,
               ir_gt=0.0, in_gt=0, fmr_gt=False)
    if not corrs:
        return out
    Rg = T_gt[:3, :3]; tg = T_gt[:3, 3]
    Hs, Ws = gs.shape; Ht, Wt = gt_.shape
    seen_struct = set(); seen_pix = set()
    n_unique = n_pos = n_dir_ok = 0
    n_pix_valid = n_pix_true = n_pix_invalid = n_pix_nan = n_pix_dup = 0
    for c in corrs:
        xs = np.asarray(c.get('xs', [np.nan] * 3), float)
        xt = np.asarray(c.get('xt', [np.nan] * 3), float)
        if np.isfinite(xs).all() and np.isfinite(xt).all():
            key = ('3d', tuple(np.round(xs, 4).tolist()),
                   tuple(np.round(xt, 4).tolist()))
        else:
            ps = c.get('pix_s', [np.nan, np.nan]); pt = c.get('pix_t', [np.nan, np.nan])
            key = ('pix', tuple(np.round(ps, 2).tolist()),
                   tuple(np.round(pt, 2).tolist()))
        if key in seen_struct:
            out['duplicates'] += 1
        else:
            seen_struct.add(key)
            n_unique += 1
            if np.isfinite(xs).all() and np.isfinite(xt).all():
                if float(np.linalg.norm(Rg @ xs + tg - xt)) <= CFG['ir_pos_thr']:
                    n_pos += 1
                    ds = np.asarray(c.get('dir_s', [np.nan] * 3), float)
                    dt = np.asarray(c.get('dir_t', [np.nan] * 3), float)
                    if np.isfinite(ds).all() and np.isfinite(dt).all():
                        ns = np.linalg.norm(ds); nt = np.linalg.norm(dt)
                        if ns > 1e-9 and nt > 1e-9:
                            dot = float((Rg @ (ds / ns)) @ (dt / nt))
                            ang = float(np.degrees(np.arccos(np.clip(abs(dot), 0, 1))))
                            if ang <= CFG['ir_dir_thr']:
                                n_dir_ok += 1
        # official-style pixel-gtd (unique pixel pairs)
        ps = np.asarray(c.get('pix_s', [np.nan, np.nan]), float)
        pt = np.asarray(c.get('pix_t', [np.nan, np.nan]), float)
        if not (np.isfinite(ps).all() and np.isfinite(pt).all()):
            n_pix_nan += 1; n_pix_invalid += 1; continue
        us, vs = int(round(ps[0])), int(round(ps[1]))
        ut, vt = int(round(pt[0])), int(round(pt[1]))
        if not (0 <= us < Ws and 0 <= vs < Hs and 0 <= ut < Wt and 0 <= vt < Ht):
            n_pix_invalid += 1; continue
        pk = (us, vs, ut, vt)
        if pk in seen_pix:
            n_pix_dup += 1; continue
        seen_pix.add(pk)
        dsc = float(gs[vs, us]); dtc = float(gt_[vt, ut])
        if not (np.isfinite(dsc) and np.isfinite(dtc) and
                CFG['depth_min'] < dsc < CFG['depth_max'] and
                CFG['depth_min'] < dtc < CFG['depth_max']):
            n_pix_invalid += 1; continue
        Xs = _bp(Ks, float(us), float(vs), dsc)
        Xt = _bp(Kt, float(ut), float(vt), dtc)
        dist = float(np.linalg.norm(Rg @ Xs + tg - Xt))
        n_pix_valid += 1
        if dist < CFG['ir_gtd_thr']:
            n_pix_true += 1
    out.update(
        n_unique=n_unique,
        n_pos=int(n_pos),
        ir=float(n_pos / max(n_unique, 1)),
        inliers=int(n_pos),
        fmr=bool(n_pos / max(n_unique, 1) > 0.05),
        n_dir_ok=int(n_dir_ok),
        ir_dir=float(n_dir_ok / max(n_unique, 1)),
        n_pix_unique=int(len(seen_pix)),
        n_pix_valid=int(n_pix_valid),
        n_pix_invalid=int(n_pix_invalid),
        n_pix_nan=int(n_pix_nan),
        n_pix_dup=int(n_pix_dup),
        n_gt_true=int(n_pix_true),
        ir_gt=float(n_pix_true / n_pix_valid) if n_pix_valid > 0 else 0.0,
        in_gt=int(n_pix_true),
        fmr_gt=bool((n_pix_true / n_pix_valid) > 0.05) if n_pix_valid > 0 else False,
    )
    return out


def aggregate(records, rows, gts, selector, pair_times=True):
    by_pair = {r['pair_id']: r for r in records}
    pair_rows = []
    n = len(rows)
    n_missing = 0
    for row in rows:
        pid = row['pair_id']
        T_gt, gs, gt_, Ks, Kt = gts[pid]
        rec = by_pair.get(pid)
        if rec is None:
            n_missing += 1
            pair_rows.append(dict(pair_id=pid, scene=row['scene'], missing=True,
                                  abstain=True, rr=False, strict_rr=False,
                                  rre=None, rte=None, ir=0.0, inliers=0,
                                  n_unique=0, ir_dir=0.0, n_dir_ok=0,
                                  fmr=False, ir_gt=0.0, in_gt=0, fmr_gt=False,
                                  n_pix_valid=0, total_time_s=None))
            continue
        sel = rec.get('selections', {}).get(selector)
        if sel is None or sel.get('T') is None:
            pm = dict(abstain=True, rre=None, rte=None, rr=False)
            pms = dict(abstain=True, rr=False)
            cm = eval_corr([], T_gt, gs, gt_, Ks, Kt)
        else:
            T = np.asarray(sel['T'], float)
            pm = pose_metrics(T_gt, T, CFG['rr_r'], CFG['rr_t'])
            pms = pose_metrics(T_gt, T, CFG['strict_r'], CFG['strict_t'])
            cm = eval_corr(sel.get('correspondences', []), T_gt, gs, gt_, Ks, Kt)
        pair_rows.append(dict(
            pair_id=pid, scene=row['scene'], missing=False,
            abstain=bool(pm.get('abstain', False)),
            rre=pm.get('rre'), rte=pm.get('rte'),
            rr=bool(pm.get('rr', False)),
            strict_rr=bool(pms.get('rr', False)),
            pred_scale=pm.get('pred_scale'),
            gate_score=(sel or {}).get('gate_score'),
            gate_pass=(sel or {}).get('gate_pass'),
            n_pairs_output=(sel or {}).get('n_pairs'),
            total_time_s=rec.get('pair_total_time_s'),
            gate_eval_time_s=rec.get('timings', {}).get('gate_eval_time_s'),
            match_time_s=rec.get('timings', {}).get('match_time_s'),
            source_time_s=rec.get('timings', {}).get('source_total_time_s'),
            input_time_s=rec.get('timings', {}).get('input_load_time_s'),
            base_time_s=rec.get('timings', {}).get('base_time_s'),
            **cm,
        ))
    n_pose = sum(1 for r in pair_rows if not r['abstain'])
    rres = [r['rre'] for r in pair_rows if r['rre'] is not None]
    rtes = [r['rte'] for r in pair_rows if r['rte'] is not None]
    times = [r['total_time_s'] for r in pair_rows]
    timing_complete = bool(all(t is not None and np.isfinite(float(t)) and
                               float(t) >= 0 for t in times))
    irs = [r['ir'] for r in pair_rows]
    ins = [r['inliers'] for r in pair_rows]
    fmrs = [1.0 if r['fmr'] else 0.0 for r in pair_rows]
    dirs = [r['ir_dir'] for r in pair_rows]
    irg = [r['ir_gt'] for r in pair_rows]
    ing = [r['in_gt'] for r in pair_rows]
    fmrg = [1.0 if r['fmr_gt'] else 0.0 for r in pair_rows]
    out = dict(
        selector=selector, n_pairs=n, n_missing=n_missing,
        n_pose=n_pose, n_abstain=n - n_pose,
        n_accepted=(sum(1 for r in pair_rows if r.get('gate_pass')) if selector == 'accepted' else None),
        n_wrong_accepted=(sum(1 for r in pair_rows if r.get('gate_pass') and not r['rr']) if selector == 'accepted' else None),
        IR=float(np.mean(irs)), IN=float(np.mean(ins)), FMR=float(np.mean(fmrs)),
        IR_dir=float(np.mean(dirs)),
        IR_gt=float(np.mean(irg)), IN_gt=float(np.mean(ing)), FMR_gt=float(np.mean(fmrg)),
        RR=float(sum(1 for r in pair_rows if r['rr']) / max(n, 1)),
        strict_RR=float(sum(1 for r in pair_rows if r['strict_rr']) / max(n, 1)),
        RRE_mean=float(np.mean(rres)) if rres else None,
        RRE_med=float(np.median(rres)) if rres else None,
        RTE_mean=float(np.mean(rtes)) if rtes else None,
        RTE_med=float(np.median(rtes)) if rtes else None,
        time_mean_s=(float(np.mean(times)) if timing_complete else None),
        FPS=(float(n / sum(times)) if timing_complete and sum(times) > 0 else None),
        timing_complete=timing_complete,
        mean_times=dict(
            input_load=float(np.mean([r['input_time_s'] for r in pair_rows if r.get('input_time_s') is not None])) if any(r.get('input_time_s') is not None for r in pair_rows) else None,
            source=float(np.mean([r['source_time_s'] for r in pair_rows if r.get('source_time_s') is not None])) if any(r.get('source_time_s') is not None for r in pair_rows) else None,
            match=float(np.mean([r['match_time_s'] for r in pair_rows if r.get('match_time_s') is not None])) if any(r.get('match_time_s') is not None for r in pair_rows) else None,
            gate_eval=float(np.mean([r['gate_eval_time_s'] for r in pair_rows if r.get('gate_eval_time_s') is not None])) if any(r.get('gate_eval_time_s') is not None for r in pair_rows) else None,
        ),
        duplicates=sum(r.get('duplicates', 0) for r in pair_rows),
        pairs=pair_rows,
    )
    by_scene = defaultdict(list)
    for r in pair_rows:
        by_scene[r['scene']].append(r)
    out['per_scene'] = {
        sc: dict(n=len(v),
                 IR=float(np.mean([x['ir'] for x in v])),
                 IN=float(np.mean([x['inliers'] for x in v])),
                 RR=float(np.mean([1.0 if x['rr'] else 0.0 for x in v])),
                 n_pose=sum(1 for x in v if not x['abstain']),
                 RRE_mean=(float(np.mean([x['rre'] for x in v if x['rre'] is not None]))
                           if any(x['rre'] is not None for x in v) else None))
        for sc, v in sorted(by_scene.items())}
    return out


def evaluate(sealed_path, manifest_path):
    sealed = json.load(open(sealed_path))
    manifest = json.load(open(manifest_path))
    rows = manifest['pairs']
    if sealed.get('manifest_md5') and hashlib.md5(Path(manifest_path).read_bytes()).hexdigest() != sealed['manifest_md5']:
        raise ValueError('manifest hash mismatch sealed vs evaluated')
    code_check = {}
    for rel, expected in (sealed.get('code_hashes') or {}).items():
        p = ROOT / rel
        actual = None
        if p.exists():
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            actual = h.hexdigest()
        code_check[rel] = dict(expected=expected, actual=actual,
                               ok=bool(actual == expected))
    code_ok = bool(code_check) and all(v['ok'] for v in code_check.values())
    if not code_ok:
        raise ValueError('sealed code hash verification failed: ' +
                         str([k for k, v in code_check.items() if not v['ok']]))
    # verify sealed input hashes against manifest/raw files + target dense depth
    input_check = {}
    by_pair = {r.get('pair_id'): r for r in sealed.get('records', [])}
    if len(by_pair) != len(sealed.get('records', [])):
        raise ValueError('duplicate pair_id in sealed records')
    if set(by_pair.keys()) != set(r['pair_id'] for r in rows):
        raise ValueError('sealed pair_id set does not match manifest pairs')
    REQUIRED_INPUT_KEYS = ['source_rgb', 'source_depth_da3', 'target_raw_depth', 'dense_tgt',
                           'rgb_calib', 'dpt_calib', 'sam3_key_masks', 'sam3_key_meta']
    for row in rows:
        rec = by_pair.get(row['pair_id']) or {}
        ih = rec.get('input_hashes') or {}
        if set(ih.keys()) != set(REQUIRED_INPUT_KEYS):
            raise ValueError(f'input hash key set mismatch for {row["pair_id"]}: {sorted(ih.keys())}')
        scene, tgt = row['scene'], row['tgt']
        expected_paths = {
            'source_rgb': Path(row['source_rgb']),
            'source_depth_da3': Path(row['source_depth_da3']),
            'target_raw_depth': Path(row['target_raw_depth']),
            'dense_tgt': ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.dense.depth.png',
            'rgb_calib': Path(row['source_pix_calib']),
            'dpt_calib': Path(row['target_pix_calib']),
            'sam3_key_masks': ROOT / 'output/freereg_coarsepose/sam3' / scene / row['src'] / 'sam3_masks.npz',
            'sam3_key_meta': ROOT / 'output/freereg_coarsepose/sam3' / scene / row['src'] / 'sam3_meta.json',
        }
        for k in REQUIRED_INPUT_KEYS:
            p = expected_paths[k]
            h = hashlib.md5(p.read_bytes()).hexdigest()
            ok = (h == ih[k])
            input_check[f"{row['pair_id']}:{k}"] = ok
            if not ok:
                raise ValueError(f'input hash mismatch after sealing: {row["pair_id"]} {k}')
    gts = {}
    for row in rows:
        gts[row['pair_id']] = load_gt(row)
    # verify sealed code hashes present (do not re-run)
    out = dict(sealed_file=str(sealed_path), config=sealed.get('config'),
               split=sealed.get('split'),
               code_hash_ok=code_ok, code_hashes_checked=len(code_check),
               input_hash_ok=bool(input_check) and all(input_check.values()),
               input_hashes_checked=len(input_check),
               gate_caveat=sealed.get('gate_caveat'),
               complete_sealed=sealed.get('complete'),
               selectors={})
    # identity baseline
    id_rows = []
    for row in rows:
        T_gt = gts[row['pair_id']][0]
        pm = pose_metrics(T_gt, np.eye(4), CFG['rr_r'], CFG['rr_t'])
        pms = pose_metrics(T_gt, np.eye(4), CFG['strict_r'], CFG['strict_t'])
        id_rows.append(dict(rr=pm['rr'], rre=pm['rre'], rte=pm['rte'],
                            strict_rr=pms['rr']))
    out['identity'] = dict(RR=float(np.mean([x['rr'] for x in id_rows])),
                           strict_RR=float(np.mean([x['strict_rr'] for x in id_rows])),
                           RRE_mean=float(np.mean([x['rre'] for x in id_rows])),
                           RTE_mean=float(np.mean([x['rte'] for x in id_rows])))
    for sel in ('accepted', 'top_gate', 'top_inl'):
        out['selectors'][sel] = aggregate(sealed['records'], rows, gts, sel)
    return out


def fmt_table(out):
    lines = []
    for sel, a in out['selectors'].items():
        def f(x, fmt='.3f'):
            return '—' if x is None else format(x, fmt)
        lines.append(
            f"| {out['config']} | {out['split']} | {sel} | {a['n_pose']:2d} | "
            f"{f(a['IR'])} | {f(a['IN'],'.2f')} | {f(a['FMR'])} | "
            f"{f(a['IR_dir'])} | {f(a['IR_gt'])} | {f(a['RR'])} | "
            f"{f(a['RRE_mean'],'.2f')} | {f(a['RTE_mean'],'.3f')} | "
            f"{f(a['FPS'],'.3f')} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sealed', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    res = evaluate(args.sealed, args.manifest)
    print(fmt_table(res))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(args.out, 'w'), indent=1)
        print('saved', args.out)
