"""Phase-2 offline AGENTS v2 evaluator for RGBDScenesV2 test selections.

Reads selection + inference artifacts FIRST (no GT), validates exact binding
(manifest SHA, proposal file SHAs, candidate order/pose hashes, contracts),
and only then loads the GT manifest (poses/sensor depth paths/target clouds).
Fixed denominator 231. Missing per-method outputs are invalid metrics in the
denominator; malformed/duplicate/extra outputs and contract errors raise.
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import (
    load_gt_manifest, sha256_file, T_gt_c2i, MANIFEST, N_EXPECTED,
)
from experiments.freereg_rgbdv2.rgbdv2_binding import (
    EXPECTED_METHODS, load_proposal_bundle, validate_selection_binding,
)
from experiments.freereg_rgbdv2.rgbdv2_provenance import target_inputs_sha256
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair, valid_T
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics


def _valid_metric(m):
    if not isinstance(m, dict) or not bool(m.get('pose_valid')):
        return False
    try:
        return bool(np.isfinite(float(m.get('RRE'))) and np.isfinite(float(m.get('RTE'))))
    except Exception:
        return False


def _invalid_metric():
    return dict(num_corr=None, IR=None, FMR=None, RR=0, pose_valid=False,
                RRE=None, RTE=None, bad_pose=True)


def _summarize(sel, pair_ids, scene_map):
    per = []
    scenes = sorted(set(scene_map[p] for p in pair_ids))
    for sc in scenes:
        ids = [p for p in pair_ids if scene_map[p] == sc]
        rr = []; bad = []; rres = []; rtes = []; n_valid = 0
        for pid in ids:
            m = sel[pid]
            if not _valid_metric(m):
                rr.append(0.0); bad.append(1.0)
                continue
            n_valid += 1
            rr.append(float(m['RR']))
            bad.append(1.0 if bool(m['bad_pose']) else 0.0)
            rres.append(float(m['RRE'])); rtes.append(float(m['RTE']))
        d = dict(scene=sc, n=len(ids), n_valid=n_valid,
                 RR=float(np.mean(rr)), bad_pose_rate=float(np.mean(bad)),
                 bad_pose_total=int(sum(bad)))
        if n_valid:
            d.update(RRE_mean=float(np.mean(rres)), RRE_median=float(np.median(rres)),
                     RTE_mean=float(np.mean(rtes)), RTE_median=float(np.median(rtes)))
        else:
            d.update(RRE_mean=None, RRE_median=None, RTE_mean=None, RTE_median=None)
        per.append(d)
    out = dict(n=len(pair_ids), n_scenes=len(scenes),
               n_valid_pairs=int(sum(x['n_valid'] for x in per)),
               n_invalid_pairs=int(len(pair_ids) - sum(x['n_valid'] for x in per)),
               IR=None, FMR=None, IR_FMR_note='not_applicable_pose_only')
    for k in ('RR', 'bad_pose_rate'):
        out[k] = float(np.mean([float(x[k]) for x in per]))
    valid_per = [x for x in per if x['n_valid'] > 0]
    out['n_valid_scenes'] = len(valid_per)
    for k in ('RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median'):
        vals = [x[k] for x in valid_per]
        out[k] = None if not vals else float(np.mean([float(v) for v in vals]))
    out['bad_pose_total'] = int(sum(x['bad_pose_total'] for x in per))
    out['per_scene'] = per
    return out


def _to_rr(m):
    return int(m['RR']) if _valid_metric(m) else 0


def _paired(sel_a, sel_b, scene_map, pair_ids):
    per = []
    for sc in sorted(set(scene_map[p] for p in pair_ids)):
        ids = [p for p in pair_ids if scene_map[p] == sc]
        a = [_to_rr(sel_a[p]) for p in ids]
        b = [_to_rr(sel_b[p]) for p in ids]
        rep = int(sum(1 for x, y in zip(a, b) if x == 0 and y == 1))
        reg = int(sum(1 for x, y in zip(a, b) if x == 1 and y == 0))
        per.append(dict(scene=sc, n=len(ids), repairs=rep, regressions=reg,
                        delta_RR=float(rep - reg) / float(len(ids))))
    return dict(repairs_total=int(sum(x['repairs'] for x in per)),
                regressions_total=int(sum(x['regressions'] for x in per)),
                delta_RR_macro=float(np.mean([x['delta_RR'] for x in per])),
                per_scene=per)


def _path_from_meta(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _resolve_proposal_path(label, cli_path, meta_path, meta_digests):
    """Use digest-verified CLI path (cwd-relative) if supplied, else meta path."""
    meta_path = _path_from_meta(meta_path).resolve()
    if cli_path is None:
        return meta_path
    p = Path(cli_path).resolve()
    if p == meta_path:
        return p
    if sha256_file(p) != meta_digests.get(label):
        raise ValueError(f'CLI {label} path does not match selection-bound proposal digest')
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(MANIFEST), help='full GT manifest (loaded Phase-2 only)')
    ap.add_argument('--selection', required=True)
    ap.add_argument('--anchor', default=None)
    ap.add_argument('--d4', default=None)
    ap.add_argument('--sp-raw', default=None)
    ap.add_argument('--sp-filled', default=None)
    ap.add_argument('--sp-point', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--skip-oracle', action='store_true')
    a = ap.parse_args()

    # ---- Phase-1 artifact validation BEFORE any GT read ----
    sel_doc = json.load(open(a.selection))
    meta = sel_doc.get('meta') or {}
    if meta.get('complete') is not True or bool(meta.get('subset')) is not False:
        raise ValueError('selection is not a complete official 231-pair freeze')
    if int(meta.get('n_manifest', -1)) != N_EXPECTED or int(meta.get('n', -1)) != N_EXPECTED:
        raise ValueError('selection n/n_manifest must be 231')
    sel_rows_raw = sel_doc.get('rows')
    if not isinstance(sel_rows_raw, list) or len(sel_rows_raw) != N_EXPECTED:
        raise ValueError('selection must contain 231 rows')
    sel_ids = [r.get('pair_id') for r in sel_rows_raw if isinstance(r, dict)]
    if len(sel_ids) != N_EXPECTED or len(set(sel_ids)) != N_EXPECTED:
        raise ValueError('selection duplicate/malformed pair ids')
    sel_ids_set = set(sel_ids)
    manifest_sha = meta.get('inference_manifest_sha256')
    if not isinstance(manifest_sha, str) or len(manifest_sha) != 64:
        raise ValueError('selection missing inference_manifest_sha256')
    inf_path = _path_from_meta(meta.get('manifest', ''))
    if not inf_path.is_file() or sha256_file(inf_path) != manifest_sha:
        raise ValueError('inference manifest digest mismatch at Phase-2')
    pfiles = meta.get('proposal_files') or {}
    pdigests = meta.get('proposal_file_sha256') or {}
    if not isinstance(pfiles, dict) or not isinstance(pdigests, dict) or not pfiles:
        raise ValueError('selection missing proposal file bindings')
    if set(pfiles) != set(pdigests):
        raise ValueError('selection proposal files/digests keys mismatch')
    use_paths = {
        'anchor': _resolve_proposal_path('anchor', a.anchor, pfiles['anchor'], pdigests),
        'd4': _resolve_proposal_path('d4', a.d4, pfiles['d4'], pdigests),
    }
    cli_sp = {'sp_raw': a.sp_raw, 'sp_filled': a.sp_filled, 'sp_point': a.sp_point}
    for label in ('sp_raw', 'sp_filled', 'sp_point'):
        if pfiles.get(label):
            use_paths[label] = _resolve_proposal_path(label, cli_sp[label], pfiles[label], pdigests)
    sp_paths = {k: (str(use_paths[k]) if k in use_paths else None)
                for k in ('sp_raw', 'sp_filled', 'sp_point')}
    bundle = load_proposal_bundle(use_paths['anchor'], use_paths['d4'],
                                  sp_paths, expected_ids=sel_ids_set,
                                  require_complete=True, manifest_sha=manifest_sha)
    if bundle['digests'] != pdigests:
        raise ValueError('proposal file digests do not match selection meta')
    for label in bundle['labels']:
        if set(bundle['maps'][label]) != sel_ids_set:
            raise ValueError(f'proposal {label} pair set differs from selection')
    rows_by_id, Ts_by_pid = validate_selection_binding(
        sel_doc, bundle, manifest_sha, require_complete=True, expected_ids=sel_ids_set)

    # ---- Phase-2 GT manifest load LAST ----
    gt_doc = json.load(open(a.manifest))
    if gt_doc.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('GT manifest inference_manifest_sha256 mismatch')
    man = load_gt_manifest(a.manifest)
    pair_ids = [r['pair_id'] for r in man]
    if set(pair_ids) != sel_ids_set or len(pair_ids) != N_EXPECTED:
        raise ValueError('GT manifest pair set differs from frozen selection')
    if target_inputs_sha256(man) != bundle['target_inputs_sha256']:
        raise ValueError('Phase-2 target inputs differ from frozen selection')
    rows_by_id_gt = {r['pair_id']: r for r in man}
    scene_map = {r['pair_id']: r['scene'] for r in man}

    # ---- evaluate fixed expected method list; missing entries stay invalid ----
    methods = {m: {pid: _invalid_metric() for pid in pair_ids} for m in EXPECTED_METHODS}
    for pid in pair_ids:
        sr = rows_by_id[pid]
        r = rows_by_id_gt[pid]
        T_gt = T_gt_c2i(r)
        Q = np.load(r['target_cloud']).astype(np.float64)
        smethods = sr.get('methods') or {}
        for mname in EXPECTED_METHODS:
            item = smethods.get(mname)
            if not isinstance(item, dict) or item.get('T') is None:
                continue
            try:
                T = np.asarray(item['T'], dtype=np.float64)
                if not valid_T(T):
                    continue
                met = eval_ours_pair(T, T_gt, Q)
                if _valid_metric(met):
                    methods[mname][pid] = met
            except Exception:
                continue
    summaries = {}
    for mname in EXPECTED_METHODS:
        s = _summarize(methods[mname], pair_ids, scene_map)
        s['paired_vs_default'] = _paired(methods['default'], methods[mname], scene_map, pair_ids)
        summaries[mname] = s

    oracle = {}
    if not a.skip_oracle:
        for set_name in ('current_bank14', 'bank_b14_rr4', 'pool_unique'):
            by_scene_rr = defaultdict(list)
            by_scene_rre5 = defaultdict(list); by_scene_rte = defaultdict(list)
            by_scene_both = defaultdict(list); min_rre_vals = []
            per_scene_denom = defaultdict(int)
            n_empty = 0
            for pid in pair_ids:
                sc = scene_map[pid]; per_scene_denom[sc] += 1
                r = rows_by_id_gt[pid]
                T_gt = T_gt_c2i(r); Q = np.load(r['target_cloud']).astype(np.float64)
                S = _S4(Q)
                Ts = np.asarray(Ts_by_pid[pid], float)
                ev = rows_by_id[pid]
                if set_name == 'current_bank14':
                    idx = ev['current_bank14']['retained_indices']
                elif set_name == 'bank_b14_rr4':
                    idx = ev['bank_b14_rr4']['retained_indices']
                else:
                    idx = ev['pool_unique_indices']
                if not idx:
                    n_empty += 1
                    by_scene_rr[sc].append(0); by_scene_rre5[sc].append(0)
                    by_scene_rte[sc].append(0); by_scene_both[sc].append(0)
                    continue
                m = _cand_metrics(Ts[idx], T_gt, S)
                by_scene_rr[sc].append(int(np.any(m['RR'] == 1)))
                by_scene_rre5[sc].append(int(np.any(m['RRE'] < 5.0)))
                by_scene_rte[sc].append(int(np.any(m['RTE'] < 0.1)))
                by_scene_both[sc].append(int(np.any((m['RRE'] < 5.0) & (m['RTE'] < 0.1))))
                min_rre_vals.append(float(np.min(m['RRE'])))

            def mac(d):
                return float(np.mean([float(np.mean(d[sc])) for sc in sorted(per_scene_denom)]))
            oracle[set_name] = dict(
                n_pairs=len(pair_ids), n_empty_bank=n_empty,
                per_scene_denominator={sc: int(per_scene_denom[sc]) for sc in sorted(per_scene_denom)},
                oracle_RR1_scene_macro=mac(by_scene_rr),
                oracle_RRE_lt5_scene_macro=mac(by_scene_rre5),
                oracle_RTE_lt01_scene_macro=mac(by_scene_rte),
                oracle_both5_scene_macro=mac(by_scene_both),
                mean_min_RRE_scene_macro=None,
                mean_min_RRE_over_nonempty=(float(np.mean(min_rre_vals)) if min_rre_vals else None),
                n_nonempty_bank=int(len(min_rre_vals)))
            # explicit per-scene mean min RRE over nonempty
            per_sc = defaultdict(list)
            for pid in pair_ids:
                sc = scene_map[pid]; ev = rows_by_id[pid]
                if set_name == 'current_bank14':
                    idx = ev['current_bank14']['retained_indices']
                elif set_name == 'bank_b14_rr4':
                    idx = ev['bank_b14_rr4']['retained_indices']
                else:
                    idx = ev['pool_unique_indices']
                if not idx:
                    continue
                r = rows_by_id_gt[pid]; T_gt = T_gt_c2i(r)
                Q = np.load(r['target_cloud']).astype(np.float64); S = _S4(Q)
                Ts = np.asarray(Ts_by_pid[pid], float)
                m = _cand_metrics(Ts[idx], T_gt, S)
                per_sc[sc].append(float(np.min(m['RRE'])))
            oracle[set_name]['mean_min_RRE_scene_macro'] = (
                float(np.mean([float(np.mean(per_sc[sc])) for sc in sorted(per_sc)])) if per_sc else None)
            oracle[set_name]['per_scene_min_RRE_mean'] = {
                sc: (float(np.mean(per_sc[sc])) if per_sc[sc] else None) for sc in sorted(per_scene_denom)}

    out = dict(dataset='rgbdv2',
               protocol='AGENTS v2; fixed manifest 231; pose-only IR/FMR=N/A; Phase-2 GT read after frozen selection binding',
               n=len(pair_ids), n_scenes=len(set(scene_map.values())),
               selection_file=a.selection,
               binding=dict(inference_manifest_sha256=manifest_sha,
                            proposal_file_sha256=bundle['digests'],
                            gt_manifest_inference_sha256=gt_doc.get('inference_manifest_sha256')),
               methods=summaries, oracle=oracle,
               note='GT read only in this Phase-2 evaluator; selections frozen in Phase-1; missing methods kept as invalid in denominator')
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(out, open(tmp, 'w'), indent=1, allow_nan=False); os.replace(tmp, outp)
    for mname in sorted(summaries):
        s = summaries[mname]
        def f(x): return 'NA' if x is None else ('%.4f' % x)
        print('%-34s RR %s RRE %s/%s RTE %s/%s bad %s/%d valid %d' % (
            mname, f(s['RR']), f(s['RRE_mean']), f(s['RRE_median']),
            f(s['RTE_mean']), f(s['RTE_median']), f(s['bad_pose_rate']),
            s['bad_pose_total'], s['n_valid_pairs']))
    if oracle:
        print('ORACLE', json.dumps(oracle, indent=1))
    print('saved', outp)


if __name__ == '__main__':
    main()
