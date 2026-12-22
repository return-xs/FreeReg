"""Phase-2 GT-only R0 diagnosis for RGBDScenesV2 test frozen selections.

Reads selection/inference artifacts first and verifies binding, then loads GT
manifest. Reports:
- failure attribution: generation_gap (raw full pool no RR=1) / dedup_gap
  (raw full has but pool_unique no) / retention_gap (pool_unique has but frozen
  B14 bank no) / selection_gap (B14 has but selected default wrong) / success;
- oracle coverage at raw_full / pool_unique / bank_b14 / bank_rr4 with fixed
  denominators and empty-bank counts;
- identity pose baseline (T=I, i.e. T_gt vs identity in protocol direction);
- channel ranking diagnostics: Spearman correlation with RR=1, pair AUC,
  channel top-1 RR within frozen banks, and mean channel-channel correlation.
GT read only here; never feeds inference/selection.
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_rgbdv2.rgbdv2_common import load_gt_manifest, T_gt_c2i, MANIFEST, N_EXPECTED
from experiments.freereg_rgbdv2.rgbdv2_binding import load_proposal_bundle, validate_selection_binding, EXPECTED_METHODS
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics
from experiments.freereg_rgbdv2.eval_rgbdv2 import _summarize
from experiments.freereg_rgbdv2.rgbdv2_provenance import target_inputs_sha256
from scipy.stats import spearmanr


def _path_from_meta(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _load_bound(a):
    sel_doc = json.load(open(a.selection))
    meta = sel_doc.get('meta') or {}
    if meta.get('complete') is not True or bool(meta.get('subset')) is not False:
        raise ValueError('selection is not complete official output')
    if int(meta.get('n_manifest', -1)) != N_EXPECTED or int(meta.get('n', -1)) != N_EXPECTED:
        raise ValueError('selection n/n_manifest must be 231')
    rows = sel_doc.get('rows')
    if not isinstance(rows, list) or len(rows) != N_EXPECTED:
        raise ValueError('selection must contain 231 rows')
    ids = [r.get('pair_id') for r in rows]
    if len(set(ids)) != N_EXPECTED:
        raise ValueError('duplicate selection pair ids')
    manifest_sha = meta.get('inference_manifest_sha256')
    inf_path = _path_from_meta(meta.get('manifest', ''))
    from experiments.freereg_rgbdv2.rgbdv2_common import sha256_file
    if not inf_path.is_file() or sha256_file(inf_path) != manifest_sha:
        raise ValueError('inference manifest digest mismatch')
    pfiles = meta.get('proposal_files') or {}
    pdigests = meta.get('proposal_file_sha256') or {}
    if set(pfiles) != set(pdigests):
        raise ValueError('proposal file/digest keys mismatch')
    sp_paths = {k: (str(_path_from_meta(pfiles[k])) if pfiles.get(k) else None)
                for k in ('sp_raw', 'sp_filled', 'sp_point')}
    bundle = load_proposal_bundle(_path_from_meta(pfiles['anchor']), _path_from_meta(pfiles['d4']),
                                  sp_paths, expected_ids=set(ids), require_complete=True,
                                  manifest_sha=manifest_sha)
    if bundle['digests'] != pdigests:
        raise ValueError('proposal digests mismatch selection meta')
    rows_by_id, Ts_by_pid = validate_selection_binding(sel_doc, bundle, manifest_sha,
                                                       require_complete=True, expected_ids=set(ids))
    # GT manifest only after binding checks
    gt_doc = json.load(open(a.manifest))
    if gt_doc.get('inference_manifest_sha256') != manifest_sha:
        raise ValueError('GT manifest digest binding mismatch')
    man = load_gt_manifest(a.manifest)
    if {r['pair_id'] for r in man} != set(ids):
        raise ValueError('GT manifest pair set mismatch')
    if target_inputs_sha256(man) != bundle['target_inputs_sha256']:
        raise ValueError('Phase-2 target inputs differ from frozen selection')
    return rows_by_id, Ts_by_pid, {r['pair_id']: r for r in man}, ids


def _oracle_for_indices(rows_by_id, Ts_by_pid, man_by_id, pair_ids, scene_map, idx_fn):
    rr = defaultdict(list); rre5 = defaultdict(list); rte01 = defaultdict(list); both = defaultdict(list)
    minrre = defaultdict(list); n_empty = 0
    for pid in pair_ids:
        sc = scene_map[pid]; idx = idx_fn(pid)
        if not idx:
            n_empty += 1
            rr[sc].append(0); rre5[sc].append(0); rte01[sc].append(0); both[sc].append(0)
            continue
        r = man_by_id[pid]; T_gt = T_gt_c2i(r); Q = np.load(r['target_cloud']).astype(np.float64)
        m = _cand_metrics(np.asarray(Ts_by_pid[pid], float)[idx], T_gt, _S4(Q))
        rr[sc].append(int(np.any(m['RR'] == 1)))
        rre5[sc].append(int(np.any(m['RRE'] < 5.0)))
        rte01[sc].append(int(np.any(m['RTE'] < 0.1)))
        both[sc].append(int(np.any((m['RRE'] < 5.0) & (m['RTE'] < 0.1))))
        minrre[sc].append(float(np.min(m['RRE'])))
    scenes = sorted(set(scene_map.values()))
    denom = {sc: sum(1 for p in pair_ids if scene_map[p] == sc) for sc in scenes}
    def mac(d):
        return float(np.mean([float(np.mean(d[sc])) for sc in scenes]))
    return dict(n_pairs=len(pair_ids), n_empty_bank=int(n_empty),
                per_scene_denominator={sc: int(denom[sc]) for sc in scenes},
                oracle_RR1_scene_macro=mac(rr),
                oracle_RRE_lt5_scene_macro=mac(rre5),
                oracle_RTE_lt01_scene_macro=mac(rte01),
                oracle_both5_scene_macro=mac(both),
                min_RRE_scene_macro=(float(np.mean([np.mean(minrre[sc]) for sc in scenes if minrre[sc]]))
                                     if any(minrre[sc] for sc in scenes) else None),
                per_scene_min_RRE_mean={sc: (float(np.mean(minrre[sc])) if minrre[sc] else None) for sc in scenes})


def _auc(binary, scores):
    y = np.asarray(binary, int); s = np.asarray(scores, float)
    pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney with ties handled
    order = np.argsort(np.r_[pos, neg], kind='mergesort')
    ranks = np.empty(len(order), float); ranks[order] = np.arange(1, len(order) + 1)
    # average ties
    vals = np.r_[pos, neg]
    uniq, inv = np.unique(vals, return_inverse=True)
    if len(uniq) < len(vals):
        for u_i in range(len(uniq)):
            mask = inv == u_i
            ranks[mask] = ranks[mask].mean()
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


CHANNELS = ('d5', 'rot', 'nn',
            'raw_normal_dot', 'raw_edge_cd', 'raw_support_edge', 'raw_support_depth', 'raw_support_normal',
            'fill_normal_dot', 'fill_edge_cd', 'fill_support_edge', 'fill_support_depth', 'fill_support_normal')


def _chan_vals(rec, name):
    c = rec['channels']
    if name == 'd5': return c['d5']
    if name == 'rot': return c['rot']
    if name == 'nn': return c['nn']
    if name.startswith('raw_'): return c['raw'][name[4:]]
    if name.startswith('fill_'): return c['fill'][name[5:]]
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(MANIFEST))
    ap.add_argument('--selection', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows_by_id, Ts_by_pid, man_by_id, pair_ids = _load_bound(a)
    scene_map = {p: man_by_id[p]['scene'] for p in pair_ids}

    counts = Counter(); per_scene = defaultdict(Counter)
    by_source_sel = Counter(); by_source_fail = Counter()
    identity = {}
    channel_rho = {c: [] for c in CHANNELS}
    channel_auc = {c: [] for c in CHANNELS}
    channel_top1 = {c: {sn: defaultdict(list) for sn in ('bank_b14', 'pool_unique')}
                    for c in CHANNELS}
    chan_corr = defaultdict(list)
    selected_rr = defaultdict(list)
    default_metrics = {}

    for pid in pair_ids:
        sc = scene_map[pid]
        ev = rows_by_id[pid]
        Ts = np.asarray(Ts_by_pid[pid], float)
        r = man_by_id[pid]
        T_gt = T_gt_c2i(r); Q = np.load(r['target_cloud']).astype(np.float64); S = _S4(Q)
        m = _cand_metrics(Ts, T_gt, S)
        rr_ok = m['RR'] == 1
        # identity baseline (T=I; evaluator inverts it to T_est=I)
        im = _cand_metrics(np.eye(4)[None], T_gt, S)
        identity[pid] = dict(RR=int(im['RR'][0]), RRE=float(im['RRE'][0]),
                             RTE=float(im['RTE'][0]), pose_valid=True,
                             bad_pose=bool(im['RRE'][0] >= 5.0 or im['RTE'][0] >= 0.1),
                             num_corr=None, IR=None, FMR=None)
        pool_idx = ev['pool_unique_indices']
        bank_idx = ev['current_bank14']['retained_indices']
        rr_idx = ev['bank_b14_rr4']['retained_indices']
        methods = ev.get('methods') or {}
        dm = methods.get('default')
        sel_idx = dm.get('pool_index') if isinstance(dm, dict) else None
        if isinstance(dm, dict) and dm.get('T') is not None and isinstance(sel_idx, int) and 0 <= sel_idx < len(Ts):
            from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
            try:
                dmet = eval_ours_pair(np.asarray(dm['T'], float), T_gt, Q)
                if not (dmet.get('pose_valid') and np.isfinite(float(dmet.get('RRE'))) and
                        np.isfinite(float(dmet.get('RTE')))):
                    dmet = dict(num_corr=None, IR=None, FMR=None, RR=0,
                                pose_valid=False, RRE=None, RTE=None, bad_pose=True)
            except Exception:
                dmet = dict(num_corr=None, IR=None, FMR=None, RR=0,
                            pose_valid=False, RRE=None, RTE=None, bad_pose=True)
        else:
            dmet = dict(num_corr=None, IR=None, FMR=None, RR=0,
                        pose_valid=False, RRE=None, RTE=None, bad_pose=True)
        default_metrics[pid] = dmet
        sel_ok = bool(dmet['pose_valid'] and int(dmet['RR']) == 1)
        has_raw = bool(np.any(rr_ok))
        has_pool = bool(np.any(rr_ok[pool_idx]))
        has_bank = bool(np.any(rr_ok[bank_idx]))
        if sel_ok:
            cls = 'success'
        elif not has_raw:
            cls = 'generation_gap'
        elif not has_pool:
            cls = 'dedup_gap'
        elif not has_bank:
            cls = 'retention_gap'
        else:
            cls = 'selection_gap'
        counts[cls] += 1; per_scene[sc][cls] += 1
        selected_rr[sc].append(int(sel_ok))
        src = dm.get('source') if isinstance(dm, dict) else None
        by_source_sel[str(src)] += 1
        if not sel_ok:
            by_source_fail[str(src)] += 1
        # channel diagnostics
        for c in CHANNELS:
            v = np.asarray(_chan_vals(ev, c), float)
            if len(v) != len(Ts) or not np.isfinite(v).all():
                raise ValueError(f'channel length/nonfinite mismatch {c} {pid}')
            if np.std(v) > 0 and np.any(rr_ok) and not np.all(rr_ok):
                rho = spearmanr(v, rr_ok.astype(float)).correlation
                if np.isfinite(rho): channel_rho[c].append(float(rho))
            auc = _auc(rr_ok.astype(int), v)
            if auc is not None: channel_auc[c].append(auc)
            # channel top-1 within frozen B14 and pool_unique
            for set_name, idxs in (('bank_b14', bank_idx), ('pool_unique', pool_idx)):
                if idxs:
                    j = idxs[int(np.argmax(v[idxs]))]
                    channel_top1[c][set_name][sc].append(int(rr_ok[j]))
                else:
                    channel_top1[c][set_name][sc].append(0)
        vals = {c: np.asarray(_chan_vals(ev, c), float) for c in CHANNELS}
        for i in range(len(CHANNELS)):
            for j in range(i + 1, len(CHANNELS)):
                a_, b_ = CHANNELS[i], CHANNELS[j]
                if np.std(vals[a_]) > 0 and np.std(vals[b_]) > 0:
                    cr = spearmanr(vals[a_], vals[b_]).correlation
                    if np.isfinite(cr):
                        chan_corr[(a_, b_)].append(float(cr))

    n_sc = len(per_scene)
    summary = {k: dict(total=int(v), scene_macro_rate=float(np.mean([
        per_scene[sc][k] / sum(per_scene[sc].values()) for sc in per_scene])))
        for k, v in counts.items()}
    oracle = {}
    oracle['raw_full'] = _oracle_for_indices(
        rows_by_id, Ts_by_pid, man_by_id, pair_ids, scene_map,
        lambda pid: list(range(len(Ts_by_pid[pid]))))
    oracle['pool_unique'] = _oracle_for_indices(
        rows_by_id, Ts_by_pid, man_by_id, pair_ids, scene_map,
        lambda pid: rows_by_id[pid]['pool_unique_indices'])
    oracle['bank_b14'] = _oracle_for_indices(
        rows_by_id, Ts_by_pid, man_by_id, pair_ids, scene_map,
        lambda pid: rows_by_id[pid]['current_bank14']['retained_indices'])
    oracle['bank_rr4'] = _oracle_for_indices(
        rows_by_id, Ts_by_pid, man_by_id, pair_ids, scene_map,
        lambda pid: rows_by_id[pid]['bank_b14_rr4']['retained_indices'])
    # default selected summary via eval summarizer
    default_summary = _summarize(default_metrics, pair_ids, scene_map)
    identity_summary = _summarize(identity, pair_ids, scene_map)

    channel_summary = {}
    scenes = sorted(set(scene_map.values()))
    for c in CHANNELS:
        top1 = {}
        for set_name in ('bank_b14', 'pool_unique'):
            d = channel_top1[c][set_name]
            top1[set_name] = float(np.mean([np.mean(d[sc]) if d[sc] else 0.0 for sc in scenes]))
        channel_summary[c] = dict(
            mean_spearman_with_RR1=(float(np.mean(channel_rho[c])) if channel_rho[c] else None),
            n_spearman_pairs=len(channel_rho[c]),
            mean_auc_RR1=(float(np.mean(channel_auc[c])) if channel_auc[c] else None),
            n_auc_pairs=len(channel_auc[c]),
            top1_RR_scene_macro=top1)
    corr_matrix = {}
    for (a_, b_), vals in chan_corr.items():
        corr_matrix[f'{a_}|{b_}'] = float(np.mean(vals)) if vals else None

    out = dict(dataset='rgbdv2', n=len(pair_ids), n_scenes=n_sc,
               failure_attribution=summary,
               per_scene={sc: dict(per_scene[sc]) for sc in sorted(per_scene)},
               oracle=oracle,
               default_selected=default_summary,
               identity=identity_summary,
               channel_diagnostics=channel_summary,
               channel_channel_mean_spearman=corr_matrix,
               selected_source_counts=dict(by_source_sel),
               selected_failure_source_counts=dict(by_source_fail),
               selection_file=a.selection,
               note='GT read only in offline diagnosis after selection binding; not used for inference/selection')
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_name(outp.name + '.tmp')
    json.dump(out, open(tmp, 'w'), indent=1, allow_nan=False); os.replace(tmp, outp)
    print(json.dumps({k: out[k] for k in ('failure_attribution', 'oracle', 'identity', 'selected_source_counts')}, indent=1, ensure_ascii=False))
    print('saved', outp)


if __name__ == '__main__':
    main()
