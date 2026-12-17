"""Unified pose-level evaluation on FreeReg ScanNet overlap>=50% pairs.

All methods are scored on the exact same 2635 pairs with the exact same metric:
- GT pose: T_gt = inv(target_pose) @ source_pose (same files for all methods)
- RRE/RTE: FreeReg official utils.r_eval.compute_T_err
- RR: RRE < 20 deg and RTE < 0.5 m
- strict RR: RRE < 5 deg and RTE < 0.2 m
- all-pair means include every pair (failures count)
- success-pair means are over RR-successful pairs only
IR/IN/FMR are intentionally omitted from the cross-architecture table: they are
correspondence-set metrics, while our continuous architecture outputs pose only.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'output/freereg_coarsepose/thresholdfree'
MAN = ROOT / 'output/freereg_coarsepose/manifests/scannet_original_overlap50.json'


def summarize(rows):
    rres = np.array([r['rre'] for r in rows], float)
    rtes = np.array([r['rte'] for r in rows], float)
    rr = np.array([r['rr'] for r in rows], bool)
    strict = np.array([r['strict_rr'] for r in rows], bool)
    succ = rr
    return dict(
        n=len(rows), RR=float(rr.mean()), strict_RR=float(strict.mean()),
        RRE_mean=float(rres.mean()), RTE_mean=float(rtes.mean()),
        RRE_median=float(np.median(rres)), RTE_median=float(np.median(rtes)),
        success_mean_RRE=float(rres[succ].mean()) if succ.any() else None,
        success_mean_RTE=float(rtes[succ].mean()) if succ.any() else None,
        n_success=int(succ.sum()),
    )


def mk(rre, rte):
    rre = float(rre); rte = float(rte)
    return dict(rre=rre, rte=rte, rr=bool(rre < 20.0 and rte < 0.5),
                strict_rr=bool(rre < 5.0 and rte < 0.2))


def main():
    man = json.load(open(MAN))
    pairs = man['pairs']
    pids = [p['pair_id'] for p in pairs]
    key = {(p['scene'], str(p['src']), str(p['tgt'])): p['pair_id'] for p in pairs}
    by_pid = lambda r: key[(r['scene'], str(r['src']), str(r['tgt']))]

    methods = {}
    # identity
    idrows = []
    for p in pairs:
        Ps = np.loadtxt(p['source_pose']); Pt = np.loadtxt(p['target_pose'])
        Tg = np.linalg.inv(Pt) @ Ps
        from experiments.freereg_biedge.eval_protocol import pose_metrics
        pm = pose_metrics(Tg, np.eye(4), 20.0, 0.5)
        idrows.append(dict(pair_id=p['pair_id'], **mk(pm['rre'], pm['rte'])))
    methods['identity'] = idrows

    # FreeReg raw cached outputs
    raw = json.load(open(OUT / 'scannet_original_FREEREG_RAW_metrics.json'))['pairs']
    raw_by = {r['pair_id']: r for r in raw}
    methods['freereg_raw'] = [
        {'pair_id': pid, **mk(raw_by[pid]['rre'], raw_by[pid]['rte'])} for pid in pids
    ]

    # DA3 + prune + strict I2P, original FreeReg solver ("B" variant)
    braw = json.load(open(ROOT / 'output/matchanything/strict_orig_prune_scannet.json'))['rows']
    b_by = {}
    for r in braw:
        scene, src, tgt = r['pair']
        if (scene, src, tgt) in key:
            b_by[key[(scene, src, tgt)]] = r
    methods['freereg_da3_prune'] = [
        {'pair_id': pid, **mk(b_by[pid]['rre'], b_by[pid]['rte'])} for pid in pids
    ]

    # Ours TF_GLOBAL (Lite budget on original 2635 pairs)
    ours = json.load(open(OUT / 'scannet_original_TF_GLOBAL_LITE_metrics.json'))['pairs']
    our_by = {r['pair_id']: r for r in ours}
    methods['our_TF_GLOBAL'] = [
        {'pair_id': pid, **mk(our_by[pid]['rre'], our_by[pid]['rte'])} for pid in pids
    ]

    summary = {k: summarize(v) for k, v in methods.items()}
    out = dict(
        protocol=dict(dataset='scannet_original_overlap50', n=len(pairs),
                      overlap_source='data/scannet/<scene>/query/overlap.txt >= 0.5',
                      gt_pose='T_gt = inv(target_pose) @ source_pose',
                      pose_error='utils.r_eval.compute_T_err',
                      RR='RRE < 20 deg and RTE < 0.5 m',
                      strict_RR='RRE < 5 deg and RTE < 0.2 m',
                      all_pair_mean='all 2635 pairs (failures included)',
                      success_pair_mean='pairs passing RR'),
        summary=summary,
        pairs=methods,
    )
    json.dump(out, open(OUT / 'compare_scannet_original_overlap50_unified.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
