"""Dev56 validation: TF-Global D3-cache Structural-prior v3 vs old raw-field v2."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, T_gt_s2t
from experiments.freereg_swapview.eval_rre_cluster_selection import rotation_cluster_scores
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_ours_pair
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _batch_metrics, _cand_metrics

def summarize(ids, scenes, metrics):
    rows = []
    for pid in ids:
        m = metrics[pid]
        ok = bool(m.get('pose_valid')) and m.get('RRE') is not None
        rows.append(dict(scene=scenes[pid], RR=int(m.get('RR', 0)), bad=bool(m.get('bad_pose', True)),
                         valid=ok, RRE=float(m['RRE']) if ok else None,
                         RTE=float(m['RTE']) if ok else None))
    scs = sorted(set(scenes[p] for p in ids))
    def macro(fn):
        return float(np.mean([np.mean([fn(r) for r in rows if r['scene'] == sc]) for sc in scs]))
    def cont(k, f):
        per = [f([r[k] for r in rows if r['scene'] == sc and r[k] is not None])
               for sc in scs if any(r[k] is not None for r in rows if r['scene'] == sc)]
        return float(np.mean(per)) if per else None
    return dict(n=len(ids), n_valid=int(sum(r['valid'] for r in rows)),
                RR_macro=macro(lambda r: r['RR']), bad_total=int(sum(r['bad'] for r in rows)),
                RRE_mean_macro=cont('RRE', np.mean), RRE_med_macro=cont('RRE', np.median),
                RTE_mean_macro=cont('RTE', np.mean), RTE_med_macro=cont('RTE', np.median),
                RRE_lt5_count=int(sum(1 for r in rows if r['RRE'] is not None and r['RRE'] < 5)),
                RRE_lt10_count=int(sum(1 for r in rows if r['RRE'] is not None and r['RRE'] < 10)),
                RRE_lt5_macro=macro(lambda r: int(r['RRE'] is not None and r['RRE'] < 5)),
                RRE_lt10_macro=macro(lambda r: int(r['RRE'] is not None and r['RRE'] < 10)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-file', required=True)
    ap.add_argument('--d4-candidates', required=True)
    ap.add_argument('--struct-old', required=True)
    ap.add_argument('--struct-new', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    man = load_manifest('7scenes'); ids = [r['pair_id'] for r in json.load(open(ROOT / a.pairs_file))['pairs']]
    scenes = {p: man[p]['scene'] for p in ids}
    d4 = {r['pair_id']: r for r in json.load(open(ROOT / a.d4_candidates))['rows']}
    so = {r['pair_id']: r for r in json.load(open(ROOT / a.struct_old))['rows']}
    sn = {r['pair_id']: r for r in json.load(open(ROOT / a.struct_new))['rows']}
    res = {k: {} for k in ['old_cluster10', 'new_cluster10']}
    oracle = {k: {} for k in ['old_pool', 'new_pool']}
    rows = []
    for pid in ids:
        row = man[pid]; Q = np.load(paths('7scenes', row)['target_cloud']).astype(float)
        Tgt = T_gt_s2t(row); Tgtc = np.linalg.inv(Tgt); S = _S4(Q)
        out = dict(pair_id=pid, scene=row['scene'])
        for tag, stm in [('old', so), ('new', sn)]:
            d4T = [np.asarray(c['T'], float) for c in d4[pid]['candidates']]
            stT = [np.asarray(c['T'], float) for c in stm[pid]['candidates']]
            assert len(d4T) == 13 and len(stT) == 13
            Ts = d4T + stT
            score, _ang = rotation_cluster_scores(Ts, 10.0)
            bi = int(np.argmax(score))
            m = eval_ours_pair(Ts[bi], Tgtc, Q)
            res[f'{tag}_cluster10'][pid] = m
            out[f'{tag}_RRE'] = m['RRE']; out[f'{tag}_RR'] = m['RR']; out[f'{tag}_bad'] = m['bad_pose']
            out[f'{tag}_src'] = 'd4' if bi < 13 else 'struct'; out[f'{tag}_idx'] = bi
            cm = _cand_metrics(np.asarray(Ts, float), Tgtc, S)
            oracle[f'{tag}_pool'][pid] = dict(min_RRE=float(cm['RRE'].min()),
                                              has_lt5=bool((cm['RRE'] < 5).any()),
                                              has_lt10=bool((cm['RRE'] < 10).any()))
        rows.append(out)
    summary = {k: summarize(ids, scenes, res[k]) for k in res}
    oracle_sum = {}
    for k, vals in oracle.items():
        oracle_sum[k] = dict(mean_min_RRE=float(np.mean([v['min_RRE'] for v in vals.values()])),
                             n_lt5=int(sum(v['has_lt5'] for v in vals.values())),
                             n_lt10=int(sum(v['has_lt10'] for v in vals.values())))
    json.dump(dict(meta=dict(pairs_file=a.pairs_file, d4=a.d4_candidates,
                             struct_old=a.struct_old, struct_new=a.struct_new,
                             note='dev56 validation old raw-field v2 vs TF-Global D3-cache v3; GT offline only'),
                   summary=summary, oracle=oracle_sum, rows=rows),
              open(ROOT / a.out, 'w'), indent=1)
    print(json.dumps(dict(summary=summary, oracle=oracle_sum), indent=1))

if __name__ == '__main__':
    main()
