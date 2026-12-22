"""Offline GT diagnostic: coverage of existing candidate pools vs FreeReg raw RR (7S)."""
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import load_manifest, paths, T_gt_s2t
from experiments.freereg_swapview.analyze_global_trajectory import _S4, _cand_metrics

_G = {}
def init():
    _G['man'] = load_manifest('7scenes')
    _G['anc'] = {r['pair_id']: r for r in json.load(open(ROOT/'output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json'))['records']}
    _G['d4'] = {r['pair_id']: r for r in json.load(open(ROOT/'output/freereg_swapview/tf_candidates_7s_full.json'))['rows']}
    _G['spr'] = {r['pair_id']: r for r in json.load(open(ROOT/'output/freereg_swapview/structural_full_7s_rep_dense_grid_raw.json'))['rows']}
    _G['spf'] = {r['pair_id']: r for r in json.load(open(ROOT/'output/freereg_swapview/structural_full_7s_rep_dense_grid_filled.json'))['rows']}
    _G['spp'] = {r['pair_id']: r for r in json.load(open(ROOT/'output/freereg_swapview/structural_full_7s_rep_point2500_raw.json'))['rows']}
    cmp = json.load(open(ROOT/'output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))
    _G['raw'] = {r['pair_id']: r['raw'] for r in cmp['pairs']}
    _G['ours'] = {r['pair_id']: r['ours'] for r in cmp['pairs']}

def one(pid):
    row = _G['man'][pid]; Q = np.load(paths('7scenes', row)['target_cloud']).astype(np.float64)
    T_c2i = np.linalg.inv(T_gt_s2t(row)); S = _S4(Q)
    a = np.asarray(_G['anc'][pid]['T'], float)[None]
    def Ts_of(src):
        return np.asarray([c['T'] for c in src[pid]['candidates']], float)
    d4 = Ts_of(_G['d4']); spr = Ts_of(_G['spr']); spf = Ts_of(_G['spf']); spp = Ts_of(_G['spp'])
    pools = {
        'A_SPraw': np.concatenate([a, spr], 0),
        'A_SPfilled': np.concatenate([a, spf], 0),
        'A_SPpoint': np.concatenate([a, spp], 0),
        'A_D4_SPraw': np.concatenate([a, d4, spr], 0),
        'A_all4': np.concatenate([a, d4, spr, spf, spp], 0),
    }
    out = dict(pair_id=pid, scene=row['scene'], raw_RR=int(_G['raw'][pid]['RR']),
               ours_RR=int(_G['ours'][pid]['RR']))
    for name, Ts in pools.items():
        m = _cand_metrics(Ts, T_c2i, S)
        out[name] = dict(
            oracle_RR1=int(m['RR'].max()) if len(Ts) else 0,
            oracle_RRE_lt5=int((m['RRE'] < 5).any()) if len(Ts) else 0,
            oracle_RTE_lt01=int((m['RTE'] < .1).any()) if len(Ts) else 0,
            oracle_both5=int(((m['RRE'] < 5) & (m['RTE'] < .1)).any()) if len(Ts) else 0,
            pool_n=int(len(Ts)),
            pool_n_unique=int(len(np.unique(np.round(Ts.reshape(len(Ts), -1), 8), axis=0))) if len(Ts) else 0,
        )
    # raw RR1 presence in pools
    for name, Ts in pools.items():
        m = _cand_metrics(Ts, T_c2i, S)
        out[name]['raw_RR_covered'] = int(bool(_G['raw'][pid]['RR'] == 1 and m['RR'].max() == 1))
    return out

def main():
    t0=time.time(); man=load_manifest('7scenes'); ids=list(man)
    with Pool(12, initializer=init) as pool:
        rows=list(pool.imap_unordered(one, ids, chunksize=8))
    rows.sort(key=lambda r: ids.index(r['pair_id']))
    out=dict(n=len(rows), raw_RR_scene_macro=float(np.mean([_scene_mean(rows,s,'raw_RR') for s in sorted(set(r['scene'] for r in rows))])),
             raw_RR_pooled=float(np.mean([r['raw_RR'] for r in rows])),
             pools={})
    scenes=sorted(set(r['scene'] for r in rows))
    for name in ['A_SPraw','A_SPfilled','A_SPpoint','A_D4_SPraw','A_all4']:
        d={}
        for key in ['oracle_RR1','oracle_RRE_lt5','oracle_RTE_lt01','oracle_both5','raw_RR_covered']:
            vals_scene=[]
            for s in scenes:
                sub=[r[name][key] for r in rows if r['scene']==s]
                vals_scene.append(float(np.mean(sub)))
            d[key+'_scene_macro']=float(np.mean(vals_scene))
            d[key+'_pooled']=float(np.mean([r[name][key] for r in rows]))
            d[key+'_count']=int(sum(r[name][key] for r in rows))
        d['raw_RR1_total']=int(sum(r['raw_RR'] for r in rows))
        d['raw_RR1_uncovered']=int(sum(1 for r in rows if r['raw_RR']==1 and r[name]['raw_RR_covered']==0))
        d['pool_n_mean']=float(np.mean([r[name]['pool_n'] for r in rows]))
        d['pool_n_unique_mean']=float(np.mean([r[name]['pool_n_unique'] for r in rows]))
        out['pools'][name]=d
    out['wall_sec']=time.time()-t0
    p=ROOT/'output/freereg_swapview/d1d_coverage_diag_7s.json'
    json.dump(dict(meta=out, rows=rows), open(p,'w'), indent=1)
    print(json.dumps(out, indent=1)); print('saved',p)

def _scene_mean(rows, scene, key):
    return float(np.mean([r[key] for r in rows if r['scene']==scene]))
if __name__=='__main__': main()
