"""Summarize pre-registered independent SwapView validation (official return-freereg env)."""
from __future__ import annotations
import json, sys, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))

def scene_perm_test(scenes, gaps, wins):
    """Sign-flip GT/ours within each scene (whole-scene exchange), 2^S permutations."""
    us=np.unique(scenes); S=len(us)
    macro_g=[]; macro_w=[]
    for signs in itertools.product([1,-1], repeat=S):
        gs=[]; ws=[]
        for sc,sg in zip(us,signs):
            idx=scenes==sc
            # swapping GT/ours flips gap and win indicator
            gs.append(float(np.mean(sg*gaps[idx])))
            w=(sg*gaps[idx])>0
            ws.append(float(np.mean(w)))
        macro_g.append(np.mean(gs)); macro_w.append(np.mean(ws))
    macro_g=np.array(macro_g); macro_w=np.array(macro_w)
    obs_g=float(np.mean([np.mean(gaps[scenes==sc]) for sc in us]))
    obs_w=float(np.mean([np.mean(gaps[scenes==sc]>0) for sc in us]))
    p_g=float(np.mean(np.abs(macro_g)>=abs(obs_g)-1e-12))
    p_w=float(np.mean(macro_w>=obs_w-1e-12))
    return dict(scene_macro_gap=obs_g, scene_macro_win=obs_w,
                perm_p_two_sided_gap=p_g, perm_p_one_sided_win=p_w)


def main():
    meta_rows=json.load(open(ROOT/'output/freereg_swapview/independent_pairs.json'))
    pairmeta={r['pair_id']:r for r in meta_rows['pairs']}
    manifest={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))['pairs']}
    data_ret=json.load(open(ROOT/'output/freereg_swapview/independent_scores_return_freereg.json'))
    rows=[r for r in data_ret['rows'] if not r.get('error')]
    cmp={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    scenes=np.array([r['scene'] for r in rows]); pids=[r['pair_id'] for r in rows]
    sg='2.0'
    def gaps_for(k):
        return np.array([r['poses']['GT']['scores'][sg][k]-r['poses']['ours']['scores'][sg][k] for r in rows])
    keys=['source','sym','target','support','source_support','target_support',
          'shuffle','source_shuffle','target_shuffle','shift','source_shift','target_shift',
          'support_preserving_shuffle','source_support_preserving_shuffle','target_support_preserving_shuffle']
    out={}
    for k in keys:
        g=gaps_for(k); wins=(g>0); n=len(g)
        bt=stats.binomtest(int(wins.sum()),n,0.5,alternative='two-sided')
        wx=stats.wilcoxon(g) if np.any(g!=0) else None
        out[k]=dict(win=int(wins.sum()),n=n,win_rate=float(wins.mean()),
                    mean_gap=float(g.mean()),median_gap=float(np.median(g)),
                    binom_p_two_sided=float(bt.pvalue),
                    wilcoxon_p_two_sided=float(wx.pvalue) if wx is not None else None,
                    **scene_perm_test(scenes,g,wins))
    per_scene={}
    for sc in sorted(set(scenes)):
        idx=scenes==sc; g=gaps_for('source')[idx]
        per_scene[str(sc)]=dict(n=int(idx.sum()),win=int((g>0).sum()),win_rate=float(np.mean(g>0)),
                                mean_gap=float(g.mean()),median_gap=float(np.median(g)))
    rr=np.array([int(cmp[p]['ours']['RR']) for p in pids])
    strat={}
    for val in (0,1):
        idx=rr==val; g=gaps_for('source')[idx]
        strat[str(val)]=dict(n=int(idx.sum()),win=int((g>0).sum()),win_rate=float(np.mean(g>0)),
                             mean_gap=float(g.mean()),median_gap=float(np.median(g)))
    # score gap correlations
    errs={}
    for nm,f in [('RRE','RRE'),('RTE','RTE'),('rmse','rmse')]:
        vv=np.array([cmp[p]['ours'].get(f,np.nan) for p in pids],float)
        ok=np.isfinite(vv); rho,p=stats.spearmanr(gaps_for('source')[ok],vv[ok])
        errs[nm]=dict(spearman=float(rho),p=float(p),n=int(ok.sum()))
    # sigma summary source
    sigsum={}
    for sgi in data_ret['meta']['sigmas']:
        k=str(sgi)
        g=np.array([r['poses']['GT']['scores'][k]['source']-r['poses']['ours']['scores'][k]['source'] for r in rows])
        sigsum[k]=dict(win=int((g>0).sum()),n=len(g),mean_gap=float(g.mean()),
                       binom_p=float(stats.binomtest(int((g>0).sum()),len(g),0.5).pvalue),
                       wilcoxon_p=float(stats.wilcoxon(g).pvalue))
    # unique frame stats and dev overlap
    sources=[manifest[p]['image_file'] for p in pids]
    targets=[manifest[p]['cloud_file'] for p in pids]
    # reconstruct excluded dev ids/sources/targets from known files
    named={'pair_c91d4984432b707a10e2ba56','pair_55d58e2b3d7148e951dbb0a9','pair_698034788292ca6efe14467b','pair_be727188231b449cb025af91','pair_cf3b829139d15150eaf92128','pair_0b88beee9b95a9b70944da30'}
    ex=set(named)
    for fn in ['output/freereg_dualpose/p2b_roma_tf_fixed.json','output/freereg_dualpose/p3_roma_edge_pilot.json','output/freereg_dualpose/p4_integration_pilot.json']:
        for r in json.load(open(ROOT/fn)):
            if isinstance(r,dict) and 'pair_id' in r: ex.add(r['pair_id'])
    for x in json.load(open(ROOT/'output/freereg_dualpose/p5_pairs90.json'))['pairs']:
        if x['dataset']=='7scenes': ex.add(x['pair_id'])
    ex_src={manifest[i]['image_file'] for i in ex if i in manifest}
    ex_tgt={manifest[i]['cloud_file'] for i in ex if i in manifest}
    sample=dict(n_pairs=len(pids),unique_source=len(set(sources)),unique_target=len(set(targets)),
                shared_source_with_excluded=len(set(sources)&ex_src),
                shared_target_with_excluded=len(set(targets)&ex_tgt),
                cross_role_frames=len(set(sources)&set(targets)),
                excluded_pairs=len(ex),excluded_unique_sources=len(ex_src),excluded_unique_targets=len(ex_tgt))
    # env comparison
    env={}
    for name in ['independent_scores.json','independent_scores_return_freereg.json']:
        dd=json.load(open(ROOT/'output/freereg_swapview'/name)); rr2=[r for r in dd['rows'] if not r.get('error')]
        g=np.array([r['poses']['GT']['scores']['2.0']['source']-r['poses']['ours']['scores']['2.0']['source'] for r in rr2])
        env[name]=dict(win=int((g>0).sum()),n=len(g),mean_gap=float(g.mean()),
                       env=dd['meta'].get('env',{}))
    summary=dict(meta=dict(sg=sg,env=data_ret['meta'].get('env')),
                 tests=out,per_scene=per_scene,by_ours_rr=strat,error_corr=errs,
                 sigma_source=sigsum,sample=sample,env_compare=env)
    outp=ROOT/'output/freereg_swapview/independent_validation_summary.json'
    json.dump(summary,open(outp,'w'),indent=1)
    print(json.dumps({k:summary[k] for k in ['sample','env_compare','sigma_source','by_ours_rr','error_corr']},indent=1)[:5000])
    print('\nselected tests:')
    for k in ['source','sym','target','support','source_support','target_support','shuffle','source_shuffle','target_shuffle','shift','source_shift','target_shift','support_preserving_shuffle','source_support_preserving_shuffle','target_support_preserving_shuffle']:
        v=out[k]; print(f"{k:38s} win {v['win']:2d}/{v['n']} ({v['win_rate']:.3f}) mean {v['mean_gap']:+.4f} binom_p {v['binom_p_two_sided']:.4g} perm_gap_p {v['perm_p_two_sided_gap']:.4g} perm_win_p(1s) {v['perm_p_one_sided_win']:.4g}")
    print('scenes',per_scene)
    print('saved',outp)
if __name__=='__main__': main()
