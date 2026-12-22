"""Raw-render plane-anchor stats (no cache fill) for fixed 56 sample, official env."""
from __future__ import annotations
import json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_coarsepose import thresholdfree_features as TF
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K, render_raw_depth

def one(args):
    pid, scene = args
    try:
        row=load_manifest('7scenes')[pid]; K=get_K('7scenes',row); pp=paths('7scenes',row)
        Ds=np.load(pp['source_da3']).astype(np.float32)
        Q=np.load(pp['target_cloud']).astype(np.float64); H,W=Ds.shape
        Dt_raw, supp, spacing = render_raw_depth(Q,K,H,W,radius=2)
        out=dict(pair_id=pid,scene=scene,error=None,raw_target_support=float(supp.mean()),spacing=float(spacing))
        for side,D in [('src',Ds),('tgt_raw',Dt_raw)]:
            feat=TF.local_features(D,K,stride=4); mix=TF.plane_mixture(feat)
            pi=np.asarray(mix['pi'],float)
            out[side]=dict(K=int(mix['K']),pi_max=float(pi.max()) if len(pi) else 0.0,
                           pi_entropy=float(-(pi*np.log(np.maximum(pi,1e-12))).sum()) if len(pi) else 0.0,
                           resp_entropy_mean=float(np.nanmean(mix['ent_map'])) if np.isfinite(mix['ent_map']).any() else None,
                           n_valid=int(feat['vc'].sum()))
        return out
    except Exception:
        return dict(pair_id=pid,scene=scene,error=traceback.format_exc())

def main():
    recs=json.load(open(ROOT/'output/freereg_swapview/independent_pairs.json'))['pairs']
    t0=time.time(); rows=[]
    with mp.get_context('spawn').Pool(16) as pool:
        for o in pool.imap_unordered(one,[(r['pair_id'],r['scene']) for r in recs]):
            rows.append(o)
    order={r['pair_id']:i for i,r in enumerate(recs)}; rows.sort(key=lambda r:order[r['pair_id']])
    outp=ROOT/'output/freereg_swapview/anchor_plane_stats_raw.json'
    json.dump(dict(meta=dict(n=len(recs),note='raw target render no fill, plane mixture stride4'),rows=rows,wall_s=time.time()-t0),open(outp,'w'),indent=1)
    print('saved',outp,'wall',round(time.time()-t0,1),'errs',sum(o.get('error') is not None for o in rows))
if __name__=='__main__': main()
