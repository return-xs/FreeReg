"""Diagnostic: continuous plane-anchor observability metrics on fixed 56 sample.

Computes D1-D3 plane-mixture continuous summaries on native source depth and cached
rendered target depth (no GT; no thresholds). Used only to relate swap-view score
discrimination to the user's hypothesis that failed pairs lack strong planar anchors.
"""
from __future__ import annotations
import json, os, sys, time, multiprocessing as mp, traceback
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_coarsepose import thresholdfree_features as TF
from experiments.freereg_swapview.swapview_common import load_manifest, paths, get_K

def one(args):
    pid, scene = args
    try:
        row=load_manifest('7scenes')[pid]; K=get_K('7scenes',row); pp=paths('7scenes',row)
        Ds=np.load(pp['source_da3']).astype(np.float32)
        Dt=np.load(pp['base']/'target_depth'/row['cloud_file'].replace('.npy','.depth.npy')).astype(np.float32)
        out={}
        for side,D in [('src',Ds),('tgt',Dt)]:
            feat=TF.local_features(D,K,stride=4)
            mix=TF.plane_mixture(feat)
            pi=np.asarray(mix['pi'],float)
            out[side]=dict(K=int(mix['K']), pi_max=float(pi.max()) if len(pi) else 0.0,
                           pi_entropy=float(-(pi*np.log(np.maximum(pi,1e-12))).sum()) if len(pi) else 0.0,
                           resp_entropy_mean=float(np.nanmean(mix['ent_map'])) if np.isfinite(mix['ent_map']).any() else None,
                           n_valid=int(feat['vc'].sum()))
        return dict(pair_id=pid,scene=scene,error=None,**out)
    except Exception:
        return dict(pair_id=pid,scene=scene,error=traceback.format_exc())

def main():
    recs=json.load(open(ROOT/'output/freereg_swapview/independent_pairs.json'))['pairs']
    tasks=[(r['pair_id'],r['scene']) for r in recs]
    t0=time.time(); rows=[]
    with mp.get_context('spawn').Pool(16) as pool:
        for out in pool.imap_unordered(one,tasks):
            rows.append(out); print(len(rows),'/',len(tasks),out.get('pair_id'),'err',out.get('error') is not None,flush=True)
    order={r['pair_id']:i for i,r in enumerate(recs)}; rows.sort(key=lambda r:order[r['pair_id']])
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='output/freereg_swapview/anchor_plane_stats.json'); a=ap.parse_args()
    outp=ROOT/a.out
    json.dump(dict(meta=dict(n=len(recs),note='continuous plane-mixture summaries on native cached depths; no GT'),rows=rows,wall_s=time.time()-t0),open(outp,'w'),indent=1)
    print('saved',outp,'wall',round(time.time()-t0,1),'errs',sum(r.get('error') is not None for r in rows))
if __name__=='__main__': main()
