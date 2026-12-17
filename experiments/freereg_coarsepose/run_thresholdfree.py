"""Threshold-free D1-D5 experiment runner (no GT at inference)."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, json, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
import sys; sys.path.insert(0, str(ROOT))
from experiments.freereg_arch import data_io
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_coarsepose import (thresholdfree_features as TF,
    thresholdfree_match as TM, image_struct as IS, configs as CF)

def run_one(args):
    row, idx = args; t0=time.time(); pid=row['pair_id']
    try:
        assets = data_io.load_pair_assets(row, view_ns='coarse')
        scene, src_id, tgt_id = row['scene'], row['src'], row['tgt']
        src, _, _ = IS.build_image_cloud(assets, scene, src_id, CF.CONFIGS['CP_REGION']['image_cfg'])
        D, vt = DP.load_dense_depth(ROOT/'data/scannet'/scene/'query'/f'{tgt_id}.dense.depth.png')
        feat = TF.local_features(D, assets['Kt'])
        mix = TF.plane_mixture(feat, k_max=6)
        edge = TF.continuous_edge_field(feat, mix)
        tgt = TM.build_target_cloud_tf(feat, mix, edge)
        res = TM.match_tf(src, tgt, n_queries=700, top_k=20, n_hyp=1200, seed=0)
        corrs = res.get('matches', [])
        return dict(pair_id=pid, scene=scene, idx=int(idx), T=np.asarray(res['T']).tolist(),
                    matches=corrs, n_pairs=res.get('n_pairs', len(corrs)),
                    evidence=float(res.get('evidence', 0.0)),
                    posterior_entropy=float(res.get('posterior_entropy', 0.0)),
                    K=int(mix['K']), n_src=len(src['P']), n_tgt=len(tgt['P']),
                    time_s=float(time.time()-t0), error=None)
    except Exception as e:
        import traceback
        return dict(pair_id=pid, scene=row.get('scene'), idx=int(idx), T=None, matches=[],
                    error=traceback.format_exc(), time_s=float(time.time()-t0))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--split',default='dev24'); ap.add_argument('--jobs',type=int,default=8); ap.add_argument('--indices',default=None); ap.add_argument('--out',default=None)
    a=ap.parse_args(); manifest=json.load(open(ROOT/f'output/freereg_arch/manifests/scannet_{a.split}.json'))
    pairs=manifest['pairs']; idxs=[int(x) for x in a.indices.split(',')] if a.indices else list(range(len(pairs)))
    jobs=[(pairs[i], i) for i in idxs]
    t0=time.time(); out=ROOT/f'output/freereg_coarsepose/thresholdfree/{a.split}.json'
    if a.out: out=Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx=mp.get_context('spawn'); recs={}
    with ctx.Pool(a.jobs, maxtasksperchild=1) as pool:
        for rec in pool.imap_unordered(run_one, jobs):
            recs[rec['pair_id']]=rec; print(rec['pair_id'],'err',rec.get('error') is not None,'K',rec.get('K'),'n',rec.get('n_pairs'),'t',round(rec['time_s'],2),flush=True)
    sealed=dict(dataset='scannet',split=a.split,config='TF',n_pairs=len(pairs),n_jobs=len(idxs),complete=len(recs)==len(idxs),wall_s=time.time()-t0,records=[recs[p['pair_id']] for p in pairs if p['pair_id'] in recs])
    json.dump(sealed,open(out,'w')); print('saved',out)
if __name__=='__main__': main()
