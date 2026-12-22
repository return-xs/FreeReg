"""Prepare 7Scenes val subset300 data for TF_GLOBAL optimization experiments."""
from __future__ import annotations
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.continuous_global import build_structural_cloud

MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json'
BASE = ROOT / 'output/freereg_coarsepose/tfopt_dev'
K = np.array([[585.0,0,320.0],[0,585.0,240.0],[0,0,1.0]])
H,W = 480,640
OFFS=[(dy,dx) for dy in range(-2,3) for dx in range(-2,3) if dy*dy+dx*dx<=4]

def da3_jobs():
    man=json.load(open(MAN)); seen={}
    for p in man['pairs']:
        if p['image_file'] in seen: continue
        seen[p['image_file']]=dict(rgb=p['source_rgb'],intrinsics=K.tolist(),
            out=str(BASE/'da3'/p['image_file'].replace('.png','.npy')))
    out=BASE/'da3_jobs.json'; out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(list(seen.values()),indent=1))
    print('da3 jobs',len(seen),out)

def render_cloud(C, K):
    C=np.asarray(C,float); ok=np.isfinite(C).all(1)&(C[:,2]>0.01)&(C[:,2]<15.0); C=C[ok]; z=C[:,2]
    u=np.round(K[0,0]*C[:,0]/z+K[0,2]).astype(np.int32); v=np.round(K[1,1]*C[:,1]/z+K[1,2]).astype(np.int32)
    zbuf=np.full((H,W),np.inf,float)
    for dy,dx in OFFS:
        vv=v+dy; uu=u+dx; m=(vv>=0)&(vv<H)&(uu>=0)&(uu<W)
        np.minimum.at(zbuf,(vv[m],uu[m]),z[m])
    valid=np.isfinite(zbuf)
    if not valid.any(): raise ValueError('no point')
    inds=ndi.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    return zbuf[tuple(inds)].astype(np.float32)

def _render(rel_src):
    rel, src = rel_src
    out=BASE/'target_depth'/rel.replace('.npy','.depth.npy')
    if out.is_file(): return rel,'skip'
    out.parent.mkdir(parents=True,exist_ok=True)
    D=render_cloud(np.load(src),K); np.save(out,D)
    return rel,'ok'

def _struct(task):
    side, rel, dp, op = task
    if op.is_file(): return side,rel,'skip'
    if not Path(dp).is_file(): return side,rel,'missing'
    D=np.load(dp).astype(np.float32)
    P,NP,wP,tr=build_structural_cloud(D,K,stride=4,maxpts=2500,seed=1)
    op.parent.mkdir(parents=True,exist_ok=True)
    np.savez(op,P=P.astype(np.float32),NP=NP.astype(np.float32),wP=wP.astype(np.float32),tr=tr.astype(np.float32))
    return side,rel,len(P)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['da3jobs','render','structural'],required=True); ap.add_argument('--jobs',type=int,default=8); a=ap.parse_args()
    if a.stage=='da3jobs': da3_jobs(); return
    man=json.load(open(MAN)); clouds={p['cloud_file']:p['target_cloud'] for p in man['pairs']}
    if a.stage=='render':
        t0=time.time(); done=0
        with mp.get_context('spawn').Pool(a.jobs) as pool:
            for rel,st in pool.imap_unordered(_render,sorted(clouds.items())):
                done+=1
                if done%50==0 or done==len(clouds): print('render',done,len(clouds),rel,st,f'{time.time()-t0:.1f}s',flush=True)
        return
    imgs={p['image_file'] for p in man['pairs']}; tasks=[]
    for rel in sorted(imgs):
        tasks.append(('src',rel,str(BASE/'da3'/rel.replace('.png','.npy')),BASE/'structural_cache/src'/rel.replace('.png','.npz')))
    for rel in sorted(clouds):
        tasks.append(('tgt',rel,str(BASE/'target_depth'/rel.replace('.npy','.depth.npy')),BASE/'structural_cache/tgt'/rel.replace('.npy','.npz')))
    t0=time.time(); done=0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for side,rel,n in pool.imap_unordered(_struct,tasks):
            done+=1
            if done%50==0 or done==len(tasks): print('struct',done,len(tasks),side,rel,n,f'{time.time()-t0:.1f}s',flush=True)
if __name__=='__main__': main()
