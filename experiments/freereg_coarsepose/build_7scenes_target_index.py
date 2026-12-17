"""Save pre-fill target splat support mask and winning original cloud point index
for 7Scenes target clouds (same z-buffer radius=2 as render_7scenes_target_depth)."""
from __future__ import annotations
import json, argparse, time, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
BASE = ROOT / 'output/freereg_coarsepose/7scenes'
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
K = np.array([[585.0,0,320.0],[0,585.0,240.0],[0,0,1.0]])
H,W = 480,640
OFFS = [(dy,dx) for dy in range(-2,3) for dx in range(-2,3) if dy*dy+dx*dx<=4]

def one(task):
    rel, cloud_path, out = task
    if out.is_file(): return rel,'skip'
    C = np.load(cloud_path).astype(np.float64)
    ok = np.isfinite(C).all(1) & (C[:,2]>0.01) & (C[:,2]<15.0)
    C = C[ok]; z = C[:,2]
    u = np.round(K[0,0]*C[:,0]/z + K[0,2]).astype(np.int32)
    v = np.round(K[1,1]*C[:,1]/z + K[1,2]).astype(np.int32)
    pixs=[]; zs=[]; ids=[]
    for dy,dx in OFFS:
        vv=v+dy; uu=u+dx
        m=(vv>=0)&(vv<H)&(uu>=0)&(uu<W)
        pixs.append(vv[m]*W+uu[m]); zs.append(z[m]); ids.append(np.nonzero(m)[0])
    pix=np.concatenate(pixs); zz=np.concatenate(zs); ii=np.concatenate(ids)
    order=np.lexsort((zz,pix))
    ps=pix[order]; zsr=zz[order]; isr=ii[order]
    first=np.r_[True, ps[1:]!=ps[:-1]]
    idx=np.full(H*W,-1,np.int32); zbuf=np.full(H*W, np.inf, np.float32)
    idx[ps[first]]=isr[first].astype(np.int32); zbuf[ps[first]]=zsr[first].astype(np.float32)
    idx=idx.reshape(H,W); zbuf=zbuf.reshape(H,W)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, idx=idx, zbuf=zbuf)
    return rel, int((idx>=0).sum())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--jobs',type=int,default=8); a=ap.parse_args()
    man=json.load(open(MAN)); clouds={}
    for p in man['pairs']:
        clouds[p['cloud_file']]=p['target_cloud']
    tasks=[]
    for rel,src in sorted(clouds.items()):
        tasks.append((rel, src, BASE/'target_index'/rel.replace('.npy','.npz')))
    t0=time.time(); done=0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for rel,n in pool.imap_unordered(one,tasks):
            done+=1
            if done%50==0 or done==len(tasks):
                print(done,len(tasks),rel,n,f'{time.time()-t0:.1f}s',flush=True)
    print('DONE',len(tasks),f'{time.time()-t0:.1f}s')
if __name__=='__main__': main()
