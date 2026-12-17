"""SNAP point-prompt fallback: use dense depth plane-label interior centers as point prompts."""
import sys, time, types, importlib, json
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
SNAP_DIR=Path('/home/data/return/paper_exam/SNAP'); ROOT=Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0,str(SNAP_DIR)); sys.path.insert(0,str(ROOT))
pkg=types.ModuleType('snapds'); pkg.__path__=[str(SNAP_DIR/'datasets')]; sys.modules['snapds']=pkg
from snapds.demo import DemoDatset
from src.snap import SNAP as SnapModel
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_biedge import edge_depth_v2 as E
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
def to_dev(o,d):
    if isinstance(o,torch.Tensor): return o.to(d)
    if isinstance(o,dict): return {k:to_dev(v,d) for k,v in o.items()}
    if isinstance(o,list): return [to_dev(v,d) for v in o]
    return o
def main():
    out=Path(ROOT/'output/freereg_biedge/snap_planeseed_pair1'); out.mkdir(parents=True,exist_ok=True)
    e,scene,src,tgt,Ds,Dt,Ls,Lt,rgb=M.load_pair(1); Ks,Kt=load_camera_intrinsics(scene,src,tgt,rgb.shape,Dt.shape)
    raw=np.array(Image.open(ROOT/'data/scannet/scene0578_01/query/10.depth.png')).astype(np.float32)/1000
    H,W=Dt.shape; ys,xs=np.nonzero(Dt>0); z=Dt[ys,xs]
    X=np.stack([(xs-Kt[0,2])/Kt[0,0]*z,(ys-Kt[1,2])/Kt[1,1]*z,z],1).astype(np.float32)
    Nrm,_,_,_=E.moment_normals_valid(Dt,Dt>0,Kt,25); normals=Nrm[ys,xs].astype(np.float32)
    shift=np.array([(X[:,0].min()+X[:,0].max())/2,(X[:,1].min()+X[:,1].max())/2,X[:,2].min()],np.float32)
    # plane labels/planes
    Tp=M.fit_planes_labels(Lt,Dt,Kt,14); Ltm=np.full_like(Lt,-1)
    for pi,p in enumerate(Tp):
        for lab in p['labels']: Ltm[Lt==lab]=pi
    # seed per plane: pixel farthest from label boundary
    seeds=[]; seed_meta=[]
    for pi in range(len(Tp)):
        m=Ltm==pi
        if m.sum()<200: continue
        dist=ndi.distance_transform_edt(m)
        yx=np.unravel_index(np.argmax(dist),dist.shape); y0,x0=int(yx[0]),int(yx[1])
        if Dt[y0,x0]<=0: continue
        zz=Dt[y0,x0]
        pt=np.array([(x0-Kt[0,2])/Kt[0,0]*zz,(y0-Kt[1,2])/Kt[1,1]*zz,zz],np.float32)-shift
        seeds.append(pt); seed_meta.append(dict(plane=pi,pix=(x0,y0),dist=float(dist[y0,x0]),area=int(m.sum())))
    print('plane seeds',len(seeds),seed_meta)
    ds=DemoDatset(domain='Indoor',grid_size=0.02); data=ds.process_data(X,normal=normals)
    dev='cuda:0'; t0=time.time()
    model=SnapModel(num_points=1,num_merge_blocks=1,use_pdnorm=True,return_mid_points=True).to(dev)
    ck=torch.load(SNAP_DIR/'SNAP_C.pth',map_location='cpu'); model.load_state_dict(ck['model'],strict=False); model.eval()
    data=to_dev(data,dev)
    with torch.no_grad(): data=model.run_input_encoder(data); pf,mf=model.run_backbone(data)
    t_bb=time.time()-t0; masks=[]; scores=[]
    t1=time.time()
    for k,pt in enumerate(seeds):
        dd=data.copy(); dd['point']=torch.from_numpy(pt[None,None,:]).float().to(dev); dd['point_offset']=[1]
        with torch.no_grad(): logits,text_out,iou,_,_,_,_=model.run_mask_decoder(pf,dd)
        m=logits[0].sigmoid().squeeze().cpu().numpy()>0.5
        masks.append(m); scores.append(float(iou[0].reshape(-1)[0].cpu().numpy()))
    t_seg=time.time()-t1
    masks=np.stack(masks); scores=np.array(scores)
    print('backbone %.2fs seg %.2fs'%(t_bb,t_seg),'areas',masks.sum(1).tolist(),'scores',np.round(scores,2).tolist())
    # map grid to pixels & raw validation
    _dd,_ii=cKDTree(X).query(pf['coord'].cpu().numpy()+shift,k=1); py=ys[_ii]; px=xs[_ii]
    ry,rx=np.nonzero(raw>0); rz=raw[ry,rx]
    R=np.stack([(rx-Kt[0,2])/Kt[0,0]*rz,(ry-Kt[1,2])/Kt[1,1]*rz,rz],1).astype(np.float32); rtree=cKDTree(R)
    jump=(np.abs(ndi.sobel(Dt,axis=1))+np.abs(ndi.sobel(Dt,axis=0)))>0.08
    tree2=cKDTree(np.stack([px,py],1).astype(float)); ay,ax=np.nonzero(Dt>0); dd2,nn=tree2.query(np.stack([ax,ay],1).astype(float),k=1)
    recs=[]
    for k in range(len(masks)):
        mk=masks[k][nn]&(dd2<=3.0); img=np.zeros((H,W),bool); img[ay[mk],ax[mk]]=True
        img=ndi.binary_closing(img,iterations=2); img=ndi.binary_fill_holes(img)
        clab,ncomp=ndi.label(img,np.ones((3,3))); sizes=ndi.sum(img,clab,range(1,ncomp+1)) if ncomp else np.array([0])
        largest=float(sizes.max()/max(img.sum(),1)) if img.sum() else 0
        bd=img&~ndi.binary_erosion(img,iterations=1); by,bx=np.nonzero(bd)
        B=np.stack([(bx-Kt[0,2])/Kt[0,0]*Dt[by,bx],(by-Kt[1,2])/Kt[1,1]*Dt[by,bx],Dt[by,bx]],1).astype(np.float32)
        d,_=rtree.query(B,k=1)
        rec=dict(k=k,plane=seed_meta[k]['plane'],iou=float(scores[k]),pix=int(img.sum()),ncomp=int(ncomp),
                 largest=round(largest,2),jump_bd=round(float(jump[by,bx].mean()) if len(by) else 0,2),
                 raw_bd=round(float((d<=0.05).mean()) if len(d) else 0,2))
        rec['stable']=bool(rec['pix']>=500 and rec['ncomp']<=4 and rec['largest']>=0.85 and rec['jump_bd']>=0.15 and rec['raw_bd']>=0.5)
        recs.append(rec); print(rec)
    np.savez_compressed(out/'planeseed_masks.npz',masks=masks,scores=scores,px=px,py=py,seeds=np.stack(seeds),seed_meta=json.dumps(seed_meta))
    json.dump(dict(recs=recs,t_bb=round(t_bb,2),t_seg=round(t_seg,2)),open(out/'planeseed_meta.json','w'),indent=1)
if __name__=='__main__': main()
