"""Plane-based structural segmentation from monocular depth (annotation-free):
floor / walls / ceiling / object faces, then the boundaries as structural edges."""
import sys, numpy as np, cv2, importlib.util
sys.path.insert(0,'.'); sys.path.insert(0,'idea-stage/pilots')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import experiments.freereg_elemgraph.e14_nodes as N
spec=importlib.util.spec_from_file_location('pds','idea-stage/pilots/proto_depth_struct.py')
P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)

def segment_planes(d,K,iters=2500,thr_rel=0.012,min_frac=0.01,max_planes=12):
    X=P.backproject(d,K); H,W=d.shape
    valid=(d>0)&np.isfinite(d)
    Pts=X[valid]; pix=np.argwhere(valid)
    nrm=P.normals_from_depth(d,K)[valid]
    zmed=float(np.median(np.linalg.norm(Pts,axis=1)))
    thr=thr_rel*zmed
    rng=np.random.default_rng(0); used=np.zeros(len(Pts),bool); planes=[]
    for _ in range(max_planes):
        idx=np.nonzero(~used)[0]
        if len(idx)<200: break
        best=None
        for _ in range(iters):
            S=Pts[idx[rng.choice(len(idx),3,replace=False)]]
            n=np.cross(S[1]-S[0],S[2]-S[0]); L=np.linalg.norm(n)
            if L<1e-9: continue
            n/=L; dd=float(n@S[0])
            sub=idx[::4]
            k=int((np.abs(Pts[sub]@n-dd)<thr).sum())*4
            kk=int((np.abs(Pts[idx]@n-dd)<thr).sum())
            k=kk
            if best is None or k>best[0]: best=(k,n,dd)
        k,n,dd=best
        if k<min_frac*len(Pts): break
        inl=idx[np.abs(Pts[idx]@n-dd)<thr]
        # refine with a plane fit
        c=Pts[inl].mean(0); _,_,vt=np.linalg.svd(Pts[inl]-c,full_matrices=False)
        n=vt[2]/np.linalg.norm(vt[2]); dd=float(n@c)
        inl=idx[np.abs(Pts[idx]@n-dd)<thr]
        planes.append(dict(n=n,d=dd,inl=inl,k=len(inl)))
        used[inl]=True
    # classify RELATIVE TO THE FLOOR NORMAL (the camera is pitched, so |n_y| is
    # not "vertical"): floor/ceiling ~ parallel, walls ~ perpendicular.
    if not planes: return [], None
    fl = max(planes, key=lambda p: p['k'])          # the floor is the largest plane
    hts = np.array([float(p['n'] @ (Pts[p['inl']].mean(0))) - float(fl['n'] @ (Pts[fl['inl']].mean(0))) for p in planes])
    for j, p in enumerate(planes):
        c = abs(float(p['n'] @ fl['n']))            # |cos| : 1 = horizontal, 0 = vertical
        if c > 0.80:
            p['cls'] = 'floor' if j == 0 else ('surface' if np.sign(hts[j]) == np.sign(hts[np.argsort(-np.abs(hts))[0]]) else 'surface')
            if j == 0: p['cls'] = 'floor'
            elif abs(hts[j]) > abs(hts).max() * 0.6: p['cls'] = 'surface-high'
        elif c < 0.35:
            p['cls'] = 'wall'
        else:
            p['cls'] = 'oblique'
    return planes, fl

def main(pi=0):
    img,cloud,K,T=N.load_pair(pi); H,W=img.shape[:2]
    d=np.load('idea-stage/pilots/da3_depth/%d.npy'%pi).astype(float)
    d=np.where(np.isfinite(d)&(d>1e-3),d,0)
    planes,fl=segment_planes(d,K)
    print('planes',len(planes))
    for j,p in enumerate(planes):
        print('  #%d %-10s k %5d normal %s'%(j,p['cls'],p['k'],np.round(p['n'],2)))
    # render
    vis=img.copy().astype(float)
    cols={'floor':(255,120,0),'surface':(0,255,0),'surface-high':(0,200,255),'wall':(255,0,200),'oblique':(120,120,255)}
    valid=(d>0)&np.isfinite(d); pix=np.argwhere(valid)
    lab=np.zeros(len(pix),int)-1
    for j,p in enumerate(planes): lab[p['inl']]=j
    for j,p in enumerate(planes):
        m=np.zeros((H,W),bool); sel=pix[lab==j]; m[sel[:,0],sel[:,1]]=True
        c=np.array(cols[p['cls']],float)
        vis[m]=0.45*vis[m]+0.55*c
    fig,ax=plt.subplots(1,3,figsize=(17,4.6))
    ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
    ax[1].imshow(np.clip(d/max(np.percentile(d[d>0],95),1e-6),0,1)); ax[1].set_title('DA3 depth'); ax[1].axis('off')
    ax[2].imshow(vis.astype(np.uint8)); ax[2].set_title('planar structure: floor/walls/ceiling/object faces'); ax[2].axis('off')
    # structural edges = label boundaries (plane-plane creases, object silhouettes)
    L=np.zeros((H,W),np.int32)-1
    for j,p_ in enumerate(planes):
        sel=pix[p_['inl']]; L[sel[:,0],sel[:,1]]=j
    bd=np.zeros((H,W),np.uint8)
    bd[:,1:]|=(L[:,1:]!=L[:,:-1]).astype(np.uint8); bd[1:,:]|=(L[1:,:]!=L[:-1,:]).astype(np.uint8)
    bd=cv2.dilate(bd,np.ones((3,3),np.uint8))
    vis2=img.copy(); vis2[bd>0]=[0,255,255]
    ax[2].imshow(vis2); ax[2].set_title('planar structure + structural edges (label boundaries)')
    handles=[plt.Rectangle((0,0),1,1,color=np.array(c)/255) for c in cols.values()]
    ax[2].legend(handles,list(cols.keys()),fontsize=7,loc='lower right')
    plt.tight_layout(); plt.savefig('idea-stage/figures/proto_planes_%d.png'%pi,dpi=130,bbox_inches='tight')
    print('saved')

if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
