"""Prototype: structural elements from monocular depth (DA3), annotation-free.
Floor plane -> up direction -> up-facing lid regions -> quads."""
import sys, numpy as np, cv2
sys.path.insert(0,'.'); sys.path.insert(0,'idea-stage/pilots')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import experiments.freereg_elemgraph.e14_nodes as N

def backproject(d,K):
    H,W=d.shape
    v,u=np.mgrid[0:H,0:W]
    x=(u-K[0,2])/K[0,0]; y=(v-K[1,2])/K[1,1]
    return np.stack([x*d,y*d,d],-1)

def normals_from_depth(d,K):
    X=backproject(d,K)
    # central differences on the 3-D points
    gx=np.zeros_like(X); gy=np.zeros_like(X)
    gx[:,1:-1]=X[:,2:]-X[:,:-2]; gy[1:-1]=X[2:]-X[:-2]
    n=np.cross(gx,gy); nn=np.linalg.norm(n,axis=-1,keepdims=True)
    return n/np.maximum(nn,1e-12)

def ransac_plane(P, iters=1500, thr=0.02):
    rng=np.random.default_rng(0); best=None
    for _ in range(iters):
        S=P[rng.choice(len(P),3,replace=False)]
        n=np.cross(S[1]-S[0],S[2]-S[0]); L=np.linalg.norm(n)
        if L<1e-9: continue
        n/=L; dd=float(n@S[0]); k=int((np.abs(P@n-dd)<thr*max(1.0,np.median(np.linalg.norm(P,axis=1)))).sum())
        if best is None or k>best[0]: best=(k,n,dd)
    return best

def main(pi=0):
    img,cloud,K,T=N.load_pair(pi); H,W=img.shape[:2]
    d=np.load('idea-stage/pilots/da3_depth/%d.npy'%pi).astype(float)
    d=np.where(np.isfinite(d)&(d>1e-3),d,0)
    print('depth range',np.round(np.percentile(d[d>0],[1,50,99]),3))
    X=backproject(d,K); P=X.reshape(-1,3)[::7]
    k,nf,df=ransac_plane(P)
    print('floor plane inliers %d / %d, normal %s'%(k,len(P),np.round(nf,3)))
    # scale-normalise: heights in units of the floor distance
    zmed=float(np.median(np.linalg.norm(X[d>0],axis=1)))
    h=(X@nf-df)/zmed
    nrm=normals_from_depth(d,K)
    up=abs(nrm@nf)                       # |cos| with the floor normal
    lid=(up>0.80)&(h>0.03)&(h<0.45)&(d>0)
    # remove the floor itself (h~0) and keep compact components
    lidm=(lid.astype(np.uint8)*255)
    lidm=cv2.morphologyEx(lidm,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    nlab,lab,stats,cent=cv2.connectedComponentsWithStats(lidm,8)
    comps=[]
    for i in range(1,nlab):
        a=stats[i,cv2.CC_STAT_AREA]
        if a<300: continue
        ys,xs=np.nonzero(lab==i)
        comps.append((a,i,ys.mean(),xs.mean()))
    comps.sort(reverse=True)
    print('up-facing comps',[(c[0],int(c[3]),int(c[2])) for c in comps[:6]])
    fig,ax=plt.subplots(1,3,figsize=(16,4.6))
    ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
    ax[1].imshow(np.clip(d/max(np.percentile(d[d>0],95),1e-6),0,1)); ax[1].set_title('DA3 depth'); ax[1].axis('off')
    ov=img.copy(); ov[lidm>0]=(0.6*ov[lidm>0]+0.4*np.array([255,0,0])).astype(np.uint8)
    ax[2].imshow(ov); ax[2].set_title('up-facing (lid) regions'); ax[2].axis('off')
    for c in comps[:4]:
        ax[2].text(c[3],c[2],'#%d a%d'%(c[1],c[0]),color='yellow',fontsize=9)
    plt.tight_layout(); plt.savefig('idea-stage/figures/proto_depth_struct_%d.png'%pi,dpi=120,bbox_inches='tight')
    print('saved')

if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
