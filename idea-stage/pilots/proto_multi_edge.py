"""Multi-source structural edge map (image): RGB gradient + depth discontinuity +
normal discontinuity, fused into one confidence map.  Not a selection: each
source fills the gaps of the others."""
import sys, numpy as np, cv2
sys.path.insert(0,'.'); sys.path.insert(0,'idea-stage/pilots')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.detect_elements as DE

def edge_maps(img,d,K):
    H,W=d.shape
    g=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype(float)
    gx=cv2.Sobel(g,cv2.CV_64F,1,0,ksize=3); gy=cv2.Sobel(g,cv2.CV_64F,0,1,ksize=3)
    E_rgb=np.hypot(gx,gy)
    # depth discontinuity (relative jump, robust to scale)
    dz=np.abs(cv2.Sobel(d,cv2.CV_64F,1,0,ksize=3))+np.abs(cv2.Sobel(d,cv2.CV_64F,0,1,ksize=3))
    E_d=dz/np.maximum(d,1e-6)
    # normal discontinuity
    nrm=DE._normals(d,K)
    Nd=np.zeros((H,W))
    Nd[:,1:-1]+=1-np.sum(nrm[:,1:-1]*nrm[:,:-2],axis=-1)
    Nd[1:-1,:]+=1-np.sum(nrm[1:-1]*nrm[:-2],axis=-1)
    Nd=np.abs(Nd)/2
    def nz(E,p=99.0):
        s=np.percentile(E[E>0],p) if (E>0).any() else 1.0
        return np.clip(E/max(s,1e-9),0,1)
    return nz(E_rgb),nz(E_d),nz(Nd)

def main(pi=0):
    img,cloud,K,T=N.load_pair(pi); H,W=img.shape[:2]
    d=np.load('idea-stage/pilots/da3_depth/%d.npy'%pi).astype(float)
    d=np.where(np.isfinite(d)&(d>1e-3),d,0)
    Er,Ed,En=edge_maps(img,d,K)
    conf=np.maximum.reduce([Er,Ed,En])       # union: any source can propose
    fig,ax=plt.subplots(1,5,figsize=(21,4.2))
    for a,E,t in zip(ax[:4],[Er,Ed,En,conf],['RGB gradient','depth discontinuity','normal discontinuity','fused (max)']):
        a.imshow(E,cmap='magma'); a.set_title(t); a.axis('off')
    ov=img.copy(); m=conf>0.45; ov[m]=[0,255,255]
    ax[4].imshow(ov); ax[4].set_title('fused edge confidence > 0.45'); ax[4].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/multi_edge_%d.png'%pi,dpi=120,bbox_inches='tight')
    print('saved; coverage %.3f / %.3f / %.3f (rgb/depth/normal >0.45)'%((Er>0.45).mean(),(Ed>0.45).mean(),(En>0.45).mean()))

if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
