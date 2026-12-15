"""Prototype: annotation-free quad detection on the image + cluster detection
on the cloud.  Purely diagnostic (T used only to draw the cloud clusters)."""
import sys, numpy as np, cv2
sys.path.insert(0,'.'); sys.path.insert(0,'idea-stage/pilots')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import experiments.freereg_elemgraph.e14_nodes as N

def image_quads(img, min_area=700, max_area=40000):
    g=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    if len(np.unique(g))<3: return []
    g=cv2.GaussianBlur(g,(3,3),0)
    e=cv2.Canny(g,40,120)
    e=cv2.dilate(e,np.ones((3,3),np.uint8))
    cnts,_=cv2.findContours(e,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in cnts:
        a=cv2.contourArea(c)
        if a<min_area or a>max_area: continue
        peri=cv2.arcLength(c,True)
        ap=cv2.approxPolyDP(c,0.03*peri,True)
        if len(ap)!=4 or not cv2.isContourConvex(ap): continue
        Q=ap.reshape(4,2).astype(float)
        # support: fraction of perimeter within 2 px of a Canny pixel
        ys,xs=np.nonzero(e)
        S=np.stack([xs,ys],1)
        supp=[]
        for k in range(4):
            A,B=Q[k],Q[(k+1)%4]; L=np.linalg.norm(B-A)
            if L<1: supp.append(0); continue
            for t in np.linspace(0,1,max(2,int(L/3))):
                p=A+t*(B-A)
                supp.append(float(np.min(np.linalg.norm(S-p,axis=1))<2.0))
        s=[np.linalg.norm(Q[(k+1)%4]-Q[k]) for k in range(4)]
        out.append(dict(Q=Q,area=a,support=float(np.mean(supp)),
                        sides=np.array(s),aspect=min(s)/max(s)))
    out.sort(key=lambda d:-d['support']*min(d['area'],3000))
    return out

def main(pi=0):
    img,cloud,K,T=N.load_pair(pi); H,W=img.shape[:2]; R,t=T[:3,:3],T[:3,3]
    quads=image_quads(img)
    print('image quads',len(quads))
    for q in quads[:8]:
        print('  area %6.0f supp %.2f asp %.2f sides %s'%(q['area'],q['support'],q['aspect'],np.round(q['sides'],0)))
    # cloud: floor + clusters
    rng=np.random.default_rng(0)
    best=None
    for _ in range(1500):
        S=cloud[rng.choice(len(cloud),3,replace=False)]
        n=np.cross(S[1]-S[0],S[2]-S[0]); L=np.linalg.norm(n)
        if L<1e-9: continue
        n/=L; d=float(n@S[0]); k=int((np.abs(cloud@n-d)<0.02).sum())
        if best is None or k>best[0]: best=(k,n,d)
    kfl,nf,df=best
    print('floor inliers',kfl)
    h=(cloud@nf-df)
    above=cloud[np.abs(h)>0.05]
    # euclidean clustering via KD-tree union-find
    from scipy.spatial import cKDTree
    tr=cKDTree(above); pairs=tr.query_pairs(0.05)
    par=list(range(len(above)))
    def f(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for a,b in pairs:
        ra,rb=f(a),f(b)
        if ra!=rb: par[ra]=rb
    lab=np.array([f(i) for i in range(len(above))])
    clusters=[]
    for l in np.unique(lab):
        P=above[lab==l]
        if len(P)<150: continue
        hh=P@nf-df
        yr=P@np.cross(nf,[0,0,1.0]) if np.linalg.norm(np.cross(nf,[0,0,1.0]))>1e-6 else P@np.cross(nf,[0,1.0,0])
        clusters.append((len(P),P,float(hh.max()-hh.min())))
    clusters.sort(key=lambda c:-c[0])
    print('clusters',len(clusters))
    for c in clusters[:6]:
        P=c[1]; hh=P@nf-df
        ext=P.max(0)-P.min(0)
        print('  n %4d height %.2f bbox %s'%(c[0],c[2],np.round(ext,2)))
    # draw
    fig,ax=plt.subplots(1,2,figsize=(15,5.2))
    ax[0].imshow(img)
    for j,q in enumerate(quads[:12]):
        Q=np.vstack([q['Q'],q['Q'][0]])
        ax[0].plot(Q[:,0],Q[:,1],'-o',lw=2,ms=4,label='#%d s%.2f a%.2f'%(j,q['support'],q['aspect']))
    ax[0].legend(fontsize=7); ax[0].set_title('image quads (annotation-free)'); ax[0].axis('off')
    ax[1].imshow(img)
    for c in clusters[:8]:
        P=c[1]; Y=P@R.T+t; ok=Y[:,2]>0.2
        u=K[0,0]*Y[ok,0]/Y[ok,2]+K[0,2]; v=K[1,1]*Y[ok,1]/Y[ok,2]+K[1,2]
        ins=(u>0)&(u<W)&(v>0)&(v<H)
        if ins.sum()>5: ax[1].scatter(u[ins],v[ins],s=2,label='n%d h%.2f'%(c[0],c[2]))
    ax[1].legend(fontsize=7); ax[1].set_title('cloud clusters projected (T only to draw)'); ax[1].axis('off')
    plt.tight_layout(); plt.savefig('idea-stage/figures/proto_detect_%d.png'%pi,dpi=120,bbox_inches='tight')
    print('saved')

if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
