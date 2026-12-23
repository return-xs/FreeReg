"""Unit tests for minimal KSC-TF prototype."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.freereg_ksc import ksc_common as K

def _cloud(pts=None, seed=0):
    rs=np.random.RandomState(seed)
    if pts is None: pts=rs.randn(80,3)*0.5
    N=rs.randn(len(pts),3); N/=np.linalg.norm(N,axis=1,keepdims=True)
    return dict(P=pts.astype(float), NP=N, wP=np.ones(len(pts)), tr=np.zeros(len(pts)))

def test_tokens_relations_and_rigid_kernel():
    c=_cloud()
    t=K.extract_ksf_tokens(c)
    assert len(t['C'])>=3 and len(t['C'])<=K.MAX_TOKENS
    assert np.allclose(t['mass'].sum(),1.0)
    assert np.allclose(np.linalg.norm(t['N'],axis=1),1.0,atol=1e-8)
    rel=K.token_relations(t)
    assert len(rel['dist'])==len(t['C'])*(len(t['C'])-1)//2
    from scipy.spatial.transform import Rotation as Rot
    R=Rot.from_euler('xyz',[10,20,30],degrees=True).as_matrix(); tr=np.array([.2,-.1,.3])
    p=(t['C']@R.T)+tr
    t2=dict(C=p,N=t['N']@R.T,mass=t['mass'])
    # token_loglik compares src tokens to tgt tokens; self-aligned should be high
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=tr
    s=K.token_loglik(T,t,t2)
    assert np.isfinite(s)

def test_d4_tree_identity_and_se3():
    c=_cloud(); t=K.extract_ksf_tokens(c)
    poses,meta=K.d4_ksc_candidates(t,t,beam=8)
    assert len(poses)>=1 and len(poses)<=8
    assert np.allclose(poses[0],np.eye(4))
    for T in poses:
        assert np.allclose(T[3],[0,0,0,1])
        assert abs(np.linalg.det(T[:3,:3])-1.0)<1e-6
        assert np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5)
    assert meta['beam_kept']<=8

def test_d5_finite_and_overlap_gt():
    c=_cloud(); t=K.extract_ksf_tokens(c)
    s5=K.D5Scorer(t,t,c,c)
    sc=s5.score(np.eye(4))
    assert np.isfinite(sc)
    assert 0.0<=K.token_overlap_gt(t,t,np.eye(4))<=1.0
    # reversing should not compute same correspondence invariant (just finite/consistent)
    assert np.isfinite(K.token_overlap_gt(t,t,np.eye(4)))

if __name__=='__main__':
    tests=[v for k,v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests: fn(); print('PASS',fn.__name__)
    print('ALL',len(tests),'PASS')
