"""Offline attribution on the already-run six pairs; truth never enters matching."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from config import gen_config
from freereg_anchor import benchmark as b
from freereg_anchor.features import FeatureConfig, FrozenFeatures, _feature_at_pixels
from freereg_anchor.matching import MatchConfig, _table, _similarities, match_regions


def candidate_graph(q, t, conf, device):
    qf, qv, qm, qp, qpv = _table(q,conf.members_per_region,device)
    tf, tv, tm, tp, tpv = _table(t,conf.members_per_region,device)
    region = _similarities(qp,tp,qpv,tpv).cpu().numpy()
    ix = np.argsort(-region,axis=1,kind='stable')[:,:conf.region_topk]
    jx = np.argsort(-region,axis=0,kind='stable')[:conf.region_topk]
    g = np.zeros(region.shape, dtype=bool)
    g[np.arange(len(qm))[:,None],ix] = True
    g[jx,np.arange(len(tm))[None,:]] = True
    g &= np.isfinite(region)
    qi = np.full(len(q.group),-1,dtype=int)
    ti = np.full(len(t.group),-1,dtype=int)
    grid_q=np.broadcast_to(np.arange(len(qm))[:,None],qm.shape)
    grid_t=np.broadcast_to(np.arange(len(tm))[:,None],tm.shape)
    qi[qm[qm>=0]]=grid_q[qm>=0]
    ti[tm[tm>=0]]=grid_t[tm>=0]
    allowed=(qi[:,None]>=0)&(ti[None,:]>=0)&g[np.maximum(qi,0)[:,None],np.maximum(ti,0)[None,:]]
    cosine=_similarities(qf,tf,qv,tv).cpu().numpy()
    return allowed,cosine


def pairs_residual(uv, xyz, K, T):
    p=xyz @ T[:3,:3].T + T[:3,3]
    good=p[:,2]>1e-6
    xy=np.zeros((len(p),2))
    u=p[good] @ K.T
    xy[good]=u[:,:2]/u[:,2:]
    return np.where(good[None,:],np.linalg.norm(uv[:,None,:]-xy[None,:,:],axis=-1),np.inf)


def matched_summary(errors, q, t):
    e=errors[q,t]; f=np.isfinite(e)
    return dict(count=len(e),le4=int((e<=4).sum()),le8=int((e<=8).sum()),le12=int((e<=12).sum()),
                median_px=float(np.median(e[f])) if f.any() else None)


def global_mutual(cos):
    a=cos.argmax(axis=1); b=cos.argmax(axis=0); q=np.arange(len(a))
    ok=(b[a]==q)&np.isfinite(cos[q,a]); return q[ok],a[ok]


def main():
    os.chdir(ROOT)
    base=ROOT/'output/freereg_anchor'; original=base/'baseline-dg-nov29'
    dst=original/'anchor_audit.json'
    if dst.exists():
        raise FileExistsError(dst)
    out=[]
    for ds in ('3dmatch','kitti','scannet'):
        assert (original/ds/'metrics.json').is_file(), ds
        cfg=gen_config(f'config/{ds}.yaml'); opt=FeatureConfig(); mc=MatchConfig(); device='cuda'
        encoder=FrozenFeatures(cfg,opt,device=device)
        run=base/f'm0-{ds}-try2'
        saved=json.loads((run/'manifest.json').read_text())
        pindex={p.key:p for p in b.pairs(cfg)}
        for row in saved['predictions']:
            pair=pindex[tuple(row['pair'])]
            rgb,K,xyz,depth,idx=b.load_inputs(pair,cfg)
            ext=encoder.extract(rgb,K,xyz,depth,idx)
            allowed,cos=candidate_graph(ext.query,ext.target,mc,device)
            matches=match_regions(ext.query,ext.target,mc,device)
            with np.load(run/row['file'],allow_pickle=False) as saved_pred:
                saved_q,saved_t=saved_pred['uv'],saved_pred['point_ids']
            exact=np.array_equal(ext.image_uv[matches.query],saved_q) and np.array_equal(ext.target_ids[matches.target],saved_t)
            # Truth only after all model outputs and comparisons are fixed.
            truth=np.linalg.inv(b.ground_truth(pair,cfg))
            errors=pairs_residual(ext.image_uv,xyz[ext.target_ids],K,truth)
            clos=(errors<=12)&np.isfinite(cos)
            def degree(m):
                return dict(targets=int(m.any(axis=0).sum()),queries=int(m.any(axis=1).sum()))
            baseline_pairs=(original/ds/pair.scene.name/'match'/f'{pair.query}-{pair.target}.trans.npz')
            orig_q=torch.load(original/ds/pair.scene.name/'feat'/f'{pair.query}.feat.pth',map_location='cpu')
            orig_t=torch.load(original/ds/pair.scene.name/'feat'/f'{pair.target}.feat.pth',map_location='cpu')
            with np.load(baseline_pairs,allow_pickle=False) as archive:
                op=archive['pps']
            orig_q_uv=np.asarray(orig_q['rgb_kpts_uv'])[op[:,0]]
            orig_t_uv=np.asarray(orig_t['dpt_kpts_uv'])[op[:,1]]
            # Original candidates may lie on forward-filled depth in KITTI/ScanNet.
            # Use original measured/filled input XYZ exactly as its solver saw it.
            orig_xyz=np.asarray(orig_t['dpt_kpts_xyz'])[op[:,1]]
            r_orig=pairs_residual(orig_q_uv,orig_xyz,K,truth)
            n_ro=np.arange(len(op))
            sv=np.arange(len(saved_q)); rs=pairs_residual(saved_q, xyz[saved_t], K, truth)
            q,t=global_mutual(cos)
            qr,tr=global_mutual(np.where(allowed,cos,-np.inf))
            # Same token grid and FCGF, replace only fixed-time diffusion tensors
            # with the original repository's RGB/20-step depth tensors. It is an
            # offline feature substitution, not the proposed forward path.
            v,u=np.where(idx>=0)
            tuv=np.column_stack((u[ext.target_ids],v[ext.target_ids]))
            layers=tuple(cfg.feat.cn.check_layers)
            qo=_feature_at_pixels(tuple(orig_q['rgb_df_f'][i] for i in layers),ext.image_uv,rgb.shape[:2])
            to=_feature_at_pixels(tuple(orig_t['dpt_df_f'][i] for i in layers),tuv,depth.shape)
            # Reusing original files also reuses original RGB pre-processing and
            # resolution; report as a bundle, not a clean one-variable test.
            from freereg_anchor.matching import Descriptors
            qref=Descriptors(ext.query.group,ext.query.features[:-1]+(qo,))
            tref=Descriptors(ext.target.group,ext.target.features[:-1]+(to,))
            mref=match_regions(qref,tref,mc,device)
            x=dict(pair=pair.key,recomputed_same_matches=exact,query_tokens=len(ext.image_uv),target_tokens=len(ext.target_ids),
                   all_geometric_coverage_12=degree(clos),retained_coverage_12=degree(clos&allowed),
                   original_dg=matched_summary(r_orig,n_ro,n_ro),anchor_saved=matched_summary(rs,sv,sv),
                   anchor_recomputed=matched_summary(errors,matches.query,matches.target),
                   dense_unfiltered_mutual=matched_summary(errors,q,t),
                   region_unfiltered_mutual=matched_summary(errors,qr,tr),
                   original_diffusion_bundle_on_anchor_grid=matched_summary(errors,mref.query,mref.target))
            out.append(dict(dataset=ds,**x)); print(json.dumps(out[-1]),flush=True)
        del encoder
        torch.cuda.empty_cache()
    dst.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
