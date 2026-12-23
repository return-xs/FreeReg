"""Unified D4 solver: two coupled natural stages in one candidate API.

Stage A (continuous): canonical continuous search candidates (anchor + d4 path;
identity/anchor is the solver initial solution, not a separate scoring stream).
Stage B (structural prior): structural-prior proposals on the declared
multi-view structural field (dense-grid+raw, dense-grid+filled, point-cache+raw).
Both stages share the fixed raw structural observation, fixed per-stage compute
budget and produce one deterministic numeric-dedup (rtol=0, atol=1e-9) SE(3)
candidate bank. No source-dependent scoring weights; D5 is a single continuous
target (raw fill.normal_dot argmax), no zscore/7-channel/fixed weights/threshold.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
DEDUP_ATOL = 1e-9
STAGES = ('continuous', 'structural_prior')
SOURCES = ('anchor', 'd4', 'sp_raw', 'sp_filled', 'sp_point')

def _dedup(Ts, atol=DEDUP_ATOL):
    kept=[]; keptT=[]
    for src, rank, T in Ts:
        T=np.asarray(T,float)
        if not np.isfinite(T).all() or T.shape!=(4,4):
            raise ValueError('invalid D4 candidate T')
        hit=False
        for U in keptT:
            if np.allclose(T,U,rtol=0.0,atol=float(atol)):
                hit=True; break
        if not hit:
            kept.append(dict(source=src,rank=int(rank),T=T)); keptT.append(T)
    return kept

class UnifiedD4Solver:
    def __init__(self, evidence_doc, proposal_maps=None):
        self.evidence_doc=evidence_doc
        self.proposal_maps=proposal_maps
    def candidate_bank_for_row(self, er, proposal_maps=None):
        # Replay of the two coupled D4 stages over the fixed raw structural field.
        maps=proposal_maps or self.proposal_maps
        if maps is None: raise ValueError('proposal maps required for candidate reconstruction')
        out=[]
        # Stage A: continuous search path: anchor initial solution + d4 canonical continuous candidates
        # (identity is internal initial solution; stored as anchor rank 0)
        srcs=er['sources']; ranks=er['ranks']; pool=er['pool_unique_indices']
        for raw in pool:
            src=srcs[raw]; rank=int(ranks[raw])
            if src in ('anchor','d4'):
                from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T
                T=reconstruct_T(maps, er['pair_id'], src, rank)
                out.append((src,rank,T))
        # Stage B: structural-prior proposals on declared views
        for raw in pool:
            src=srcs[raw]; rank=int(ranks[raw])
            if src in ('sp_raw','sp_filled','sp_point'):
                from experiments.freereg_mvf_d4d5.mvf_common import reconstruct_T
                T=reconstruct_T(maps, er['pair_id'], src, rank)
                out.append((src,rank,T))
        return _dedup(out)

def select_single_normal(er, bank):
    """Select within unified bank using the SINGLE raw continuous criterion fill.normal_dot."""
    idx={er['candidate_ids'][i]:i for i in er['pool_unique_indices']}
    # recover raw candidate id from bank source/rank via evidence strings
    best=None; bestv=None
    for c in bank:
        cid=f"{er['pair_id']}|{c['source']}|r{c['rank']}"
        if cid not in idx: raise ValueError('candidate id not in frozen evidence pool')
        i=idx[cid]; v=float(er['fill']['normal_dot'][i])
        if bestv is None or v>bestv: bestv=v; best=c
    if best is None: raise ValueError('empty unified D4 bank')
    return best, bestv


def solve_pair_online(row, dataset):
    """Single online D4 entry: continuous search + structural-prior hypotheses
    (same declared raw structural field) -> one deduped SE(3) bank.
    No GT; D5 later uses the single continuous geometry energy.
    """
    import numpy as _np
    from experiments.freereg_swapview.swapview_common import paths
    from experiments.freereg_coarsepose.continuous_global import solve_continuous
    from experiments.freereg_swapview.structural_prior_proposal import propose_structural_prior
    from experiments.freereg_swapview.structure_representations import build_representation_inputs
    base=paths(dataset,row)['base']
    sp=base/'structural_cache/src'/row['image_file'].replace('.png','.npz')
    tp=base/'structural_cache/tgt_conf_adap_v2'/row['cloud_file'].replace('.npy','.npz')
    z=_np.load(sp); P,NP,wP=z['P'].astype(float),z['NP'].astype(float),z['wP'].astype(float)
    z=_np.load(tp); Q,NQ,wQ=z['P'].astype(float),z['NP'].astype(float),z['wP'].astype(float)
    out=[]; best,_=solve_continuous(P,NP,wP,Q,NQ,wQ,seeds=(0,1),stage2_top=4,n_cand_top=20)
    out.append(('d4',0,_np.asarray(best,float)))
    # structural-prior stage on the same structural field representations
    Ds=_np.load(paths(dataset,row)['source_da3']).astype(_np.float32)
    Qf=_np.load(row['target_cloud']).astype(_np.float64)
    # shape/kernels are read from the same manifest row in production path
    import json
    from experiments.freereg_swapview.swapview_common import get_K
    K=get_K(dataset,row); H,W=Ds.shape
    for k,(sr,tr) in enumerate([('dense_source_grid','raw_target_field'),('dense_source_grid','filled_target_field'),('point_cache_2500','raw_target_field')]):
        obj,data=build_representation_inputs(Ds,Qf,K,H,W,source_rep=sr,target_rep=tr)
        res=propose_structural_prior(obj,data,rotation_opt=True,translation_prior='corr',rng_mode='legacy')
        for r,c in enumerate(res.get('candidates',[])): out.append(('sp_'+str(k),r,_np.asarray(c['T'],float)))
    return _dedup(out)
