"""EdgePX v2 (dense depth + normal map + structural-change keys + dual mutual)."""
MATCH_CFG_DENSE = dict(
    maxpts_s=180, maxpts_t=140,
    proposal_s=180, proposal_t=140,
    nq_pairs=2500, topk_raw=120, topk_unique=50, topk_unique_base=20,
    n_corr=800, proposal_budget=12000, sim_batch=4000,
    quick_keep=24, quick_stride=4, thr_quick=0.16, thr_quick_deg=25.0,
    thr=0.15, dir_thr=25.0, scale_lo=0.80, scale_hi=1.25,
    refine_dir_weight=0.15, refine_n=40, refine_iters=4,
    proposals='3pt', type_compat_cost=0.35, use_type_compat=True,
    use_normals=True, use_context=True, max_feat_dist=0.80,
    max_feat_dist_base=0.45, min_proposal_support=3, seed=0,
)

DENSE_MUTUAL = dict(
    snap_radius_px=6.0, dedupe_px=5.0, rounds=2,
    inlier_dist=0.12, inlier_ang_deg=25.0, min_fit_pairs=4, robust_iters=2,
    max_source_points=180, max_target_points=180,
    dir_weight=0.15, scale_lo=0.80, scale_hi=1.25,
    type_cost_max=0.35, min_mutual_pairs=6, angle_thr_deg=30.0,
)

CONFIGS = {
    'EDGEPX2_MAIN': dict(
        dense_cfg=dict(), match_cfg=dict(MATCH_CFG_DENSE),
        mutual_cfg=dict(DENSE_MUTUAL, rounds=2),
        source_mode='dense+sam3'),
    'EDGEPX2_NO_MUTUAL': dict(
        dense_cfg=dict(), match_cfg=dict(MATCH_CFG_DENSE),
        mutual_cfg=dict(DENSE_MUTUAL, rounds=0),
        source_mode='dense+sam3'),
    'EDGEPX2_ONE_ROUND': dict(
        dense_cfg=dict(), match_cfg=dict(MATCH_CFG_DENSE),
        mutual_cfg=dict(DENSE_MUTUAL, rounds=1),
        source_mode='dense+sam3'),
    'EDGEPX2_DENSE_ONLY': dict(
        dense_cfg=dict(), match_cfg=dict(MATCH_CFG_DENSE),
        mutual_cfg=dict(DENSE_MUTUAL, rounds=2),
        source_mode='dense'),
}
ORDER = list(CONFIGS.keys())
