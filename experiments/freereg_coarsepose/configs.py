"""EdgePX-CoarsePose configs: SAM3+DA3 image side vs pipeline_flow cloud side."""
MATCH_CFG_COARSE = dict(
    maxpts_s=260, maxpts_t=220,
    proposal_s=220, proposal_t=180,
    nq_pairs=2200, topk_raw=120, topk_unique=50, topk_unique_base=20,
    n_corr=800, proposal_budget=12000, sim_batch=4000,
    quick_keep=24, quick_stride=4, thr_quick=0.18, thr_quick_deg=30.0,
    thr=0.18, dir_thr=30.0, scale_lo=0.82, scale_hi=1.18,
    refine_dir_weight=0.15, refine_n=40, refine_iters=4,
    proposals='3pt', type_compat_cost=0.35, use_type_compat=True,
    use_normals=True, use_context=True, max_feat_dist=0.85,
    max_feat_dist_base=0.50, min_proposal_support=3, seed=0,
)

IMAGE_CFG = dict()
TARGET_CFG = dict()

CONFIGS = {
    'CP_MAIN': dict(
        image_cfg=dict(IMAGE_CFG), target_cfg=dict(TARGET_CFG),
        match_cfg=dict(MATCH_CFG_COARSE), target_input='dense',
        selector='geomval', name='CP_MAIN'),
    'CP_G0_SELECT': dict(
        image_cfg=dict(IMAGE_CFG), target_cfg=dict(TARGET_CFG),
        match_cfg=dict(MATCH_CFG_COARSE), target_input='dense',
        selector='g0', name='CP_G0_SELECT'),
    'CP_REGION': dict(
        image_cfg=dict(IMAGE_CFG), target_cfg=dict(TARGET_CFG),
        match_cfg=dict(MATCH_CFG_COARSE), target_input='dense',
        target_cloud='region', selector='geomval', name='CP_REGION'),
    'CP_ADAPT_REGION': dict(
        image_cfg=dict(IMAGE_CFG),
        target_cfg=dict(noise_adaptive=True, sigma_ref=0.0023),
        match_cfg=dict(MATCH_CFG_COARSE), target_input='dense',
        target_cloud='region', selector='geomval', name='CP_ADAPT_REGION'),
    'CP_ADAPT_RATIO': dict(
        image_cfg=dict(IMAGE_CFG), target_cfg=dict(TARGET_CFG),
        match_cfg=dict(MATCH_CFG_COARSE, use_ratio_test=True, ratio_thr=0.85),
        target_input='dense', target_cloud='region', selector='geomval',
        name='CP_ADAPT_RATIO'),
    'CP_ADAPT': dict(
        image_cfg=dict(IMAGE_CFG),
        target_cfg=dict(noise_adaptive=True, sigma_ref=0.0023),
        match_cfg=dict(MATCH_CFG_COARSE, use_ratio_test=True, ratio_thr=0.85),
        target_input='dense', target_cloud='region', selector='geomval',
        name='CP_ADAPT'),
}
ORDER = list(CONFIGS.keys())
