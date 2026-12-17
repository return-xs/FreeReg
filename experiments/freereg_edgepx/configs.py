"""EdgePX experiment configurations (codename -> switch values).

Formal codenames are recorded in idea-stage/EDGEPX_PLAN_20261216.md.
All configs share the same source/target point budgets, RANSAC budget and seed.
"""
CONFIGS = {
    'EDGEPX_MAIN': dict(
        source_mode='da3+sam3', source_budget=500, sam3_budget=250,
        da3_budget=250, target_maxpts=500, proposals='3pt',
        use_normals=True, use_context=False, use_type_compat=True,
        refine_dir_weight=0.15, proposal_budget=8000, max_feat_dist=0.80),
    'EDGEPX_DA3ONLY': dict(
        source_mode='da3', source_budget=500, sam3_budget=0,
        da3_budget=500, target_maxpts=500, proposals='3pt',
        use_normals=True, use_context=False, use_type_compat=True,
        refine_dir_weight=0.15, proposal_budget=8000, max_feat_dist=0.80),
    'EDGEPX_SAM3ONLY': dict(
        source_mode='sam3', source_budget=500, sam3_budget=500,
        da3_budget=0, target_maxpts=500, proposals='3pt',
        use_normals=True, use_context=False, use_type_compat=True,
        refine_dir_weight=0.15, proposal_budget=8000, max_feat_dist=0.80),
    'EDGEPX_2PT': dict(
        source_mode='da3+sam3', source_budget=500, sam3_budget=250,
        da3_budget=250, target_maxpts=500, proposals='2pt',
        use_normals=True, use_context=False, use_type_compat=True,
        refine_dir_weight=0.15, proposal_budget=8000, max_feat_dist=0.80),
    'EDGEPX_BOTH': dict(
        source_mode='da3+sam3', source_budget=500, sam3_budget=250,
        da3_budget=250, target_maxpts=500, proposals='both',
        use_normals=True, use_context=False, use_type_compat=True,
        refine_dir_weight=0.15, proposal_budget=8000, max_feat_dist=0.80),
    'EDGEPX_NONORM': dict(
        source_mode='da3+sam3', source_budget=500, sam3_budget=250,
        da3_budget=250, target_maxpts=500, proposals='3pt',
        use_normals=False, use_context=False, use_type_compat=True,
        refine_dir_weight=0.15, proposal_budget=8000, max_feat_dist=0.80),
    'EDGEPX_CONTEXT': dict(
        source_mode='da3+sam3', source_budget=500, sam3_budget=250,
        da3_budget=250, target_maxpts=500, proposals='3pt',
        use_normals=True, use_context=True, use_type_compat=True,
        refine_dir_weight=0.15, proposal_budget=8000, max_feat_dist=0.80),
    'EDGEPX_NO_DIRREF': dict(
        source_mode='da3+sam3', source_budget=500, sam3_budget=250,
        da3_budget=250, target_maxpts=500, proposals='3pt',
        use_normals=True, use_context=False, use_type_compat=True,
        refine_dir_weight=0.0, proposal_budget=8000, max_feat_dist=0.80),
}
ORDER = list(CONFIGS.keys())


def split_source_match_cfg(cfg):
    """Split one combined config into edge_points cfg and pair_match cfg."""
    ep_keys = {'source_mode', 'source_budget', 'sam3_budget', 'da3_budget',
               'target_maxpts', 'sam3_per_instance_cap', 'source_step',
               'target_step', 'src_resize', 'seed', 'max_side_normals',
               'border_margin_px', 'source_max_edges', 'nbr_radius',
               'sam3_boundary_near_px', 'da3_supplement_near_px'}
    ep = {k: v for k, v in cfg.items() if k in ep_keys}
    pm_keys = {'proposals', 'use_normals', 'use_context', 'use_type_compat',
               'refine_dir_weight', 'proposal_budget', 'max_feat_dist',
               'max_feat_dist_base', 'seed',
               'maxpts_s', 'maxpts_t', 'proposal_s', 'proposal_t',
               'nq_pairs', 'topk', 'n_corr', 'n_2pt_samples', 'quick_keep',
               'quick_stride', 'thr_quick', 'thr_quick_deg', 'thr', 'dir_thr',
               'scale_lo', 'scale_hi', 'refine_n', 'refine_iters',
               'type_compat_cost', 'min_proposal_support', 'sim_batch'}
    pm = {k: v for k, v in cfg.items() if k in pm_keys}
    return ep, pm
