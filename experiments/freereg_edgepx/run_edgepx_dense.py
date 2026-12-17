"""Formal EdgePX v2 runner: dense depth + normal maps + structural-change key
points + dual-branch mutual optimization, with frozen independent G0 gate.

No GT read in inference; GT only in separate evaluator. Each pair runs in a
fresh spawn worker (allowlist row), per-pair errors captured/partial sealed
saved, manifest/input/code hashes stored and verified by evaluator.
"""
from __future__ import annotations

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse, hashlib, json, multiprocessing as mp, sys, time, traceback
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_edgepx.configs_dense import CONFIGS, ORDER

ALLOW_KEYS = ('pair_id','scene','src','tgt','source_rgb','source_depth_da3',
              'target_raw_depth','source_pix_calib','target_pix_calib','hashes')
MIN_SUPPORT = 8
MAX_EVAL_HYPS = 25


def _sha256(path: Path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _md5(path: Path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _safe_row(row):
    return {k: row[k] for k in ALLOW_KEYS if k in row}


def _summary_obs(obs):
    keys = ['n_inview','visible_frac','nn08','nn10','nn15','nn25','nn_med',
            'geom_support','n_raw_hits','n_raw_unique','raw_strict','raw_wide',
            'raw_med_diff','rev_inview','rev_n_unique','rev_strict','rev_wide',
            'rev_med_diff','score']
    return {k: obs.get(k) for k in keys if k in obs}


def _convert_corr(c, src_map, adjusted=False):
    cc = dict(c)
    ps = list(c.get('pix_s', [0, 0])); pt = list(c.get('pix_t', [0, 0]))
    ps_rgb = src_map(ps) if callable(src_map) else [float(ps[0]) * src_map[0], float(ps[1]) * src_map[1]]
    cc['pix_s'] = [float(ps_rgb[0]), float(ps_rgb[1])]
    cc['pix_t'] = [float(pt[0]), float(pt[1])]
    cc['pix_s_dense'] = [float(ps[0]), float(ps[1])]
    cc['adjusted'] = bool(adjusted)
    if 's_label' not in cc:
        cc['s_label'] = f"S{int(c.get('s_idx', -1))}"
    if 't_label' not in cc:
        cc['t_label'] = f"T{int(c.get('t_idx', -1))}"
    return cc




def _revalidate_corr(cc, T, pos_thr=0.15, dir_thr=25.0, type_cost_max=0.35):
    """Verify a correspondence under pose T and refresh dist/angle fields."""
    from experiments.freereg_edgepx.pair_match import TYPE_COST
    T = np.asarray(T, float)
    sR = T[:3, :3]
    s = max(float(np.linalg.det(sR)) ** (1.0 / 3.0), 1e-9)
    R = sR / s
    xs = np.asarray(cc.get('xs', [np.nan] * 3), float)
    xt = np.asarray(cc.get('xt', [np.nan] * 3), float)
    ds = np.asarray(cc.get('dir_s', [np.nan] * 3), float)
    dt = np.asarray(cc.get('dir_t', [np.nan] * 3), float)
    if not (np.isfinite(xs).all() and np.isfinite(xt).all()):
        return None
    d = float(np.linalg.norm((xs @ T[:3, :3].T + T[:3, 3]) - xt))
    if not np.isfinite(d) or d > float(pos_thr):
        return None
    if np.isfinite(ds).all() and np.isfinite(dt).all():
        ns, nt = np.linalg.norm(ds), np.linalg.norm(dt)
        if ns > 1e-9 and nt > 1e-9:
            Ru = R @ (ds / ns)
            ang = float(np.degrees(np.arccos(np.clip(
                abs(float(Ru @ (dt / nt))), 0, 1))))
        else:
            ang = 180.0
    else:
        ang = 180.0
    if not np.isfinite(ang) or ang > float(dir_thr):
        return None
    def _tid(t):
        q = str(t)
        return 0 if q == 'B' else (1 if q == 'C' else 2)
    if 'type_s' in cc and 'type_t' in cc:
        if float(TYPE_COST[_tid(cc['type_s']), _tid(cc['type_t'])]) > float(type_cost_max) + 1e-9:
            return None
    out = dict(cc)
    out['dist'] = d
    out['angle_deg'] = ang
    out['revalidated'] = True
    return out


def run_one(args):
    cfg_name, row, idx = args
    t_start = time.time(); pid_label = row.get('pair_id', f'idx{idx}')
    try:
        from experiments.freereg_edgepx.configs_dense import CONFIGS
        from experiments.freereg_edgepx import dense_points as DP, pair_match as PM
        from experiments.freereg_edgepx import mutual as MU
        from experiments.freereg_arch import data_io, state_clean as SC, acceptance as AC
        cfg = CONFIGS[cfg_name]
        scene, src_id, tgt_id = row['scene'], row['src'], row['tgt']
        dense_src_path = ROOT / 'data/scannet' / scene / 'query' / f'{src_id}.dense.depth.png'
        dense_tgt_path = ROOT / 'data/scannet' / scene / 'query' / f'{tgt_id}.dense.depth.png'
        mask_dir = ROOT / 'output/freereg_arch/source_masks' / scene / src_id
        input_hashes = {}
        for k, p in (('source_rgb', Path(row['source_rgb'])),
                     ('source_depth_da3', Path(row['source_depth_da3'])),
                     ('target_raw_depth', Path(row['target_raw_depth'])),
                     ('dense_src', dense_src_path), ('dense_tgt', dense_tgt_path),
                     ('source_masks', mask_dir / 'sam3_masks.npz'),
                     ('source_meta', mask_dir / 'sam3_meta.json'),
                     ('rgb_calib', Path(row['source_pix_calib'])),
                     ('dpt_calib', Path(row['target_pix_calib']))):
            input_hashes[k] = _md5(p)
        # verify manifest-hashed fields (dense hashes recorded, not legacy)
        for k in ('source_rgb', 'source_depth_da3', 'target_raw_depth'):
            if row.get('hashes', {}).get(k) and input_hashes[k] != row['hashes'][k]:
                raise ValueError(f'input hash mismatch {k}')
        t0 = time.time()
        assets = data_io.load_pair_assets(row, view_ns='edgepx2')
        # Per-frame provided dense depth maps for both sides; holes -> +inf,
        # no depth-plane reconstruction (user requirement).
        Ds_inf, vs = DP.load_dense_depth(dense_src_path)
        Dt_dense, vt = DP.load_dense_depth(dense_tgt_path)
        t_load = time.time() - t0
        K = assets['Kt']       # dense camera intrinsics for both dense grids
        Ks_use = assets['Kt']  # source dense-key grid uses Kd (640x480)
        instances = SC.select_instances(assets['meta'], assets['masks'])
        source_mode = cfg.get('source_mode', 'dense+sam3')
        # build dense clouds/maps
        t1 = time.time()
        if source_mode == 'dense':
            smaps = DP.dense_structure_maps(Ds_inf, Ks_use, cfg['dense_cfg'])
            skeys = DP.extract_dense_keys(
                smaps, Ks_use,
                dict(cfg['dense_cfg'], max_dense_keys=cfg['dense_cfg'].get('source_dense_max', 90)),
                source_kind='dense_key')
            src = DP._package(skeys, max_side=3)
            s_info = dict(source_time_s=time.time()-t1, n_points=len(skeys),
                          n_sam3=0, n_dense=len(skeys),
                          n_edges_B=int(smaps['B'].sum()), n_edges_C=int(smaps['C'].sum()),
                          n_skeleton=int(smaps['skel'].sum()), n_instances=0)
            assert all(str(x) != 'sam3_contour' for x in src.get('SRC_KIND', []))
        else:
            src, s_info, smaps = DP.build_dense_source_cloud(
                assets, Ds_inf, instances, Ks_use, cfg['dense_cfg'])
        tgt, t_info, tmaps = DP.build_dense_target_cloud(
            assets, Dt_dense, K, cfg['dense_cfg'])
        t_clouds = time.time() - t1
        if len(src['P']) < 3 or len(tgt['P']) < 3:
            raise RuntimeError('too few key points: %d/%d' % (len(src['P']), len(tgt['P'])))

        # independent witness (same frozen P0 witness construction)
        tw0 = time.time()
        obj = [x for x in instances if x['prompt'] in SC.SOURCE_OBJECTS]
        P_src = SC.source_boundary_points(
            assets['meta'], assets['masks'], assets['Ds'], assets['Ks'],
            instances=obj, max_points=12000, per_mask_cap=2000)
        base_skel = assets['base']['edge_info']['skeleton']
        witness = AC.prepare_witness(P_src, assets['raw_holdout'], base_skel,
                                     assets['Kt'], Ds=assets['Ds'], Ks=assets['Ks'])
        t_witness = time.time() - tw0

        # initial matching
        tm0 = time.time()
        mcfg = dict(cfg['match_cfg'])
        mcfg.update(maxpts_s=len(src['P']), maxpts_t=len(tgt['P']),
                    proposal_s=min(len(src['P']), int(mcfg.get('proposal_s', 180))),
                    proposal_t=min(len(tgt['P']), int(mcfg.get('proposal_t', 140))))
        mres = PM.match_clouds(src, tgt, mcfg)
        t_match = time.time() - tm0
        # Calibrated mapping source dense-plane pixel (Kt=Kd, 640x480) ->
        # source RGB pixel (Ks, 1296x968) using ray direction relation
        # (NOT naive resolution scaling).
        Krgb = np.asarray(assets['Ks'], float)
        Kd = np.asarray(K, float)
        def src_map(ps):
            xn = (float(ps[0]) - Kd[0, 2]) / Kd[0, 0]
            yn = (float(ps[1]) - Kd[1, 2]) / Kd[1, 1]
            return [float(Krgb[0, 0] * xn + Krgb[0, 2]),
                    float(Krgb[1, 1] * yn + Krgb[1, 2])]
        src_scale = src_map

        # gate helper
        def eval_gate(T):
            obs = AC.evaluate_pose_observation(T, witness, K)
            g = AC.evaluate_gate(obs, variant='full', cv=None, require_cv=False)
            return dict(pass_=bool(g['pass_']), score=float(g['score']),
                        obs=_summary_obs(obs), reasons=list(g['reasons']),
                        components=g.get('components', {}))

        tg0 = time.time()
        hyps = mres.get('hypotheses', [])[:MAX_EVAL_HYPS]
        evals = []
        for hi, h in enumerate(hyps):
            g = eval_gate(h['T'])
            nsup = int(h['n_pairs'])
            sup_ok = nsup >= MIN_SUPPORT
            evals.append(dict(
                source='initial', idx=hi, T=h['T'], C=np.eye(4),
                s=float(h['s']), n_pairs=nsup, median_d=float(h['median_d']),
                mean_dir_deg=float(h['mean_dir_deg']),
                quick_score=int(h.get('quick_score', 0)),
                gate_score=g['score'], pass_obs=g['pass_'], gate_pass=bool(g['pass_'] and sup_ok),
                support_ok=sup_ok, reasons=g['reasons'] + ([] if sup_ok else ['low_edge_support']),
                obs=g['obs'], matches=h['matches'],
            ))
        passing = [e for e in evals if e['gate_pass']]
        accepted0 = max(passing, key=lambda e: (e['gate_score'], e['n_pairs'])) if passing else None
        top_gate0 = max(evals, key=lambda e: (e['gate_score'], e['n_pairs'])) if evals else None
        top_inl0 = max(evals, key=lambda e: (e['n_pairs'], -e['mean_dir_deg'], -e['median_d'])) if evals else None
        t_init_gate = time.time() - tg0

        # mutual optimization rounds on seed (accepted if exists else top_gate)
        tmut0 = time.time()
        mutual_res = None; mutual_log = []
        rounds = int(cfg.get('mutual_cfg', {}).get('rounds', 0))
        if rounds > 0 and top_gate0 is not None:
            seed = accepted0 if accepted0 is not None else top_gate0
            T_seed = seed['T']
            # anchor correspondences in dense source-pixel coordinates
            init_corrs = [dict(c) for c in seed['matches']]
            gate_seed = eval_gate(T_seed)
            gseed_obj = dict(pass_=gate_seed['pass_'], score=gate_seed['score'],
                             obs=gate_seed['obs'], reasons=gate_seed['reasons'])
            mut_instances = instances if source_mode != 'dense' else None
            src_side = MU.StructureSide(smaps, Ks_use, instances=mut_instances,
                                        is_source=True, cloud=src, use_events=True,
                                        dense_cfg=cfg['dense_cfg'])
            tgt_side = MU.StructureSide(tmaps, K, instances=None,
                                        is_source=False, cloud=tgt, use_events=True,
                                        dense_cfg=cfg['dense_cfg'])
            if source_mode == 'dense':
                assert all(not bool((e or {}).get('is_sam3'))
                           for e in (src_side.events or []))

            def gate_cb(T):
                gg = eval_gate(T)
                return dict(pass_=gg['pass_'], score=gg['score'],
                            obs=gg['obs'], reasons=gg['reasons'])
            mres_opt = MU.mutual_optimize(
                src, tgt, T_seed, smaps, tmaps, src_side, tgt_side, K, Ks_use,
                cfg=cfg.get('mutual_cfg', {}), eval_gate_fn=gate_cb,
                min_support=MIN_SUPPORT, init_corrs=init_corrs,
                init_accepted=bool(seed is accepted0))
            # convert mutual correspondences (source DA3 pix already RGB grid)
            raw_mcorrs = list(mres_opt['corrs'])
            mcorrs = [_convert_corr(c, src_scale,
                                    adjusted=bool(c.get('adjusted', True)))
                      for c in raw_mcorrs]
            # Re-validate ALL final correspondences under the mutual candidate pose
            # (position <= thr, undirected tangent <= dir_thr, type compat), then
            # merge non-conflicting initial seed correspondences ONLY if they pass
            # the same revalidation, enforcing 1-1 on both sides.
            mut_valid = []
            for cc in mcorrs:
                rv = _revalidate_corr(cc, mres_opt['T'])
                if rv is not None:
                    # preserve source: mutual adjusted vs initial anchor kept
                    rv['corr_origin'] = cc.get('corr_origin') or (
                        'mutual' if cc.get('adjusted', True) else 'initial_kept')
                    mut_valid.append(rv)
            used_s = set(); used_t = set(); final_corrs = []
            def _keys(cc):
                ks = cc.get('s_label'); kt = cc.get('t_label')
                if ks is None:
                    ks = ('pxs', round(float(cc['pix_s'][0]), 1), round(float(cc['pix_s'][1]), 1))
                if kt is None:
                    kt = ('pxt', round(float(cc['pix_t'][0]), 1), round(float(cc['pix_t'][1]), 1))
                return ks, kt
            for cc in sorted(mut_valid, key=lambda z: z['dist']):
                ks, kt = _keys(cc)
                if ks in used_s or kt in used_t:
                    continue
                used_s.add(ks); used_t.add(kt); final_corrs.append(cc)
            # initial seed index sets occupied by accepted mutual correspondences
            for c in raw_mcorrs:
                if c.get('s_orig_idx') is not None:
                    used_s.add(int(c['s_orig_idx']))
                if c.get('s_idx', -1) >= 0:
                    used_s.add(int(c['s_idx']))
                if c.get('t_idx', -1) >= 0:
                    used_t.add(int(c['t_idx']))
            n_kept = 0; n_kept_rejected = 0
            for c in sorted(seed['matches'], key=lambda z: float(z.get('dist', 99.0))):
                si = int(c.get('s_idx', -1)); ti = int(c.get('t_idx', -1))
                if si in used_s or ti in used_t:
                    continue
                cc = _convert_corr(c, src_scale, adjusted=False)
                rv = _revalidate_corr(cc, mres_opt['T'])
                if rv is None:
                    n_kept_rejected += 1
                    continue
                ks, kt = _keys(rv)
                if ks in used_s or kt in used_t:
                    continue
                used_s.add(si); used_s.add(ks); used_t.add(ti); used_t.add(kt)
                rv['corr_origin'] = 'initial_kept'
                rv['kept_initial'] = True
                final_corrs.append(rv); n_kept += 1
            mcorrs = final_corrs
            mres_opt['n_mutual_pairs'] = sum(1 for c in mut_valid
                                              if c.get('corr_origin') == 'mutual')
            mres_opt['n_anchor_kept'] = sum(1 for c in mut_valid
                                            if c.get('corr_origin') == 'initial_kept')
            mres_opt['n_kept_initial'] = n_kept
            mres_opt['n_kept_rejected'] = n_kept_rejected
            mutual_res = mres_opt
            mutual_log = []
            for r in mres_opt['log']:
                r2 = dict(r)
                r2.pop('T', None); r2.pop('corrs', None)
                mutual_log.append(r2)
        t_mutual = time.time() - tmut0

        # Build final selections
        def _pack(T, g, matches, source_tag, n_pairs=None, median_d=None, mean_dir=None):
            return dict(T=np.asarray(T, float).tolist(), s=None, n_pairs=int(n_pairs if n_pairs is not None else len(matches)),
                        median_d=median_d, mean_dir_deg=mean_dir,
                        gate_score=float(g['score']), gate_pass=bool(g['pass_']),
                        reasons=list(g['reasons']), obs=g['obs'],
                        correspondences=matches, source=source_tag)

        # accepted: mutual accepted result if any, else initial accepted
        if mutual_res is not None and mutual_res['changed'] and mutual_res['accepted']:
            gfin = mutual_res['gate']
            matches = mcorrs
            accepted = _pack(mutual_res['T'], gfin, matches, 'mutual', n_pairs=len(matches))
        elif accepted0 is not None:
            matches0 = [_convert_corr(c, src_scale, adjusted=False) for c in accepted0['matches']]
            g0 = eval_gate(accepted0['T'])
            accepted = _pack(accepted0['T'], g0, matches0, 'initial',
                             n_pairs=accepted0['n_pairs'], median_d=accepted0['median_d'],
                             mean_dir=accepted0['mean_dir_deg'])
        else:
            accepted = None

        # top_gate diagnostic: max gate score among initial hyps + mutual rounds/accepted
        tg_candidates = []
        if top_gate0 is not None:
            g0 = eval_gate(top_gate0['T'])
            tg_candidates.append(('initial', g0['score'], top_gate0['T'], g0,
                                  [_convert_corr(c, src_scale, False) for c in top_gate0['matches']],
                                  top_gate0['n_pairs'], top_gate0['median_d'], top_gate0['mean_dir_deg']))
        if mutual_res is not None and mutual_res['changed']:
            gm = eval_gate(mutual_res['T'])
            tg_candidates.append(('mutual', gm['score'], mutual_res['T'], gm,
                                  mcorrs, len(mcorrs), None, None))
        top_gate_sel = max(tg_candidates, key=lambda z: z[1]) if tg_candidates else None
        top_gate = (_pack(top_gate_sel[2], top_gate_sel[3], top_gate_sel[4], top_gate_sel[0],
                          n_pairs=top_gate_sel[5], median_d=top_gate_sel[6],
                          mean_dir=top_gate_sel[7]) if top_gate_sel else None)

        # top_inl diagnostic: best support among initial top_inl and mutual matches
        tin_candidates = []
        if top_inl0 is not None:
            g0 = eval_gate(top_inl0['T'])
            tin_candidates.append(('initial', top_inl0['n_pairs'], top_inl0['T'], g0,
                                   [_convert_corr(c, src_scale, False) for c in top_inl0['matches']],
                                   top_inl0['median_d'], top_inl0['mean_dir_deg']))
        if mutual_res is not None and mutual_res['changed'] and len(mcorrs) > 0:
            gm = eval_gate(mutual_res['T'])
            tin_candidates.append(('mutual', len(mcorrs), mutual_res['T'], gm, mcorrs,
                                   None, None))
        top_inl_sel = max(tin_candidates, key=lambda z: z[1]) if tin_candidates else None
        top_inl = (_pack(top_inl_sel[2], top_inl_sel[3], top_inl_sel[4], top_inl_sel[0],
                         n_pairs=top_inl_sel[1], median_d=top_inl_sel[5],
                         mean_dir=top_inl_sel[6]) if top_inl_sel else None)

        hyp_log = [dict(idx=e['idx'], source=e['source'], n_pairs=e['n_pairs'],
                        median_d=e['median_d'], mean_dir_deg=e['mean_dir_deg'],
                        quick_score=e['quick_score'], gate_score=e['gate_score'],
                        gate_pass=e['gate_pass'], pass_obs=e['pass_obs'],
                        support_ok=e['support_ok'], reasons=e['reasons'],
                        obs=e['obs']) for e in evals]
        t_total = time.time() - t_start
        return dict(
            pair_id=pid_label, scene=scene, config=cfg_name, idx=int(idx),
            worker_pid=int(os.getpid()),
            has_pose=bool(accepted is not None),
            accepted_selection=('accepted' if accepted is not None else None),
            selections=dict(accepted=accepted, top_gate=top_gate, top_inl=top_inl),
            hypotheses=hyp_log, n_hyp_evaluated=len(evals),
            n_gate_pass=len(passing),
            mutual_log=mutual_log,
            mutual_summary=dict(
                rounds=rounds,
                changed=bool(mutual_res['changed']) if mutual_res else False,
                accepted=bool(mutual_res['changed'] and mutual_res['accepted']) if mutual_res else False,
                n_corr=len(mutual_res['corrs']) if mutual_res else 0,
                committed_accepted=bool(mutual_res is not None and mutual_res['changed'] and
                    mutual_res['accepted']),
                n_new_src_proposed=int(sum((r.get('info', {}) or {}).get('n_new_src', 0) or 0
                                           for r in (mutual_res['log'] if mutual_res else []))),
                n_new_tgt_proposed=int(sum((r.get('info', {}) or {}).get('n_new_tgt', 0) or 0
                                           for r in (mutual_res['log'] if mutual_res else []))),
                n_new_src=int(sum(int(r.get('added_src_state', 0) or 0)
                                  for r in (mutual_res['log'] if mutual_res else [])
                                  if r.get('committed'))),
                n_new_tgt=int(sum(int(r.get('added_tgt_state', 0) or 0)
                                  for r in (mutual_res['log'] if mutual_res else [])
                                  if r.get('committed'))),
                n_rounds_logged=len(mutual_res['log']) if mutual_res else 0,
                n_mutual_pairs=int(mutual_res.get('n_mutual_pairs', 0)) if (mutual_res and mutual_res.get('changed')) else 0,
                n_anchor_kept=int(mutual_res.get('n_anchor_kept', 0)) if (mutual_res and mutual_res.get('changed')) else 0,
                n_kept_initial=int(mutual_res.get('n_kept_initial', 0)) if (mutual_res and mutual_res.get('changed')) else 0,
                n_kept_rejected=int(mutual_res.get('n_kept_rejected', 0)) if (mutual_res and mutual_res.get('changed')) else 0,
            ),
            seed_source=('accepted' if (accepted0 is not None) else 'top_gate'),
            input_hashes=input_hashes,
            match_stats=mres.get('stats', {}),
            source_info=dict(s_info), target_info=dict(t_info),
            dense_info=dict(
                source_depth='provided source dense.depth.png (Kt grid, holes=+inf); source RGB/SAM3 for key structure',
                target_depth='provided target dense.depth.png (Kt grid, holes=+inf)',
                src_valid_frac=float(np.isfinite(Ds_inf).mean()),
                tgt_valid_frac=float(vt.mean()),
                src_invalid_inf=float(np.isinf(Ds_inf).mean()),
                tgt_invalid_inf=float(np.isinf(Dt_dense).mean()),
                gate_caveat='target dense.depth.png is a completed map; raw_holdout overlap not guaranteed independent'),
            timings=dict(
                input_load_time_s=float(t_load),
                base_time_s=float(assets.get('base_time_s', 0.0)),
                source_time_s=float(s_info.get('source_time_s', 0.0)),
                target_time_s=float(t_info.get('target_time_s', 0.0)),
                dense_key_time_s=float(t_clouds),
                witness_time_s=float(t_witness),
                match_time_s=float(t_match),
                gate_eval_time_s=float(t_init_gate),
                mutual_time_s=float(t_mutual),
                worker_total_time_s=float(t_total),
            ),
            pair_total_time_s=float(t_total),
            gate_version='G0_obs_full+G_support%d' % MIN_SUPPORT,
            min_support=MIN_SUPPORT, error=None,
        )
    except Exception as e:
        return dict(pair_id=pid_label, scene=row.get('scene', '?'), config=cfg_name,
                    idx=int(idx), worker_pid=int(os.getpid()),
                    has_pose=False, accepted_selection=None,
                    selections=dict(accepted=None, top_gate=None, top_inl=None),
                    hypotheses=[], n_hyp_evaluated=0, n_gate_pass=0,
                    mutual_log=[], mutual_summary={}, seed_source=None,
                    input_hashes={}, match_stats={}, source_info={},
                    target_info={}, dense_info={},
                    timings=dict(worker_total_time_s=float(time.time()-t_start)),
                    pair_total_time_s=float(time.time()-t_start),
                    gate_version='G0_obs_full+G_support%d' % MIN_SUPPORT,
                    min_support=MIN_SUPPORT,
                    error=f'{type(e).__name__}: {e}\n{traceback.format_exc()}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='scannet')
    ap.add_argument('--split', default='dev24')
    ap.add_argument('--config', default='EDGEPX2_MAIN')
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--indices', default=None)
    args = ap.parse_args()
    if args.manifest is None:
        args.manifest = str(ROOT / f'output/freereg_arch/manifests/scannet_{args.split}.json')
    manifest = json.load(open(args.manifest)); pairs = manifest['pairs']
    idxs = ([int(x) for x in args.indices.split(',')] if args.indices else list(range(len(pairs))))
    cfg = CONFIGS[args.config]
    code_files = [Path(__file__).resolve(),
                  ROOT/'experiments/freereg_edgepx/configs_dense.py',
                  ROOT/'experiments/freereg_edgepx/dense_points.py',
                  ROOT/'experiments/freereg_edgepx/mutual.py',
                  ROOT/'experiments/freereg_edgepx/pair_match.py',
                  ROOT/'experiments/freereg_edgepx/eval_edgepx.py',
                  ROOT/'experiments/freereg_arch/acceptance.py',
                  ROOT/'experiments/freereg_arch/state_clean.py',
                  ROOT/'experiments/freereg_arch/data_io.py',
                  ROOT/'experiments/freereg_arch/struct_match.py',
                  ROOT/'experiments/freereg_biedge/edge_depth_v2.py',
                  ROOT/'experiments/freereg_biedge/depth_plane_target.py',
                  ROOT/'experiments/freereg_biedge/baseline_fixes.py',
                  ROOT/'experiments/freereg_biedge/eval_protocol.py',
                  ROOT/'experiments/freereg_multiedge/common.py',
                  ROOT/'experiments/freereg_multiedge/creases.py',
                  ROOT/'experiments/freereg_multiedge/e64_clean.py']
    code_hashes = {str(p.relative_to(ROOT)): _sha256(p) for p in code_files}
    t0 = time.time(); jobs = [(args.config, _safe_row(pairs[i]), i) for i in idxs]
    records = {}
    ctx = mp.get_context('spawn')
    out_path = args.out or str(ROOT / f'output/freereg_edgepx/formal_v2/{args.split}_{args.config}.json')
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    def _write(complete):
        ordered = [records[k] for k in sorted(records)]
        sealed = dict(dataset=args.dataset, split=args.split, config=args.config,
                      config_values=cfg, manifest_path=args.manifest,
                      manifest_md5=hashlib.md5(Path(args.manifest).read_bytes()).hexdigest(),
                      code_hashes=code_hashes, min_support=MIN_SUPPORT,
                      gate_version='G0_obs_full+G_support%d' % MIN_SUPPORT,
                      gate_caveat=('target dense.depth.png is a completed map; '
                                   'raw_holdout witness may overlap with completion input; '
                                   'frozen gate is an acceptance selector, not an independent holdout'),
                      source_protocol='source RGB + SAM3 masks + provided dense.depth.png (Kt, holes=+inf)',
                      target_protocol='provided dense.depth.png (Kt, holes=+inf)',
                      created_ns=time.time_ns(), wall_time_s=time.time()-t0,
                      n_pairs=len(pairs), n_jobs_requested=len(idxs),
                      complete=bool(complete), isolation='spawn+maxtasksperchild=1',
                      env_threads={k: os.environ.get(k) for k in
                                   ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
                      records=ordered)
        with open(out_path, 'w') as f: json.dump(sealed, f)
        return sealed

    try:
        pool = ctx.Pool(args.jobs, maxtasksperchild=1)
        try:
            for rec in pool.imap_unordered(run_one, jobs):
                records[rec['pair_id']] = rec
                print(rec['pair_id'], 'pose', rec['has_pose'], 'npass', rec['n_gate_pass'],
                      'mutual', rec.get('mutual_summary', {}).get('accepted'),
                      'err', bool(rec.get('error')), 't', round(rec['pair_total_time_s'],2), flush=True)
                _write(False)
        finally:
            pool.close(); pool.join()
    finally:
        sealed = _write(len(records) == len(idxs))
        print('saved', out_path, 'n', len(records), 'complete', sealed['complete'],
              'wall', round(time.time()-t0, 2))


if __name__ == '__main__':
    main()
