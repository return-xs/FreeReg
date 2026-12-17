"""Formal coarse-pose runner: image side SAM3+DA3 key edges vs point-cloud
side pipeline_flow-style native structure. No GT at inference; GT only offline
in eval_coarsepose.py. Code+input hashes sealed and verified.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, hashlib, json, multiprocessing as mp, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_coarsepose.configs import CONFIGS, ORDER

ALLOW_KEYS = ('pair_id','scene','src','tgt','source_rgb','source_depth_da3',
              'target_raw_depth','source_pix_calib','target_pix_calib','hashes')
MIN_SUPPORT = 8
MAX_EVAL_HYPS = 40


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


def _convert_corr(c):
    cc = dict(c)
    if 's_label' not in cc:
        cc['s_label'] = f"S{int(c.get('s_idx', -1))}"
    if 't_label' not in cc:
        cc['t_label'] = f"T{int(c.get('t_idx', -1))}"
    cc['pix_s'] = [float(c.get('pix_s', [0, 0])[0]), float(c.get('pix_s', [0, 0])[1])]
    cc['pix_t'] = [float(c.get('pix_t', [0, 0])[0]), float(c.get('pix_t', [0, 0])[1])]
    return cc



def _invert_sim(T):
    T = np.asarray(T, float)
    s = max(float(np.linalg.det(T[:3, :3])) ** (1.0 / 3.0), 1e-9)
    R = T[:3, :3] / s; t = T[:3, 3]
    Ti = np.eye(4); Ti[:3, :3] = R.T / s; Ti[:3, 3] = -R.T @ t / s
    return Ti


def _depth_consistency(T, src_pts, Ds, vs, Ks, Dt, vt, Kt, rev_pts,
                       src_P=None, tgt_P=None, dt_tgt=None, dt_src=None):
    """No-GT geometric validation using dense depth maps on both sides:
    forward source DA3 dense depth sample -> target dense depth;
    reverse target dense cloud sample -> source DA3 depth;
    plus cross-modal structural-edge alignment distances."""
    P = np.asarray(src_pts, float)
    T = np.asarray(T, float)
    s = max(float(np.linalg.det(T[:3, :3])) ** (1.0 / 3.0), 1e-9)
    R = T[:3, :3] / s; t = T[:3, 3]
    Y = s * (P @ R.T) + t
    z = Y[:, 2]
    uv = Y @ Kt.T
    u = uv[:, 0] / np.maximum(z, 1e-9); v = uv[:, 1] / np.maximum(z, 1e-9)
    ok = (z > 0.1) & (u >= 0) & (u < Dt.shape[1] - 0.5) & (v >= 0) & (v < Dt.shape[0] - 0.5)
    fwd = dict(strict=0.0, wide=0.0, inview=float(ok.mean()), n_ok=0, med=99.0)
    if int(ok.sum()) >= 5:
        ui = np.round(u[ok]).astype(int); vi = np.round(v[ok]).astype(int)
        dd = Dt[vi, ui]; vv = vt[vi, ui]; zz = z[ok]; sel = vv
        if int(sel.sum()) >= 5:
            diff = np.abs(zz[sel] - dd[sel])
            pixkey = vi[sel].astype(np.int64) * int(Dt.shape[1]) + ui[sel].astype(np.int64)
            n_uniq = int(len(np.unique(pixkey)))
            fwd = dict(strict=float(np.mean(diff <= np.maximum(0.08, 0.05 * dd[sel]))),
                       wide=float(np.mean(diff <= np.maximum(0.18, 0.12 * dd[sel]))),
                       inview=float(ok.mean()), n_ok=int(sel.sum()),
                       uniq=n_uniq, uniq_ratio=float(n_uniq / max(int(sel.sum()), 1)),
                       med=float(np.median(diff)))
    Ti = _invert_sim(T)
    Yr = rev_pts @ Ti[:3, :3].T + Ti[:3, 3]
    zr = Yr[:, 2]
    uvr = Yr @ Ks.T
    ur = uvr[:, 0] / np.maximum(zr, 1e-9); vr = uvr[:, 1] / np.maximum(zr, 1e-9)
    ok2 = (zr > 0.1) & (ur >= 0) & (ur < Ds.shape[1] - 0.5) & (vr >= 0) & (vr < Ds.shape[0] - 0.5)
    rev = dict(strict=0.0, wide=0.0, inview=float(ok2.mean()), n_ok=0, med=99.0)
    if int(ok2.sum()) >= 5:
        ui = np.round(ur[ok2]).astype(int); vi = np.round(vr[ok2]).astype(int)
        dd = Ds[vi, ui]; vv = vs[vi, ui]; zz = zr[ok2]; sel = vv
        if int(sel.sum()) >= 5:
            diff = np.abs(zz[sel] - dd[sel])
            pixkey = vi[sel].astype(np.int64) * int(Ds.shape[1]) + ui[sel].astype(np.int64)
            n_uniq = int(len(np.unique(pixkey)))
            rev = dict(strict=float(np.mean(diff <= np.maximum(0.10, 0.08 * dd[sel]))),
                       wide=float(np.mean(diff <= np.maximum(0.25, 0.18 * dd[sel]))),
                       inview=float(ok2.mean()), n_ok=int(sel.sum()),
                       uniq=n_uniq, uniq_ratio=float(n_uniq / max(int(sel.sum()), 1)),
                       med=float(np.median(diff)))
    edge_f = 0.0; edge_r = 0.0; n_ef = 0; n_er = 0
    if src_P is not None and tgt_P is not None and dt_tgt is not None and dt_src is not None:
        SP = np.asarray(src_P, float)
        Yf = s * (SP @ R.T) + t
        zf = Yf[:, 2]; uvf = Yf @ Kt.T
        uf = uvf[:, 0] / np.maximum(zf, 1e-9); vf = uvf[:, 1] / np.maximum(zf, 1e-9)
        okf = (zf > 0.1) & (uf >= 0) & (uf < dt_tgt.shape[1] - 0.5) & (vf >= 0) & (vf < dt_tgt.shape[0] - 0.5)
        if int(okf.sum()) >= 5:
            ui = np.round(uf[okf]).astype(int); vi = np.round(vf[okf]).astype(int)
            de = dt_tgt[vi, ui]
            edge_f = float(np.mean(de <= 4.0)); n_ef = int(okf.sum())
        TP = np.asarray(tgt_P, float)
        Yr = TP @ Ti[:3, :3].T + Ti[:3, 3]
        zr = Yr[:, 2]; uvr = Yr @ Ks.T
        ur = uvr[:, 0] / np.maximum(zr, 1e-9); vr = uvr[:, 1] / np.maximum(zr, 1e-9)
        oks = (zr > 0.1) & (ur >= 0) & (ur < dt_src.shape[1] - 0.5) & (vr >= 0) & (vr < dt_src.shape[0] - 0.5)
        if int(oks.sum()) >= 5:
            ui = np.round(ur[oks]).astype(int); vi = np.round(vr[oks]).astype(int)
            de = dt_src[vi, ui]
            edge_r = float(np.mean(de <= 8.0)); n_er = int(oks.sum())
    base_score = 0.35 * fwd['strict'] + 0.20 * fwd['wide'] + 0.35 * rev['strict'] + 0.10 * rev['wide']
    score = 0.70 * base_score + 0.15 * edge_f + 0.15 * edge_r
    val_pass = bool(base_score >= 0.55 and fwd['strict'] >= 0.40 and fwd['wide'] >= 0.65 and
                    rev['strict'] >= 0.55 and fwd['n_ok'] >= 15 and rev['n_ok'] >= 20 and
                    fwd.get('inview', 0.0) >= 0.30 and rev.get('inview', 0.0) >= 0.25 and
                    fwd.get('uniq', 0) >= 80 and rev.get('uniq', 0) >= 80 and
                    edge_f >= 0.12 and edge_r >= 0.12)
    return dict(score=float(score), base_score=float(base_score), fwd=fwd, rev=rev,
                edge_f=float(edge_f), edge_r=float(edge_r), n_edge_f=int(n_ef), n_edge_r=int(n_er),
                pass_=val_pass)


def run_one(args):
    cfg_name, row, idx = args
    t_start = time.time(); pid_label = row.get('pair_id', f'idx{idx}')
    try:
        from experiments.freereg_coarsepose.configs import CONFIGS
        from experiments.freereg_coarsepose import image_struct as IS, cloud_struct as CS
        from experiments.freereg_coarsepose import pair_match as PM
        from experiments.freereg_edgepx import dense_points as DP
        from experiments.freereg_arch import data_io, state_clean as SC, acceptance as AC
        cfg = CONFIGS[cfg_name]
        if cfg.get('target_cloud', 'grid') == 'region':
            from experiments.freereg_coarsepose import cloud_struct_region as CSR
        scene, src_id, tgt_id = row['scene'], row['src'], row['tgt']
        dense_tgt_path = ROOT / 'data/scannet' / scene / 'query' / f'{tgt_id}.dense.depth.png'
        mask_dir = ROOT / 'output/freereg_coarsepose/sam3' / scene / src_id
        input_hashes = {}
        for k, p in (('source_rgb', Path(row['source_rgb'])),
                     ('source_depth_da3', Path(row['source_depth_da3'])),
                     ('target_raw_depth', Path(row['target_raw_depth'])),
                     ('dense_tgt', dense_tgt_path),
                     ('rgb_calib', Path(row['source_pix_calib'])),
                     ('dpt_calib', Path(row['target_pix_calib'])),
                     ('sam3_key_masks', mask_dir / 'sam3_masks.npz'),
                     ('sam3_key_meta', mask_dir / 'sam3_meta.json')):
            input_hashes[k] = _md5(p)
        for k in ('source_rgb', 'source_depth_da3', 'target_raw_depth'):
            if row.get('hashes', {}).get(k) and input_hashes[k] != row['hashes'][k]:
                raise ValueError(f'input hash mismatch {k}')

        t0 = time.time()
        assets = data_io.load_pair_assets(row, view_ns='coarse')
        t_load = time.time() - t0
        K = assets['Kt']

        # image side: SAM3+DA3 only
        src, s_info, smaps = IS.build_image_cloud(assets, scene, src_id, cfg['image_cfg'])
        # point-cloud side: dense depth (holes=+inf) or native raw sparse depth
        if cfg.get('target_input', 'dense') == 'dense':
            Dt_inf, vt = DP.load_dense_depth(dense_tgt_path)
            target_depth = Dt_inf
            tgt_mode = 'dense'
        else:
            raw = assets['raw']
            target_depth = np.where(np.isfinite(raw) & (raw > 0.1), raw, np.inf)
            vt = np.isfinite(target_depth)
            tgt_mode = 'raw'
        if cfg.get('target_cloud', 'grid') == 'region':
            tgt, t_info, tmaps = CSR.build_target_cloud_region(
                assets, target_depth, cfg['target_cfg'], target_mode=tgt_mode)
        else:
            tgt, t_info, tmaps = CS.build_target_cloud(assets, target_depth,
                                                       cfg['target_cfg'], target_mode=tgt_mode)
        if len(src['P']) < 3 or len(tgt['P']) < 3:
            raise RuntimeError(f'too few key points: {len(src["P"])}/{len(tgt["P"])}')
        Ds_da3 = np.asarray(assets['Ds'], np.float32)
        vs_da3 = np.isfinite(Ds_da3) & (Ds_da3 > 0.1)
        Ks = np.asarray(assets['Ks'], float)
        Dt_val = np.where(vt, target_depth, 0.0).astype(np.float32)
        ys_r, xs_r = np.nonzero(vt[::4, ::4])
        ys_r = ys_r * 4; xs_r = xs_r * 4
        if len(ys_r) > 0:
            z_r = target_depth[ys_r, xs_r]
            rev_pts = np.stack([(xs_r - K[0, 2]) / K[0, 0] * z_r,
                                (ys_r - K[1, 2]) / K[1, 1] * z_r, z_r], 1).astype(float)
        else:
            rev_pts = np.zeros((0, 3), float)
        # dense DA3 sample (stride 12) in source camera coordinates for validation
        ys_sv, xs_sv = np.nonzero(vs_da3[::12, ::12])
        ys_sv = ys_sv * 12; xs_sv = xs_sv * 12
        if len(ys_sv) > 0:
            z_sv = Ds_da3[ys_sv, xs_sv]
            src_val_pts = np.stack([(xs_sv - Ks[0, 2]) / Ks[0, 0] * z_sv,
                                    (ys_sv - Ks[1, 2]) / Ks[1, 1] * z_sv, z_sv], 1).astype(float)
        else:
            src_val_pts = np.zeros((0, 3), float)

        # independent frozen G0 witness/gate (no GT)
        t_w0 = time.time()
        key_masks, key_meta = IS.load_sam3_keyedges(scene, src_id)
        obj = [x for x in SC.select_instances(key_meta, key_masks)
               if x['prompt'] in SC.SOURCE_OBJECTS]
        P_src = SC.source_boundary_points(
            key_meta, key_masks, assets['Ds'], assets['Ks'],
            instances=obj, max_points=12000, per_mask_cap=2000)
        base_skel = assets['base']['edge_info']['skeleton']
        witness = AC.prepare_witness(P_src, assets['raw_holdout'], base_skel,
                                     K, Ds=assets['Ds'], Ks=assets['Ks'])
        t_witness = time.time() - t_w0

        dt_src = ndi.distance_transform_edt(~smaps['edge_mask'].astype(bool))
        dt_tgt = ndi.distance_transform_edt(~tmaps['sk'].astype(bool))

        def eval_gate(T):
            obs = AC.evaluate_pose_observation(T, witness, K)
            g = AC.evaluate_gate(obs, variant='full', cv=None, require_cv=False)
            return dict(pass_=bool(g['pass_']), score=float(g['score']),
                        obs=_summary_obs(obs), reasons=list(g['reasons']))

        mcfg = dict(cfg['match_cfg'])
        mcfg.update(maxpts_s=len(src['P']), maxpts_t=len(tgt['P']),
                    proposal_s=min(len(src['P']), int(mcfg.get('proposal_s', 220))),
                    proposal_t=min(len(tgt['P']), int(mcfg.get('proposal_t', 180))))
        tm0 = time.time()
        mres = PM.match_clouds(src, tgt, mcfg)
        t_match = time.time() - tm0

        tg0 = time.time()
        evals = []
        for hi, h in enumerate(mres.get('hypotheses', [])[:MAX_EVAL_HYPS]):
            g = eval_gate(h['T'])
            vv = _depth_consistency(h['T'], src_val_pts, Ds_da3, vs_da3, Ks,
                                    Dt_val, vt, K, rev_pts,
                                    src_P=src['P'], tgt_P=tgt['P'],
                                    dt_tgt=dt_tgt, dt_src=dt_src)
            nsup = int(h['n_pairs']); sup_ok = nsup >= MIN_SUPPORT
            evals.append(dict(source='initial', idx=hi, T=h['T'],
                              n_pairs=nsup, median_d=float(h['median_d']),
                              mean_dir_deg=float(h['mean_dir_deg']),
                              quick_score=int(h.get('quick_score', 0)),
                              gate_score=g['score'], pass_obs=g['pass_'],
                              gate_pass=bool(g['pass_'] and sup_ok),
                              support_ok=sup_ok,
                              reasons=g['reasons'] + ([] if sup_ok else ['low_edge_support']),
                              obs=g['obs'], matches=h['matches'], scale=float(h.get('s', 1.0)),
                              val=vv, val_pass=bool(vv['pass_'] and sup_ok)))
        t_init_gate = time.time() - tg0
        passing_val = [e for e in evals if e['val_pass']]
        passing_g0 = [e for e in evals if e['gate_pass']]
        use_g0 = cfg.get('selector', 'geomval') == 'g0'
        rank_key = lambda e: (e['val']['score'] + 0.001 * e['n_pairs'], e['n_pairs'], -e['median_d'])
        if use_g0:
            accepted0 = max(passing_g0, key=lambda e: (e['gate_score'], e['n_pairs'])) if passing_g0 else None
        else:
            accepted0 = max(passing_val, key=rank_key) if passing_val else None
        top_gate0 = max(evals, key=rank_key) if evals else None
        top_inl0 = max(evals, key=lambda e: (e['n_pairs'], -e['mean_dir_deg'], -e['median_d'])) if evals else None

        def _pack(e, tag, use_g0_score=False):
            if e is None: return None
            corrs = [_convert_corr(c) for c in e['matches']]
            if use_g0_score:
                gate_score = float(e['gate_score']); gate_pass = bool(e['gate_pass'])
                reasons = list(e['reasons'])
            else:
                gate_score = float(e['val']['score']); gate_pass = bool(e['val_pass'])
                reasons = [] if gate_pass else ['geom_val_low']
            return dict(T=np.asarray(e['T'], float).tolist(), s=e.get('scale'),
                        n_pairs=int(e['n_pairs']), median_d=e.get('median_d'),
                        mean_dir_deg=e.get('mean_dir_deg'),
                        gate_score=gate_score, gate_pass=gate_pass,
                        g0_gate_score=float(e['gate_score']), g0_gate_pass=bool(e['gate_pass']),
                        val=e['val'], reasons=reasons, obs=e.get('obs', {}),
                        correspondences=corrs, source=tag, selector=tag)

        accepted = _pack(accepted0, 'accepted_geomval' if not use_g0 else 'accepted_g0',
                         use_g0_score=use_g0) if accepted0 is not None else None
        top_gate = _pack(top_gate0, 'top_geomval') if top_gate0 is not None else None
        top_inl = _pack(top_inl0, 'top_inl_g0') if top_inl0 is not None else None
        hyp_log = [dict(idx=e['idx'], T=np.asarray(e['T'], float).tolist(),
                        n_pairs=e['n_pairs'], median_d=e['median_d'],
                        mean_dir_deg=e['mean_dir_deg'], gate_score=e['val']['score'],
                        g0_gate_score=e['gate_score'], val=e['val'], pass_obs=e['pass_obs'],
                        gate_pass=e['val_pass'], g0_gate_pass=e['gate_pass'],
                        support_ok=e['support_ok'], reasons=e['reasons'], obs=e['obs'])
                   for e in evals]
        t_total = time.time() - t_start
        return dict(
            pair_id=pid_label, scene=scene, config=cfg_name, idx=int(idx),
            worker_pid=int(os.getpid()),
            has_pose=bool(accepted is not None),
            accepted_selection=('accepted' if accepted is not None else None),
            selections=dict(accepted=accepted, top_gate=top_gate, top_inl=top_inl),
            hypotheses=hyp_log, n_hyp_evaluated=len(evals),
            n_gate_pass=len(passing_val), n_g0_pass=len(passing_g0),
            source_info=dict(s_info), target_info=dict(t_info),
            target_input=tgt_mode,
            dense_info=dict(tgt_valid_frac=float(vt.mean())),
            input_hashes=input_hashes,
            match_stats=mres.get('stats', {}),
            timings=dict(input_load_time_s=float(t_load),
                         image_time_s=float(s_info.get('image_time_s', 0.0)),
                         target_time_s=float(t_info.get('target_time_s', 0.0)),
                         witness_time_s=float(t_witness),
                         match_time_s=float(t_match),
                         gate_eval_time_s=float(t_init_gate),
                         total_time_s=float(t_total)),
            pair_total_time_s=float(t_total),
        )
    except Exception as e:
        return dict(pair_id=pid_label, scene=row.get('scene'), config=cfg_name,
                    idx=int(idx), worker_pid=int(os.getpid()), error=traceback.format_exc(),
                    pair_total_time_s=time.time() - t_start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='scannet')
    ap.add_argument('--split', default='dev24')
    ap.add_argument('--config', default='CP_MAIN')
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--indices', default=None)
    args = ap.parse_args()
    if args.manifest is None:
        args.manifest = str(ROOT / f'output/freereg_arch/manifests/scannet_{args.split}.json')
    manifest = json.load(open(args.manifest)); pairs = manifest['pairs']
    idxs = ([int(x) for x in args.indices.split(',')] if args.indices else list(range(len(pairs))))
    cfg = CONFIGS[args.config]
    code_files = [Path(__file__).resolve(),
                  ROOT/'experiments/freereg_coarsepose/configs.py',
                  ROOT/'experiments/freereg_coarsepose/image_struct.py',
                  ROOT/'experiments/freereg_coarsepose/cloud_struct.py',
                  ROOT/'experiments/freereg_coarsepose/cloud_utils.py',
                  ROOT/'experiments/freereg_coarsepose/cloud_struct_region.py',
                  ROOT/'experiments/freereg_coarsepose/cloud_region_edges.py',
                  ROOT/'experiments/freereg_coarsepose/region_sample_probe.py',
                  ROOT/'experiments/freereg_coarsepose/adaptive_features.py',
                  ROOT/'experiments/freereg_coarsepose/pair_match.py',
                  ROOT/'experiments/freereg_coarsepose/eval_coarsepose.py',
                  ROOT/'experiments/freereg_arch/acceptance.py',
                  ROOT/'experiments/freereg_arch/state_clean.py',
                  ROOT/'experiments/freereg_arch/data_io.py',
                  ROOT/'experiments/freereg_arch/struct_match.py',
                  ROOT/'experiments/freereg_biedge/edge_depth_v2.py',
                  ROOT/'experiments/freereg_biedge/depth_plane_target.py',
                  ROOT/'experiments/freereg_biedge/baseline_fixes.py',
                  ROOT/'experiments/freereg_edgepx/dense_points.py',
                  ROOT/'experiments/freereg_biedge/self_pose.py',
                  ROOT/'experiments/freereg_biedge/eval_protocol.py',
                  ROOT/'experiments/freereg_multiedge/common.py',
                  ROOT/'experiments/freereg_multiedge/creases.py',
                  ROOT/'experiments/freereg_multiedge/e64_clean.py']
    code_hashes = {str(p.relative_to(ROOT)): _sha256(p) for p in code_files}
    t0 = time.time(); jobs = [(args.config, _safe_row(pairs[i]), i) for i in idxs]
    records = {}
    ctx = mp.get_context('spawn')
    out_path = args.out or str(ROOT / f'output/freereg_coarsepose/formal/{args.split}_{args.config}.json')
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    def _write(complete):
        ordered = [records[k] for k in sorted(records)]
        sealed = dict(dataset=args.dataset, split=args.split, config=args.config,
                      config_values=cfg, manifest_path=args.manifest,
                      manifest_md5=hashlib.md5(Path(args.manifest).read_bytes()).hexdigest(),
                      code_hashes=code_hashes, min_support=MIN_SUPPORT,
                      gate_version='G0_obs_full+G_support%d' % MIN_SUPPORT,
                      created_ns=time.time_ns(), wall_time_s=time.time()-t0,
                      n_pairs=len(pairs), n_jobs_requested=len(idxs),
                      complete=bool(complete), isolation='spawn+maxtasksperchild=1',
                      protocol='image: RGB+DA3 predicted depth+SAM3(GPT prompts); cloud: dense/raw native depth; no GT/manual at inference',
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
                print(rec['pair_id'], 'pose', rec.get('has_pose'), 'npass', rec.get('n_gate_pass'),
                      'err', bool(rec.get('error')), 't', round(rec['pair_total_time_s'], 2), flush=True)
                _write(False)
        finally:
            pool.close(); pool.join()
    finally:
        sealed = _write(len(records) == len(idxs))
        print('saved', out_path, 'n', len(records), 'complete', sealed['complete'],
              'wall', round(time.time()-t0, 2))


if __name__ == '__main__':
    main()
