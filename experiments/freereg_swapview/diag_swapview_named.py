"""Diagnostic: SwapView-TF scores at GT / TF_GLOBAL / raw poses (named 7S pairs).

GT poses only for offline diagnostic; no GT used to compute scores/proposals.
No training, no thresholds, no RoMa, no FreeReg branch/cache usage.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (
    load_manifest, paths, get_K, T_gt_s2t, source_cloud_from_depth,
    native_source_field, rendered_field, edge_score_pair, support_score,
    spatial_control_scores,
)

SEL = ['pair_c91d4984432b707a10e2ba56', 'pair_55d58e2b3d7148e951dbb0a9',
       'pair_698034788292ca6efe14467b', 'pair_be727188231b449cb025af91',
       'pair_cf3b829139d15150eaf92128', 'pair_0b88beee9b95a9b70944da30']


def score_pose(T_s2t, P_src, Q, E_s, info_s, E_t, info_t, K, H, W,
               stride=4, radius=2, sigmas=(2.0,), seed=0):
    T = np.asarray(T_s2t, float); T_c2i = np.linalg.inv(T)
    Qs = Q @ T_c2i[:3, :3].T + T_c2i[:3, 3]
    E_ts, info_ts = rendered_field(Qs, K, H, W, stride=stride, radius=radius)
    Pt = P_src @ T[:3, :3].T + T[:3, 3]
    E_st, info_st = rendered_field(Pt, K, H, W, stride=stride, radius=radius)
    out = {}
    for sg in sigmas:
        ss = edge_score_pair(E_s, E_ts, sigma=sg)
        st = edge_score_pair(E_t, E_st, sigma=sg)
        ssup = support_score(info_s, info_ts, sigma=sg)
        tsup = support_score(info_t, info_st, sigma=sg)
        ssp = spatial_control_scores(E_s, E_ts, sigma=sg, seed=seed)
        tsp = spatial_control_scores(E_t, E_st, sigma=sg, seed=seed)
        out[str(sg)] = dict(
            source=ss, target=st,
            sym_cd=0.5 * (ss['centered_dice'] + st['centered_dice']),
            sym_dice_uncentered=0.5 * (ss['dice'] + st['dice']),
            sym_cos=0.5 * (ss['cosine'] + st['cosine']),
            min_cd=min(ss['centered_dice'], st['centered_dice']),
            support_cd=0.5 * (ssup['centered_dice'] + tsup['centered_dice']),
            spatial_shuffle_cd=0.5 * (ssp['shuffle_cd'] + tsp['shuffle_cd']),
            spatial_shift_cd=0.5 * (ssp['shift_mean_cd'] + tsp['shift_mean_cd']),
            meta_ts=dict(support=info_ts['support_frac'], spacing=info_ts['spacing'],
                         depth_max=info_ts.get('depth_max', 0.0)),
            meta_st=dict(support=info_st['support_frac'], spacing=info_st['spacing'],
                         depth_max=info_st.get('depth_max', 0.0)),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='named')
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--radius', type=int, default=2)
    ap.add_argument('--sigmas', default='0,1,2,4')
    ap.add_argument('--primary_sigma', type=float, default=2.0)
    ap.add_argument('--out', default='output/freereg_swapview/swapview_named_diag.json')
    a = ap.parse_args()
    man = load_manifest('7scenes')
    sel = SEL if a.pairs == 'named' else [x.strip() for x in a.pairs.split(',') if x.strip()]
    diag = json.load(open(ROOT / 'output/freereg_coarsepose/7scenes/diag_selected_pairs_poses_20261218.json'))
    cmp_rows = {r['pair_id']: r for r in json.load(open(ROOT / 'output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    sigmas = tuple(float(x) for x in a.sigmas.split(',') if x.strip())

    out = {}; t_all = time.time()
    for pid in sel:
        t0 = time.time(); row = man[pid]; pp = paths('7scenes', row); K = get_K('7scenes', row)
        Ds = np.load(pp['source_da3']).astype(np.float32)
        Q = np.load(pp['target_cloud']).astype(np.float64)
        H, W = Ds.shape
        P_src = source_cloud_from_depth(Ds, K, stride=1)
        E_s, info_s = native_source_field(Ds, K, stride=a.stride)
        E_t, info_t = rendered_field(Q, K, H, W, stride=a.stride, radius=a.radius)
        d = diag[pid]
        poses = {
            'GT': T_gt_s2t(row),
            'ours': np.asarray(d['T_ours_img2cloud'], float),
            'raw': np.linalg.inv(np.asarray(d['T_raw_cloud2img'], float)),
        }
        rec = dict(pair_id=pid, scene=row['scene'], overlap=float(row['overlap']),
                   image_file=row['image_file'], cloud_file=row['cloud_file'],
                   native_source=dict(support=info_s['support_frac']),
                   native_target=dict(support=info_t['support_frac'], spacing=info_t['spacing']),
                   scores={}, offline={k: {f: cmp_rows[pid][k].get(f) for f in ('RR', 'RRE', 'RTE', 'bad_pose', 'pose_valid')}
                                         for k in ('raw', 'ours') if k in cmp_rows[pid]})
        for name, T in poses.items():
            rec['scores'][name] = score_pose(T, P_src, Q, E_s, info_s, E_t, info_t, K, H, W,
                                             stride=a.stride, radius=a.radius, sigmas=sigmas, seed=0)
        rec['sec'] = time.time() - t0
        out[pid] = rec
        print(pid, row['scene'], 'sec', round(rec['sec'], 1), flush=True)
        for sg in sigmas:
            ss = {n: rec['scores'][n][str(sg)] for n in ('GT', 'ours', 'raw')}
            print('  sig', sg, 'sym_cd', {n: round(ss[n]['sym_cd'], 4) for n in ss},
                  'source', {n: round(ss[n]['source']['centered_dice'], 4) for n in ss},
                  'target', {n: round(ss[n]['target']['centered_dice'], 4) for n in ss},
                  'support_cd', {n: round(ss[n]['support_cd'], 4) for n in ss}, flush=True)
    outp = ROOT / a.out; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(sigmas=list(sigmas), primary_sigma=a.primary_sigma,
                             stride=a.stride, radius=a.radius, pairs=sel,
                             note='GT poses only for offline diagnostic, not used to compute scores; camera-chain caveat K=585 as existing convention'),
                   results=out), open(outp, 'w'), indent=1)
    print('saved', outp, 'wall', round(time.time() - t_all, 1))


if __name__ == '__main__':
    main()
