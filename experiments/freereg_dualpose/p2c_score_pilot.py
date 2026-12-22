"""P2c diagnostic: candidate scores for A (TF_GLOBAL) vs B (threshold-free RoMa)
on the fixed 20-pair pilot. Scores are descriptive only (no tuning/thresholds).
"""
from __future__ import annotations
import json, sys, numpy as np, cv2
from pathlib import Path
from scipy import ndimage as ndi
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'output/freereg_coarsepose/7scenes'
MAN = ROOT / 'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'
K = np.array([[585., 0, 320.], [0, 585., 240.], [0, 0, 1.]], float)

def render_ids(C, H=480, W=640, radius=2):
    C = np.asarray(C, float); ok = np.isfinite(C).all(1) & (C[:, 2] > 0); ids = np.where(ok)[0]; C = C[ok]
    z = C[:, 2]; u = np.round(K[0, 0] * C[:, 0] / z + K[0, 2]).astype(np.int64); v = np.round(K[1, 1] * C[:, 1] / z + K[1, 2]).astype(np.int64)
    offs = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1) if dy * dy + dx * dx <= radius * radius]
    zb = np.full(H * W, np.inf, np.float64)
    for dy, dx in offs:
        vv = v + dy; uu = u + dx; m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if not m.any(): continue
        np.minimum.at(zb, vv[m] * W + uu[m], z[m])
    zb = zb.reshape(H, W)
    idm = np.full(H * W, np.iinfo(np.int64).max, np.int64)
    for dy, dx in offs:
        vv = v + dy; uu = u + dx; m = (vv >= 0) & (vv < H) & (uu >= 0) & (uu < W)
        if not m.any(): continue
        vv2 = vv[m]; uu2 = uu[m]; zz = z[m]; ii = ids[m]
        winner = zz <= zb[vv2, uu2] + 1e-9
        if winner.any():
            np.minimum.at(idm, (vv2[winner] * W + uu2[winner]), ii[winner])
    idm = idm.reshape(H, W); idm[idm == np.iinfo(np.int64).max] = -1
    return idm

def match_loss(T_c2i, X, u, sigma=8.0, eps_z=0.01, tau_z=0.05, pen_w=10.0):
    Xc = X @ T_c2i[:3, :3].T + T_c2i[:3, 3]; z = Xc[:, 2]
    zs = np.sqrt(z * z + eps_z * eps_z)
    up = K[0, 0] * Xc[:, 0] / zs + K[0, 2]; vp = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
    r2 = (up - u[:, 0]) ** 2 + (vp - u[:, 1]) ** 2
    bar = np.log1p(np.exp(np.clip(-z / tau_z, -50, 50)))  # softplus
    loss = np.log1p(r2 / sigma ** 2) + pen_w * bar * bar
    return float(loss.mean()) if len(loss) else float('inf')

def main():
    man = {p['pair_id']: p for p in json.load(open(MAN))['pairs']}
    pred = {r['pair_id']: r for r in json.load(open(BASE / 'TF_GLOBAL_CONF_ADAP_V2.json'))['records']}
    fm = {r['pair_id']: r for r in json.load(open(BASE / 'failure_modes_diag.json')) if not r.get('err')}
    cmp = {r['pair_id']: r for r in json.load(open(BASE / 'compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
    p2 = json.load(open(ROOT / 'output/freereg_dualpose/p2b_roma_tf_fixed.json'))
    corr = np.load(ROOT / 'output/freereg_dualpose/p2b_roma_tf_fixed_corr.npz')
    from experiments.freereg_coarsepose import continuous_global as CG
    rows = []
    for row in p2:
        pid = row['pair_id']; p = man[pid]; pcd = np.load(p['target_cloud']).astype(float)
        T_ours = np.array(pred[pid]['T'], float)       # image->cloud
        T_est_A = np.linalg.inv(T_ours)                # cloud->image
        T_est_B = np.array(row['T_est_cloud2img'], float)
        c = corr[pid].astype(float)
        u0 = c[:, :2]; u1 = c[:, 2:4]
        idm = render_ids(pcd)
        ui = np.round(u1).astype(int); ui[:, 0] = np.clip(ui[:, 0], 0, 639); ui[:, 1] = np.clip(ui[:, 1], 0, 479)
        ids = idm[ui[:, 1], ui[:, 0]]; m = ids >= 0
        X = pcd[ids[m]]; u = u0[m]
        lA = match_loss(T_est_A, X, u); lB = match_loss(T_est_B, X, u)
        # structural objective score requires image->cloud T_s2t = inv(T_est)
        zs = np.load(BASE / 'structural_cache/src' / p['image_file'].replace('.png', '.npz'))
        zt = np.load(BASE / 'structural_cache/tgt_conf_adap_v2' / p['cloud_file'].replace('.npy', '.npz'))
        P, NP, wP = zs['P'].astype(float), zs['NP'].astype(float), zs['wP'].astype(float)
        Q, NQ, wQ = zt['P'].astype(float), zt['NP'].astype(float), zt['wP'].astype(float)
        obj = CG.ContinuousObjective(P, NP, wP, Q, NQ, wQ, n_eval=400, w_exp=2., w_floor=0.)
        sA = float(obj.score(CG.ContinuousObjective.to_x(T_ours)))
        sB = float(obj.score(CG.ContinuousObjective.to_x(np.linalg.inv(T_est_B))))
        rows.append(dict(pair_id=pid, scene=p['scene'], ours_RR=int(cmp[pid]['ours']['RR']), B_RR=int(row['metrics_pose']['RR']),
                         match_loss_A=lA, match_loss_B=lB, struct_A=sA, struct_B=sB,
                         pick_match='A' if lA <= lB else 'B', pick_struct='A' if sA >= sB else 'B'))
    out = ROOT / 'output/freereg_dualpose/p2c_score_pilot.json'; json.dump(rows, open(out, 'w'), indent=1)
    # simple selection accuracy among pairs where at least one candidate is RR1
    imp = [r for r in rows if r['ours_RR'] or r['B_RR']]
    for name, pick, val_key in [('A', lambda r: r['ours_RR'], None), ('B', lambda r: r['B_RR'], None)]:
        pass
    def sel_rr(r, key):
        pick = r[key]; return r['ours_RR'] if pick == 'A' else r['B_RR']
    for key in ['pick_match', 'pick_struct']:
        acc = sum(sel_rr(r, key) for r in rows) / len(rows)
        imp_acc = sum(sel_rr(r, key) for r in imp) / len(imp)
        print(key, 'all20 selectedRR', round(acc, 3), 'at-least-one', len(imp), round(imp_acc, 3))
        print('  picks A/B', sum(r[key] == 'A' for r in rows), sum(r[key] == 'B' for r in rows))
    print('single: oursRR', round(np.mean([r['ours_RR'] for r in rows]), 3), 'B_RR', round(np.mean([r['B_RR'] for r in rows]), 3), 'oracleUnion', round(np.mean([int(r['ours_RR'] or r['B_RR']) for r in rows]), 3))
    for r in rows:
        if r['ours_RR'] != r['B_RR']:
            print(r['pair_id'][:10], 'A', r['ours_RR'], 'B', r['B_RR'], 'lA', round(r['match_loss_A'], 2), 'lB', round(r['match_loss_B'], 2), 'sA', round(r['struct_A'], 4), 'sB', round(r['struct_B'], 4), r['pick_match'], r['pick_struct'])
if __name__ == '__main__': main()
