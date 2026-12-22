"""Re-run and archive the complete exploratory D1-A rule search space/results."""
import json, hashlib
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg')
ARCH = ROOT / 'output/freereg_swapview/d1a_rotation_exploration'
D = {}
for nm in ['7s', 'sn']:
    rows = json.load(open(ARCH / f'd1a_norm_full{nm}.json'))
    for r in rows:
        r['norm']['pair_ms'] = np.mean([r['norm'][f'pair_k{k}'] for k in [5, 10, 25, 50]], axis=0).tolist()
        r['norm']['pair_ms3'] = np.mean([r['norm'][f'pair_k{k}'] for k in [10, 25, 50]], axis=0).tolist()
        r['norm']['pair_ms2'] = np.mean([r['norm'][f'pair_k{k}'] for k in [10, 50]], axis=0).tolist()
    D[nm] = rows


def z(x):
    x = np.asarray(x, float); s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)


def summ(rows, sel):
    scenes = sorted(set(r['scene'] for r in rows)); vals = []
    for sc in scenes:
        sub = [r for r in rows if r['scene'] == sc]; rr = []; rre = []; rte = []; bad = []
        for r in sub:
            m = r['metrics'][sel[r['pair_id']]]
            rr.append(m['RR']); rre.append(m['RRE']); rte.append(m['RTE'])
            # AGENTS bad_pose is RRE>=5 or RTE>=0.1 (all pose-valid); RR failure alone is not bad_pose.
            bad.append(int(m['RRE'] >= 5 or m['RTE'] >= .1))
        vals.append((np.mean(rr), np.mean(rre), np.median(rre), np.mean(rte), np.median(rte), np.mean(bad)))
    return np.array([np.mean([v[i] for v in vals]) for i in range(6)])


T0 = {}
sel_d5_7 = {r['pair_id']: int(np.argmax(r['d5'])) for r in D['7s']}
sel_d5_sn = {r['pair_id']: int(np.argmax(r['d5'])) for r in D['sn']}
T0['7s'] = summ(D['7s'], sel_d5_7); T0['sn'] = summ(D['sn'], sel_d5_sn)


def get_sel(rows, mode, feat, param):
    sel = {}
    for r in rows:
        d5 = np.asarray(r['d5'], float)
        f = np.asarray(r['norm'][feat] if feat in r['norm'] else r['nn'][feat], float)
        if mode == 'rawadd': sc = d5 + param * f
        elif mode == 'reladd': sc = d5 + param * d5[0] * f
        elif mode == 'logadd': sc = np.log(d5 + 1e-12) + param * np.log(np.maximum(f, 1e-12))
        elif mode == 'logz': sc = np.log(d5 + 1e-12) + param * z(f)
        elif mode == 'ratioz': sc = d5 / d5[0] + param * z(f)
        elif mode == 'relhinge':
            zr = z(f); loss = np.maximum(0, (d5[0] - d5) / np.maximum(d5[0], 1e-12)); sc = zr - param * loss
        elif mode == 'zadd': sc = z(d5) + param * z(f)
        elif mode == 'relhingez':
            zr = z(f); loss = np.maximum(0, z(d5)[0] - z(d5)); sc = zr - param * loss
        else: raise ValueError(mode)
        sel[r['pair_id']] = int(np.argmax(sc))
    return sel


feats = ['pair_k5', 'pair_k10', 'pair_k25', 'pair_k50', 'pair_ms', 'pair_ms3', 'pair_ms2', 'nn_abs', 'nn_sq', 'top_k50']
params = {'rawadd': [.01, .02, .05, .1, .2, .5], 'reladd': [.02, .05, .1, .2, .5],
          'logadd': [.02, .05, .1, .2, .5, 1], 'logz': [.02, .05, .1, .2, .5],
          'ratioz': [.02, .05, .1, .2, .5], 'relhinge': [10, 20, 50, 100, 200],
          'zadd': [.01, .02, .05, .1, .15, .2, .3, .5],
          'relhingez': [10, 20, 50, 100, 200]}
all_res = []
for mode, ps in params.items():
    for feat in feats:
        for p in ps:
            s7 = summ(D['7s'], get_sel(D['7s'], mode, feat, p))
            sS = summ(D['sn'], get_sel(D['sn'], mode, feat, p))
            d7 = s7 - T0['7s']; dS = sS - T0['sn']
            ok = bool(d7[0] >= -1e-12 and d7[1] < -1e-12 and d7[2] < -1e-12 and
                      d7[3] <= 1e-12 and d7[4] <= 1e-12 and
                      dS[0] >= -1e-12 and dS[1] < -1e-12 and dS[2] < -1e-12 and
                      dS[3] <= 1e-12 and dS[4] <= 1e-12)
            all_res.append(dict(mode=mode, feature=feat, param=p, passed=ok,
                                summary_7s=s7.tolist(), summary_sn=sS.tolist(),
                                delta_7s=d7.tolist(), delta_sn=dS.tolist()))
passing = [r for r in all_res if r['passed']]
out = dict(
    protocol='exploratory rule-family search on full frozen 7S(2629)/SN(551) features; uses GT metrics for selection (disclosed selection bias); no confirmatory claim',
    metrics_order=['RR', 'RRE_mean', 'RRE_median', 'RTE_mean', 'RTE_median', 'bad_pose_rate'],
    n_features=len(feats), n_modes=len(params), n_combinations=len(all_res),
    n_passing=len(passing), passing_rules=passing, all_results=all_res,
    selected_rule=dict(mode='zadd', feature='pair_ms', param=0.1,
                       rationale='equal-weight multi-scale normals kappas={5,10,25,50}; lambda=0.1 chosen post-hoc from passing rules; exploratory only'),
    feature_files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [ARCH / 'd1a_norm_full7s.json', ARCH / 'd1a_norm_fullsn.json']},
    copied_files=sorted(p.name for p in ARCH.iterdir() if p.is_file()),
)
json.dump(out, open(ARCH / 'all_rule_search_results.json', 'w'), indent=1)
print('n_combinations', len(all_res), 'n_passing', len(passing), 'selected', out['selected_rule'])
