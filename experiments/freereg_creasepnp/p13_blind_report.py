"""Summarize P13 blind evaluation: A/B/C/D/E arms + frozen-choice diagnostics.

Selection rule is frozen: per arm, argmax of that arm's score over the fixed
candidate pool (first max wins, as in p13_blind.py).  GT is read only after the
choice; every diagnostic below operates on the frozen score matrix.  No
best-of-pool / oracle numbers are computed.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr, rankdata, pearsonr

ROOT = Path('/home/data/return/paper_exam/FreeReg')
rows = json.load(open(ROOT / 'output/freereg_creasepnp/p13_blind.json'))
by_pair = defaultdict(list)
for r in rows:                      # rows are already in candidate order
    by_pair[r['pair']].append(r)

SUCC_RRE, SUCC_RTE = 5.0, 0.20


def succ(rre, rte):
    return bool(rre < SUCC_RRE and rte < SUCC_RTE)


def q(rre, rte):
    return max(rre / SUCC_RRE, rte / SUCC_RTE)


def pick(rs, arm, local_only=False):
    pool = [r for r in rs if not local_only or r['pose'] not in ('alt5', 'alt20')]
    if arm == 'A':
        return next(r for r in pool if r['pose'] == 'A')
    return max(pool, key=lambda r: r[arm])


out = {}
for pair, rs in by_pair.items():
    rec = {'scene': rs[0]['scene'], 'n_cand': len(rs),
           'pair_time': rs[0].get('pair_time')}
    base = pick(rs, 'A')
    rec['A'] = (base['rre'], base['rte'])
    for arm in 'BCDE':
        b = pick(rs, arm)
        rec[arm] = dict(pose=b['pose'], rre=b['rre'], rte=b['rte'],
                        score=b[arm], q=q(b['rre'], b['rte']))
        bl = pick(rs, arm, local_only=True)
        rec[arm + '_local'] = dict(pose=bl['pose'], rre=bl['rre'],
                                   rte=bl['rte'], score=bl[arm],
                                   q=q(bl['rre'], bl['rte']))
    out[pair] = rec

print('pair scene | A | B | C | D | E | D_local')
for pair, rec in sorted(out.items()):
    def fmt(a):
        v = rec[a]
        tag = '*P' if v['pose'] in ('alt5', 'alt20') else ''
        return f"{v['pose']}{tag}({v['rre']:.1f}/{v['rte']:.2f})"
    print(pair, rec['scene'], '|', f"{rec['A'][0]:.1f}/{rec['A'][1]:.2f}",
          '|', fmt('B'), '|', fmt('C'), '|', fmt('D'), '|', fmt('E'),
          '|', fmt('D_local'))

print('\nArm summary (frozen selection):')
summary = {}
for arm in ['A', 'B', 'C', 'D', 'E',
            'B_local', 'C_local', 'D_local', 'E_local']:
    if arm == 'A':
        vals = [rec['A'] for rec in out.values()]
    else:
        vals = [(rec[arm]['rre'], rec[arm]['rte']) for rec in out.values()]
    rre = np.array([v[0] for v in vals]); rte = np.array([v[1] for v in vals])
    nsucc = sum(succ(a, b) for a, b in vals)
    lost = sum(succ(*rec['A']) and not succ(rec[arm]['rre'], rec[arm]['rte'])
               for rec in out.values()) if arm != 'A' else 0
    n_a_succ = sum(succ(*rec['A']) for rec in out.values())
    summary[arm] = dict(succ=nsucc, mean_rre=float(rre.mean()),
                        mean_rte=float(rte.mean()), lost=lost,
                        n_a_succ=n_a_succ)
    print(arm, f'succ {nsucc}/{len(vals)} meanRRE {rre.mean():.2f} '
          f'meanRTE {rte.mean():.3f}'
          + (f' A-success-lost {lost}/{n_a_succ}' if arm != 'A' else ''))

# paired W/L and risk difference: D vs B (primary) and each arm vs A
print('\nPaired success transitions:')
for challenger, base_arm in (('B', 'A'), ('C', 'B'), ('D', 'B'),
                             ('E', 'B'), ('D', 'A'),
                             ('B_local', 'A'), ('C_local', 'A'),
                             ('D_local', 'A'), ('E_local', 'A')):
    W = L = 0
    for rec in out.values():
        if base_arm == 'A':
            bs = succ(*rec['A'])
        else:
            bs = succ(rec[base_arm]['rre'], rec[base_arm]['rte'])
        cs = succ(rec[challenger]['rre'], rec[challenger]['rte'])
        W += int((not bs) and cs)
        L += int(bs and (not cs))
    p1 = binomtest(W, W + L, 0.5, alternative='greater').pvalue if W + L else 1.0
    p2 = binomtest(W, W + L, 0.5).pvalue if W + L else 1.0
    print(f'{challenger} vs {base_arm}: W={W} L={L} net={W - L} '
          f'one-sided p={p1:.3f} two-sided p={p2:.3f}')
    summary[f'{challenger}_vs_{base_arm}'] = dict(W=W, L=L, p_one=float(p1),
                                                  p_two=float(p2))

# continuous paired severity
print('\nPaired severity q = max(RRE/5, RTE/0.20), lower is better:')
for a, b in (('B', 'A'), ('D', 'B'), ('D', 'A'), ('D_local', 'A')):
    d = np.array([(rec[a]['q'] if a != 'A' else q(*rec['A']))
                  - (rec[b]['q'] if b != 'A' else q(*rec['A']))
                  for rec in out.values()])
    better = int((d < -1e-6).sum()); worse = int((d > 1e-6).sum())
    print(f'{a}-{b}: mean dq {d.mean():+.3f} median {np.median(d):+.3f} '
          f'better {better} worse {worse} tie {len(d) - better - worse}')
    summary[f'q_{a}_{b}'] = dict(mean=float(d.mean()),
                                 median=float(np.median(d)),
                                 better=better, worse=worse)

# switch audit: pairs where D and B disagree
print('\nSwitch audit (D pose != B pose):')
sw = []
for pair, rec in sorted(out.items()):
    if rec['D']['pose'] != rec['B']['pose']:
        sw.append((pair, rec['B']['pose'], rec['B']['q'],
                   rec['D']['pose'], rec['D']['q'],
                   rec['D']['q'] - rec['B']['q']))
for s in sw:
    print(f'pair {s[0]}: B={s[1]} q={s[2]:.3f} -> D={s[3]} q={s[4]:.3f} '
          f'dq={s[5]:+.3f}')
print(f'{len(sw)} switches; D better {sum(1 for s in sw if s[5] < -1e-6)}, '
      f'worse {sum(1 for s in sw if s[5] > 1e-6)}')
summary['switch'] = dict(n=len(sw),
                         better=sum(1 for s in sw if s[5] < -1e-6),
                         worse=sum(1 for s in sw if s[5] > 1e-6))

def rho(x, y):
    r = spearmanr(x, y)
    return float(getattr(r, 'statistic', getattr(r, 'correlation', np.nan)))


# candidate-level conditional ranking: does the score order candidates by q?
print('\nCandidate-level Spearman(score, q) per pair (negative = score favors better):')
for arm in 'BCD':
    rhos, rho_local = [], []
    for pair, rs in by_pair.items():
        qs = [q(r['rre'], r['rte']) for r in rs]
        rhos.append(rho([r[arm] for r in rs], qs))
        loc = [r for r in rs if r['pose'] not in ('alt5', 'alt20')]
        rho_local.append(rho([r[arm] for r in loc],
                             [q(r['rre'], r['rte']) for r in loc]))
    print(f'{arm}: full mean rho {np.nanmean(rhos):+.3f} '
          f'(median {np.nanmedian(rhos):+.3f}, negative in '
          f'{sum(1 for r in rhos if r < 0)}/{len(rhos)}); '
          f'local mean rho {np.nanmean(rho_local):+.3f}')
    summary[f'rho_{arm}'] = dict(full_mean=float(np.nanmean(rhos)),
                                 full_median=float(np.nanmedian(rhos)),
                                 local_mean=float(np.nanmean(rho_local)))


def partial_spearman(x, y, z):
    """Spearman of x,y after linear removal of rank(z) from both rank vectors."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    rx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ry = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
        return np.nan
    return float(pearsonr(rx, ry)[0])


print('\nConditional ranking: partial Spearman(channel, q | B), per pair, '
      'negative = channel adds information beyond B:')
for chan in ('edge_fixed', 'edge_f1', 'normal_cos', 'plane_cos'):
    pr, pr_loc = [], []
    for pair, rs in by_pair.items():
        qs = [q(r['rre'], r['rte']) for r in rs]
        pr.append(partial_spearman([r[chan] for r in rs], qs,
                                   [r['B'] for r in rs]))
        loc = [r for r in rs if r['pose'] not in ('alt5', 'alt20')]
        pr_loc.append(partial_spearman([r[chan] for r in loc],
                                       [q(r['rre'], r['rte']) for r in loc],
                                       [r['B'] for r in loc]))
    print(f'{chan}: full mean {np.nanmean(pr):+.3f} '
          f'(negative in {sum(1 for v in pr if v < 0)}/{len(pr)}); '
          f'local mean {np.nanmean(pr_loc):+.3f}')
    summary[f'partial_{chan}'] = dict(full_mean=float(np.nanmean(pr)),
                                      local_mean=float(np.nanmean(pr_loc)))

# per-scene and leave-one-scene-out
per_scene = defaultdict(lambda: defaultdict(int))
for rec in out.values():
    sc = rec['scene']
    for arm in 'ABCDE':
        ok = succ(*rec['A']) if arm == 'A' else succ(rec[arm]['rre'], rec[arm]['rte'])
        per_scene[sc][arm] += int(ok)
print('\nPer-scene success:')
for sc, d in sorted(per_scene.items()):
    print(sc, {k: d[k] for k in 'ABCDE'})
for arm in 'BCDE':
    gains = sum(1 for sc in per_scene
                if per_scene[sc][arm] > per_scene[sc]['A'])
    print(f'{arm} strictly better than A in {gains}/{len(per_scene)} scenes')
    summary[f'scenes_{arm}'] = gains

print('\nLeave-one-scene-out net (W-L) for D vs B:')
for sc in sorted(per_scene):
    W = L = 0
    for rec in out.values():
        if rec['scene'] == sc:
            continue
        bs = succ(rec['B']['rre'], rec['B']['rte'])
        ds = succ(rec['D']['rre'], rec['D']['rte'])
        W += int((not bs) and ds); L += int(bs and not ds)
    print(f'  without {sc}: W={W} L={L} net={W - L}')

times = [rec['pair_time'] for rec in out.values() if rec['pair_time']]
if times:
    per_cand = np.mean(times) / 14.0
    print(f'\nScoring time per pair: mean {np.mean(times):.1f}s '
          f'-> {per_cand:.2f}s/candidate, {1.0 / per_cand:.2f} cand/s (contended CPU)')
    summary['timing'] = dict(pair_mean=float(np.mean(times)),
                             per_cand=float(per_cand))

json.dump({'pairs': {str(k): v for k, v in out.items()}, 'summary': summary,
           'per_scene': {k: dict(v) for k, v in per_scene.items()},
           'switches': sw},
          open(ROOT / 'output/freereg_creasepnp/p13_blind_summary.json', 'w'),
          indent=1)
print('saved p13_blind_summary.json')
