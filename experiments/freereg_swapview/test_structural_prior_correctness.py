"""Assertion-based correctness checks for structural-prior proposal (v2 fixed)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
import experiments.freereg_swapview.structural_prior_proposal as sp
from experiments.freereg_swapview.structural_prior_proposal import (
    normal_prior_rotations, correlation_peaks, splat3, pose_key,
    select_diverse_peaks, pattern_refine, _sample_normal_units,
    propose_structural_prior, _proposal_source_points,
)

res = {}
rng = np.random.RandomState(0)
# 1) FFT density translation peak must recover known translation
N = 400
Xs = rng.uniform([-0.8, -0.6, 0.8], [0.8, 0.6, 2.2], size=(N, 3))
Ns = rng.normal(size=(N, 3)); Ns /= np.linalg.norm(Ns, axis=1, keepdims=True)
R = Rot.random(random_state=rng).as_matrix()
t0 = np.array([0.25, -0.35, 0.40])
Xt = Xs @ R.T + t0
Nt = Ns @ R.T
ws = np.ones(N) / N; wt = np.ones(N) / N
vals, peaks = correlation_peaks(R, Xs, ws, Ns, Xt, wt, Nt, h=0.10, n_peaks=8)
errs = np.linalg.norm(peaks - t0, axis=1)
res['fft_translation'] = dict(n_peaks=int(len(peaks)), min_err=float(errs.min()),
                              top_err=float(errs[0]), t0=t0.tolist(),
                              top_peak=peaks[0].tolist())
assert errs.min() < 0.16, errs.min()
assert np.all(np.abs(peaks) <= 2.0 + 1e-9), peaks
# bound restriction: translation outside [-2,2]^3 must not be returned
Xt_far = Xs @ R.T + np.array([2.6, 0.0, 0.0])
_, pf = correlation_peaks(R, Xs, ws, Ns, Xt_far, wt, nt := Ns @ R.T, h=0.10, n_peaks=8)
res['fft_bound'] = dict(max_abs=float(np.max(np.abs(pf))) if len(pf) else None,
                        n=int(len(pf)))
assert len(pf) > 0 and np.all(np.abs(pf) <= 2.0 + 1e-9), pf

# 2) normal prior recovers known rotation (64 fixed random starts as main)
Ns2 = rng.normal(size=(120, 3)); Ns2 /= np.linalg.norm(Ns2, axis=1, keepdims=True)
R2 = Rot.random(random_state=rng).as_matrix()
Nt2 = Ns2 @ R2.T
opts = normal_prior_rotations(Ns2, Nt2, n_starts=64, M=120, maxiter=60, seed=0)
rres = []
for o in opts:
    Rc = o['R']
    x = 0.5 * (np.trace(Rc.T @ R2) - 1.0)
    rres.append(float(np.degrees(np.arccos(np.clip(x, -1.0, 1.0)))))
res['normal_prior_synthetic'] = dict(n=int(len(opts)), min_rre=float(min(rres)),
                                     n_lt10=int(sum(x < 10 for x in rres)))
assert min(rres) < 10.0, min(rres)
# optimize=False uses same random starts as optimize=True
opts_no = normal_prior_rotations(Ns2, Nt2, n_starts=8, M=120, seed=0, optimize=False)
opts_opt = normal_prior_rotations(Ns2, Nt2, n_starts=8, M=120, seed=0, optimize=True)
for a, b in zip(opts_no, opts_opt):
    assert np.array_equal(a['R'], a['R_init'])
    assert np.array_equal(a['R_init'], b['R_init'])
res['rotation_ablation_same_starts'] = True

# 3) uniform normal sampling (no norm weighting); valid-only filtering
Nw = np.array([[1e-3, 0.0, 0.0], [0.0, 1e9, 0.0], [0.0, 0.0, 0.0]])
r3 = np.random.RandomState(123)
cnt_hi = 0
for _ in range(200):
    Q, nn = _sample_normal_units(Nw, 1, r3)
    assert len(Q) == 1 and np.all(np.isfinite(Q))
    cnt_hi += int(Q[0, 1] > 0.5)
res['uniform_normal_sample'] = dict(n_hi=cnt_hi, n=200)
assert 60 <= cnt_hi <= 140, cnt_hi

# 4) canonical exact-pose dedup key
x1 = np.array([0.2, -0.3, 0.4, 0.5, -0.2, 0.7])
axis = x1[:3] / np.linalg.norm(x1[:3])
x2 = np.r_[x1[:3] + 2.0 * np.pi * axis, x1[3:]]
assert pose_key(x1) == pose_key(x2)
x3 = x1.copy(); x3[5] += 1e-6
assert pose_key(x1) != pose_key(x3)
res['canonical_pose_dedup'] = True

# 5) continuous soft diversity: close peaks are downweighted, never hard rejected
ts = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.5, 0.0, 0.0]])
vs = np.array([1.0, 0.99, 0.90])
sel = select_diverse_peaks(ts, vs, n_peaks=2, scale=0.10)
assert list(sel) == [0, 2], sel  # far lower raw beats close high raw
sel_all = select_diverse_peaks(ts[:2], vs[:2], n_peaks=2, scale=0.10)
assert len(sel_all) == 2  # no hard rejection even at 0.05m
res['soft_diversity'] = dict(selected=sel.tolist(), close_all=sel_all.tolist())

# 6) pattern_refine trajectory count and translation bound
class FakeObj:
    def score_x_batch(self, X):
        X = np.asarray(X, float)
        return -np.sum((X[:, 3:6] - np.array([0.15, 0.15, 0.15])) ** 2, axis=1)
    def x_to_T(self, X):
        X = np.asarray(X, float); out = []
        for xi in X:
            T = np.eye(4); T[:3, :3] = Rot.from_rotvec(xi[:3]).as_matrix()
            T[:3, 3] = xi[3:6]; out.append(T)
        return np.asarray(out)

fo = FakeObj()
xr, br, tr, ne = pattern_refine(fo, np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0]),
                                record=True)
assert len(tr) == ne
assert all(np.all(np.abs(z['x'][3:6]) <= 2.0 + 1e-12) for z in tr)
res['pattern_refine_traj_count'] = dict(n_traj=len(tr), n_eval=int(ne))
assert np.all(np.abs(xr[3:6]) <= 2.0 + 1e-12)

# 7) pool quota, canonical-pose start dedup, trajectory count, hole exclusion,
#    and GT-metadata independence using deterministic synthetic hooks
RA = Rot.from_rotvec([0.0, 0.0, 0.0]).as_matrix()
RB = Rot.from_rotvec([0.0, 0.0, 0.5]).as_matrix()
rots_fake = [dict(seed=k, R=(RA if k < 2 else RB), R_init=(RA if k < 2 else RB), J=1.0)
             for k in range(4)]
peaks_fake = np.array([[0.15 * j, 0.10 * (j % 3), 0.05 * (j // 3)]
                       for j in range(8)], float)
vals_fake = np.linspace(1.0, 0.3, 8)
feat_s = dict(
    vc=np.array([True, True, False]),
    X=np.array([[0.0, 0.0, 1.0], [0.2, 0.1, 1.0], [9.0, 9.0, 9.0]], float),
    N=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], float))
data = dict(feat_s=feat_s, E_s=np.array([1.0, 2.0, 99.0]),
            X_t=np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.1]], float),
            N_t=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], float),
            w_t=np.array([1.0, 1.0]), meta={'gt_pose_fake': 'MUST_NOT_MATTER'})

orig_rot = sp.normal_prior_rotations
orig_corr = sp.correlation_peaks
orig_ref = sp.pattern_refine
sp.normal_prior_rotations = lambda Ns, Nt, **kw: rots_fake
sp.correlation_peaks = lambda *a, **kw: (vals_fake, peaks_fake)
def fake_refine(obj, x0, record=False, trans_bound=2.0):
    x = np.asarray(x0, float).copy()
    s = float(obj.score_x_batch(x[None])[0])
    tr = [dict(x=x.copy(), score=s)] if record else None
    return x, s, tr, 1
sp.pattern_refine = fake_refine
try:
    # hole exclusion
    Xs_p, Ns_p, ws_p = _proposal_source_points(data)
    assert len(Xs_p) == 2 and np.allclose(ws_p, [1.0, 2.0])
    out = propose_structural_prior(FakeObj(), data, record_trajectory=True)
    data2 = dict(data); data2['meta'] = {'gt_pose_fake': 'DIFFERENT', 'source_pose': 123}
    out2 = propose_structural_prior(FakeObj(), data2, record_trajectory=True)
    assert out['candidates'] == out2['candidates']
    assert out['pool_counts'] == dict(refined=5, init_proxy=4, init_corr=4), out['pool_counts']
    assert len(out['candidates']) == 13
    keys = [pose_key(np.r_[Rot.from_matrix(np.array(c['T'])[:3, :3]).as_rotvec(),
                           np.array(c['T'])[:3, 3]]) for c in out['candidates']]
    assert len(set(keys)) == 13
    # refine starts canonical-pose unique
    sx = [out['init_x'][i] for i in out['refine_start_indices']]
    assert len({pose_key(np.asarray(x)) for x in sx}) == len(sx)
    # record trajectory count == n_eval.total
    ntr = len(out['init_x']) + sum(len(t) for t in out['refine_traj'])
    assert ntr == out['n_eval']['total'], (ntr, out['n_eval'])
    res['pool_quota_and_dedup'] = dict(pool_counts=out['pool_counts'],
                                       n_init=out['n_init'],
                                       n_starts=out['n_starts'],
                                       n_eval=out['n_eval'],
                                       n_traj=ntr)
finally:
    sp.normal_prior_rotations = orig_rot
    sp.correlation_peaks = orig_corr
    sp.pattern_refine = orig_ref

# 8) no GT/eval tokens in proposal path
bad = []
for fn in ['structural_prior_proposal.py', 'run_structural_prior.py']:
    txt = (ROOT / 'experiments/freereg_swapview' / fn).read_text()
    for tok in ['T_gt', 'source_pose', 'target_pose', 'source_depth_gt', 'eval_ours_pair']:
        if tok in txt:
            bad.append((fn, tok))
res['gt_leak_tokens'] = bad
assert bad == []
res['assertions_passed'] = True
json.dump(res, open(ROOT / 'output/freereg_swapview/correctness_structural_prior.json', 'w'), indent=1)
print(json.dumps(res, indent=2))
