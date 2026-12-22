"""Assertion-based correctness checks for corrected fixed-field global proposal."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_swapview.swapview_common import (load_manifest, paths, get_K, T_gt_s2t, render_raw_depth_ids, render_raw_depth)
from experiments.freereg_swapview.fixed_field_proposal import build_fixed_source_data, FixedSourceViewObjective, NORMAL_EPS
from experiments.freereg_coarsepose.eval_agreement_v2 import rmse_points

res = {}
K = np.array([[100., 0, 50.], [0, 100., 50.], [0, 0, 1.]])
H = W = 100
Q = np.array([[0., 0., 2.0], [0., 0.003, 2.0], [0., 0., 1.5]])
D, supp, sp, wid, coll = render_raw_depth_ids(Q, K, H, W, radius=0)
Dref, _, _ = render_raw_depth(Q, K, H, W, radius=0)
res['id_collision'] = dict(winner_id=int(wid[50, 50]), expected=2,
                           depth_vs_ref_max=float(np.abs(D - Dref).max()),
                           collision_count=int(coll[50, 50]),
                           depth=float(D[50, 50]))
assert res['id_collision']['winner_id'] == 2
assert res['id_collision']['depth_vs_ref_max'] == 0.0
assert res['id_collision']['collision_count'] == 3
# same z tie -> min original ID (id 0)
Q2 = np.array([[0., 0., 2.0], [0., 0.002, 2.0]])
D2, _, _, wid2, _ = render_raw_depth_ids(Q2, K, H, W, radius=0)
res['id_tie_min_id'] = dict(winner_id=int(wid2[50, 50]), expected=0)
assert res['id_tie_min_id']['winner_id'] == 0
# deterministic across repeated calls
D3, _, _, wid3, _ = render_raw_depth_ids(Q2, K, H, W, radius=0)
assert np.array_equal(D2, D3) and np.array_equal(wid2, wid3)

# consistent 2x2 coarse grid: H=W=8, stride=4
obj_dummy = FixedSourceViewObjective(np.ones((2, 2)), np.zeros((2, 2, 3)),
                                     np.ones((2, 2)), np.ones((2, 2)),
                                     np.zeros((1, 3)), np.ones(1),
                                     np.zeros((1, 3)), np.array([0]),
                                     K, 8, 8, stride=4)
grid = np.array([[4.0, np.nan], [0.0, 0.0]])
valid = np.array([[1.0, 0.0], [0.0, 0.0]])
val, den = obj_dummy._sample_masked(grid, valid, np.array([[0.25]]), np.array([[0.25]]))
res['masked_interp'] = dict(value=float(val[0, 0]), support=float(den[0, 0]), expected_value=4.0)
assert np.isfinite(val).all() and abs(float(val[0, 0]) - 4.0) < 1e-9
assert abs(float(den[0, 0]) - 0.5625) < 1e-12
# boundary continuity of deposited support mass
_, dep_out = obj_dummy._splat(np.array([[-1e-8]]), np.array([[0.0]]), np.array([[1.0]]))
_, dep_in = obj_dummy._splat(np.array([[0.0]]), np.array([[0.0]]), np.array([[1.0]]))
res['boundary_support'] = dict(outside_mass=float(dep_in[0]), inside_mass=float(dep_out[0]),
                               diff=abs(float(dep_in[0] - dep_out[0])))
assert res['boundary_support']['diff'] < 1e-6
# masked normal interpolation near cancellation stays continuous (no hard modulus gate)
ngrid = np.array([[[1., 0., 0.], [-1., 0., 0.]], [[1., 0., 0.], [-1., 0., 0.]]])
nv = np.ones((2, 2))
n0, d0 = obj_dummy._sample_masked(ngrid, nv, np.array([[0.5 - 1e-8]]), np.array([[0.0]]))
n1, d1 = obj_dummy._sample_masked(ngrid, nv, np.array([[0.5 + 1e-8]]), np.array([[0.0]]))
u0 = n0[0, 0] / np.sqrt((n0[0, 0] ** 2).sum() + NORMAL_EPS ** 2)
u1 = n1[0, 0] / np.sqrt((n1[0, 0] ** 2).sum() + NORMAL_EPS ** 2)
res['normal_cancellation_continuity'] = dict(diff=float(np.abs(u0 - u1).max()),
                                             support=float(d0[0, 0]))
assert res['normal_cancellation_continuity']['diff'] < 1e-5

# real pair tests
man = load_manifest('7scenes'); row = man['pair_c91d4984432b707a10e2ba56']
K7 = get_K('7scenes', row); pp = paths('7scenes', row)
Ds = np.load(pp['source_da3']).astype(np.float32)
Qreal = np.load(pp['target_cloud']).astype(np.float64)
H, W = Ds.shape
obj, data = build_fixed_source_data(Ds, Qreal, K7, K7, H, W)
assert np.array_equal(data['X_t'], Qreal[data['pid_t'].astype(int)])
rng = np.random.RandomState(0)
X = np.column_stack([rng.uniform(-np.pi, np.pi, (5, 3)), rng.uniform(-2, 2, (5, 3))])
sb = obj.score_x_batch(X)
ss = np.array([obj.score_x_batch(X[i])[0] for i in range(5)])
Tg = T_gt_s2t(row)
res['real_pair'] = dict(
    raster_to_original_median_m=float(data['meta']['raster_to_original_median_m']),
    scalar_batch_max_abs=float(np.abs(sb - ss).max()),
    gt_score=float(obj.score_T(Tg)),
    score_finite=bool(np.isfinite(sb).all() and np.isfinite(obj.score_T(Tg))))
assert res['real_pair']['scalar_batch_max_abs'] == 0.0
assert res['real_pair']['score_finite']
assert res['real_pair']['raster_to_original_median_m'] > 0
# no GT tokens in proposal path
bad = []
for fn in ['fixed_field_proposal.py', 'run_global_proposal.py']:
    txt = (ROOT / 'experiments/freereg_swapview' / fn).read_text()
    for tok in ['T_gt', 'source_pose', 'target_pose', 'source_depth_gt', 'eval_ours_pair']:
        if tok in txt:
            bad.append((fn, tok))
res['gt_leak_tokens'] = bad
assert bad == []
# pose roundtrip
Tgt_c2i = np.linalg.inv(Tg)
res['pose_roundtrip_rmse'] = float(rmse_points(Qreal[:100], Tgt_c2i, np.linalg.inv(Tg)))
assert res['pose_roundtrip_rmse'] == 0.0
res['assertions_passed'] = True
json.dump(res, open(ROOT / 'output/freereg_swapview/correctness_global_proposal.json', 'w'), indent=1)
print(json.dumps(res, indent=2))
