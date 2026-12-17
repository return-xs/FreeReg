"""Targeted regression tests for P0 matcher/cleanup/acceptance fixes (no GT)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np


def test_symmetric_mapping_disambiguation():
    from experiments.freereg_arch.struct_match import (
        make_corner, typed_unary_costs, shared_dir_residual_deg)
    # symmetric 90-deg corner: two perpendicular edges
    cs = make_corner([0, 0, 0], [
        dict(type='B', dir=[1, 0, 0], edge_id='s0', length=1.0),
        dict(type='B', dir=[0, 1, 0], edge_id='s1', length=1.0)])
    # target has swapped edge order; rotation R maps x->y, y->-x (90 deg)
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    ct = make_corner([0, 0, 0], [
        dict(type='B', dir=R @ np.array([0, 1, 0.]), edge_id='t0', length=1.0),
        dict(type='B', dir=R @ np.array([1, 0, 0.]), edge_id='t1', length=1.0)])
    cost, maps = typed_unary_costs(cs, ct, max_maps=3, cost_margin=0.12)
    assert len(maps) >= 2, f'expected near-optimal maps, got {len(maps)}'
    best = min(shared_dir_residual_deg(R, cs, ct, m['assign'])
               for m in maps)
    assert best < 5.0, f'shared assignment should disambiguate, best={best}'
    print('test_symmetric_mapping_disambiguation OK', len(maps), round(best, 2))


def test_multi_instance_nms_and_border():
    from experiments.freereg_arch.state_clean import (
        select_instances, source_corners_clean)
    H, W = 200, 200
    m1 = np.zeros((H, W), bool); m1[20:80, 20:80] = True       # instance A
    m2 = np.zeros((H, W), bool); m2[20:80, 120:180] = True     # instance B
    m2dup = m2.copy()                                         # synonym dup
    m3 = np.zeros((H, W), bool); m3[100:200, 100:200] = True   # border clipped
    masks = np.stack([m1, m2, m2dup, m3])
    meta = dict(detections=[
        dict(i=0, prompt='table', score=0.9, area=int(m1.sum())),
        dict(i=1, prompt='chair', score=0.8, area=int(m2.sum())),
        dict(i=2, prompt='seat', score=0.7, area=int(m2dup.sum())),
        dict(i=3, prompt='table', score=0.95, area=int(m3.sum())),
    ])
    inst = select_instances(meta, masks)
    keys = [x['key'] for x in inst]
    # same-prompt distinct instances retained (table#0 and table#1), dup dropped
    assert sum(1 for x in inst if x['prompt'] == 'table') == 2, keys
    assert sum(1 for x in inst if x['prompt'] == 'chair') == 1, keys
    assert sum(1 for x in inst if x['prompt'] == 'seat') == 0, keys
    # synthetic depth = 2m constant; border mask vertices must be dropped
    Ds = np.full((H, W), 2.0, np.float32)
    K = np.array([[100., 0, 100], [0, 100, 100], [0, 0, 1]])
    CS = source_corners_clean(meta, masks, Ds, K, instances=inst,
                              object_names=('table', 'chair'))
    # m3 touches bottom/right borders -> clipped vertices dropped
    for c in CS:
        u, v = c['pix']
        assert 8 <= u <= W - 9 and 8 <= v <= H - 9, (c['instance_id'], u, v)
        assert len(c['incident']) == 2
    print('test_multi_instance_nms_and_border OK', keys, 'CS', len(CS))


def test_low_coverage_gate_rejects():
    from experiments.freereg_arch.acceptance import (
        prepare_witness, evaluate_pose_observation, gate_observation)
    P = np.array([[0.1, 0.1, 2.0], [0.2, 0.1, 2.0], [0.1, 0.2, 2.0]])
    raw_h = np.zeros((50, 50), np.float32); raw_h[25, 25] = 2.0
    K = np.array([[50., 0, 25], [0, 50, 25], [0, 0, 1]])
    skel = np.zeros((50, 50), bool); skel[25, 25] = True
    w = prepare_witness(P, raw_h, skel, K)
    # rotate/translate pose moving all points behind camera or far away
    T = np.eye(4); T[:3, 3] = [0, 0, -10.0]
    obs = evaluate_pose_observation(T, w, K)
    g = gate_observation(obs)
    assert not g['pass_'], g['reasons']
    print('test_low_coverage_gate_rejects OK', g['reasons'])


def test_same_scale_wrong_branch_rejected():
    from experiments.freereg_arch.acceptance import pose_consistency
    from experiments.freereg_arch.struct_match import make_corner
    CS = [make_corner([0, 0, 1.0], [dict(type='B', dir=[1, 0, 0], length=1),
                                    dict(type='B', dir=[0, 1, 0], length=1)])]
    CT = [make_corner([0, 0, 1.0], [dict(type='B', dir=[1, 0, 0], length=1),
                                    dict(type='B', dir=[0, 1, 0], length=1)])]
    T1 = np.eye(4)
    T2 = np.eye(4)
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # 90 deg
    T2[:3, :3] = Rz  # same scale, wrong rotation
    pairs = [(0, 0), (0, 0), (0, 0)]
    c = pose_consistency(T1, T2, pairs, pairs, CS, CT)
    assert not c['consistent'], c
    print('test_same_scale_wrong_branch_rejected OK', c['reasons'])


def test_cv_groups_preserve_instances():
    from experiments.freereg_arch.acceptance import correspondence_cv
    from experiments.freereg_arch.struct_match import make_corner
    rng = np.random.RandomState(0)
    CS, CT = [], []
    pairs = []
    for i in range(6):
        xs = rng.uniform(-1, 1, 3) + [0, 0, 2]
        xt = xs @ np.eye(3).T + 0.02 * rng.normal(size=3)
        inc = [dict(type='B', dir=[1, 0, 0], length=1),
               dict(type='B', dir=[0, 1, 0], length=1)]
        CS.append(make_corner(xs, inc, instance_id=f'obj{i % 2}',
                              pix=[20 + 80 * i, 30 + 10 * i]))
        CT.append(make_corner(xt, inc, edge_ids=[i], pix=[10 + 30 * i, 20]))
        pairs.append((i, i))
    cv = correspondence_cv(pairs, CS, CT, src_hw=(200, 600))
    assert cv['n_groups'] >= 2 and cv['status'] in ('pass', 'fail'), cv
    print('test_cv_groups_preserve_instances OK', cv['status'],
          cv['n_groups'], round(cv['ratio'], 2))


if __name__ == '__main__':
    test_symmetric_mapping_disambiguation()
    test_multi_instance_nms_and_border()
    test_low_coverage_gate_rejects()
    test_same_scale_wrong_branch_rejected()
    test_cv_groups_preserve_instances()
