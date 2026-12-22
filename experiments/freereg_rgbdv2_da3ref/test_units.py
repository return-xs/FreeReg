"""CPU unit tests for RGBDScenesV2 FreeReg DA3 reference experiment (no GPU)."""
from __future__ import annotations
import json, sys, tempfile
from pathlib import Path
import numpy as np
import cv2
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(EXP))
from common import (
    OUT, INFERENCE_MANIFEST, EXTRACT_CONFIG, MATCH_CONFIGS, EXTRACT_LAYERS,
    TARGET_DEPTH, R0_BASE, sha256_file, write_json, to_builtin, ensure_output_path,
)
from experiments.freereg_rgbdv2.rgbdv2_common import load_inference_manifest, get_K
from experiments.freereg_coarsepose.build_target_field_variants import render_variant, H, W
from experiments.freereg_coarsepose.eval_agreement_v2 import eval_freereg_pair
from experiments.freereg_scale_prune.scale_prune import prune_edges
from eval_reference import _summarize, _eval_pair_timed, _fmt, _format_summary_line
from binding import validate_idx_pairs_json


def test_inference_manifest_and_layout():
    rows = load_inference_manifest(INFERENCE_MANIFEST)
    assert len(rows) == 231
    assert len({r['pair_id'] for r in rows}) == 231
    assert len({r['image_file'] for r in rows}) == 82
    assert len({r['cloud_file'] for r in rows}) == 82
    from collections import Counter
    c = Counter(r['scene'] for r in rows)
    assert list(sorted(c.values())) == [20, 41, 73, 97], c
    assert set(rows[0].keys()) == {'pair_id','scene','image_file','cloud_file','target_cloud','intrinsics','source_rgb'}
    for rel in set(r['image_file'] for r in rows):
        K = get_K(next(r for r in rows if r['image_file'] == rel))
        assert np.allclose(K, [[540.021232,0,320],[0,540.021232,240],[0,0,1]], atol=1e-9)


def test_target_render_parity_one_cloud():
    rows = load_inference_manifest(INFERENCE_MANIFEST)
    r = rows[0]; K = get_K(r)
    C = np.load(r['target_cloud']).astype(np.float64)
    D, valid, _ = render_variant(C, K, radius=2, fill=True, mode='rc')
    D = np.asarray(D, np.float32)
    P = np.clip(np.asarray(D, np.float64)*1000.0, 1, 65535).astype(np.uint16)
    assert D.shape == (H, W) and D.dtype == np.float32 and np.isfinite(D).all() and (D > 0).all()
    # compare to frozen R0 cache for this same pair
    from common import R0_TARGET_DEPTH
    rel = r['cloud_file']
    OD = np.load(R0_TARGET_DEPTH / rel.replace('.npy', '.depth.npy'))
    OP = cv2.imread(str(R0_TARGET_DEPTH / rel.replace('.npy', '.depth16.png')), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(D, OD)
    assert OP is not None and OP.shape == (H, W) and np.array_equal(P, OP)


def test_configs_union_and_variants():
    ce = OmegaConf.load(str(EXTRACT_CONFIG))
    assert list(ce.feat.cn.save_layers) == EXTRACT_LAYERS
    assert list(ce.feat.cn.check_layers) == EXTRACT_LAYERS
    assert ce.meta.rgb_size == [640, 480] and ce.meta.dpt_size == [640, 480]
    assert ce.match.dpt_mask.max == 10 and ce.eval.mask.max == 10
    K = [[540.021232, 0, 320], [0, 540.021232, 240], [0, 0, 1]]
    assert np.allclose(np.asarray(ce.meta.rgb_intrinsic), K)
    for v, path in MATCH_CONFIGS.items():
        cm = OmegaConf.load(str(path))
        assert list(cm.feat.cn.check_layers) == ({'l246':[2,4,6],'l046':[0,4,6]}[v])
        assert set(cm.feat.cn.check_layers).issubset(set(EXTRACT_LAYERS))
        assert np.allclose(np.asarray(cm.meta.rgb_intrinsic), K)
        assert cm.match.dpt_mask.max == 10 and cm.eval.mask.max == 10
    assert sha256_file(EXTRACT_CONFIG) != sha256_file(MATCH_CONFIGS['l246'])
    assert sha256_file(MATCH_CONFIGS['l246']) != sha256_file(MATCH_CONFIGS['l046'])


def test_prune_kept_is_nx2_index_pairs():
    rng = np.random.RandomState(0)
    # consistent scale 1 edges among 8 pts
    src = rng.rand(8, 3).astype(np.float64)
    tgt = src.copy()
    pps = np.stack([np.arange(8), np.arange(8)], 1).astype(np.int64)
    kept, scale, stats = prune_edges(pps, src, tgt, tau=0.3, grid=9, min_edges=6, seed=2929)
    assert kept.ndim == 2 and kept.shape[1] == 2 and len(kept) == 8
    assert np.allclose(scale, 1.0)
    s = set(map(tuple, pps.tolist()))
    assert all(tuple(x) in s for x in kept.tolist())
    # zero edges keeps shape
    k0, sc0, st0 = prune_edges(np.zeros((0,2), np.int64), src, tgt)
    assert k0.shape == (0, 2) and sc0 == 1.0 and st0.get('fallback') == 'too_few_edges'


def test_eval_summary_fixed_denominator_and_macro():
    # 2 scenes: sceneA 2 valid (RR 0,1; RRE 1,3; RTE .02,.04), sceneB 1 invalid
    ids = ['a1','a2','b1']; scene = {'a1':'A','a2':'A','b1':'B'}
    res = {
      'a1': dict(RR=0, IR=0.2, FMR=1, bad_pose=True, pose_valid=True, RRE=1.0, RTE=.02,
                 num_corr_pnp=10, num_corr_ir=8),
      'a2': dict(RR=1, IR=0.8, FMR=1, bad_pose=False, pose_valid=True, RRE=3.0, RTE=.04,
                 num_corr_pnp=12, num_corr_ir=10),
      'b1': dict(RR=0, IR=0.0, FMR=0, bad_pose=True, pose_valid=False, RRE=None, RTE=None,
                 num_corr_pnp=0, num_corr_ir=0),
    }
    s = _summarize(res, ids, scene)
    assert s['n'] == 3 and s['n_invalid_pairs'] == 1 and s['n_valid_pairs'] == 2
    assert abs(s['RR'] - 0.25) < 1e-12  # sceneA .5, sceneB 0 => macro .25; fixed denom includes b1
    assert abs(s['IR'] - 0.25) < 1e-12
    assert abs(s['FMR'] - 0.5) < 1e-12
    assert abs(s['RRE_mean'] - 2.0) < 1e-12 and abs(s['RRE_median'] - 2.0) < 1e-12
    assert abs(s['RTE_mean'] - 0.03) < 1e-12
    assert s['bad_pose_total'] == 2
    assert abs(s['bad_pose_rate'] - (0.5 + 1.0) / 2.0) < 1e-12
    assert s['n_valid_scenes'] == 1


def test_eval_freereg_pair_protocol_identity():
    K = np.array([[540.0, 0, 320.0], [0, 540.0, 240.0], [0, 0, 1.0]])
    # target cloud points; identity T_gt maps cloud points to image camera
    pts = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [-0.1, 0.1, 1.1],
                    [0.2, -0.1, 1.2], [0.05, 0.08, 1.3], [-0.12, -0.07, 1.15]], np.float64)
    uv = np.stack([K[0,0]*pts[:,0]/pts[:,2]+K[0,2], K[1,1]*pts[:,1]/pts[:,2]+K[1,2]], 1)
    u_src = np.round(uv).astype(np.int64)
    D_gt = np.zeros((H, W), np.float64)
    for (x, y), (u, v) in zip(zip(*u_src.T), uv):
        # GT depth at pixel = z of point projecting there; identity means image point same 3D
        D_gt[int(y), int(x)] = pts[np.argmin(np.linalg.norm(uv - uv[np.where((u_src[:,0]==x)&(u_src[:,1]==y))[0][0]], axis=1))][2]
    # pps: source index 0..n-1 -> target index same, uv coordinates stored as u_src
    pps = np.stack([np.arange(len(pts)), np.arange(len(pts))], 1)
    T_gt = np.eye(4)
    res = eval_freereg_pair(pps, u_src, pts, D_gt, K, T_gt, pts)
    assert res['pose_valid'] and res['num_corr_pnp'] == len(pts)
    assert res['RR'] == 1 and res['RRE'] < 1.0 and res['RTE'] < 0.02 and not res['bad_pose']
    assert res['IR'] == 1.0 and res['FMR'] == 1


def test_json_no_nan_and_temp_write():
    with tempfile.TemporaryDirectory(dir=str(ROOT / 'output')) as td:
        p = Path(td) / 'x.json'
        write_json(p, to_builtin({'a': np.float64(1.5), 'b': [np.int64(2)]}))
        d = json.loads(p.read_text()); assert d == {'a': 1.5, 'b': [2]}
        try:
            write_json(p, {'x': float('nan')})
        except ValueError:
            pass
        else:
            raise AssertionError('NaN must be rejected')



def test_empty_and_invalid_index_pairs():
    a = validate_idx_pairs_json([], 'empty')
    assert a.shape == (0, 2) and a.dtype == np.int64
    ok = validate_idx_pairs_json([[0, 1], [2, 3]], 'ok')
    assert ok.shape == (2, 2)
    bad_cases = [
        [[0.9, 1]], [[True, 1]], [[0, 1], [0, 1]], [[0, 1, 2]], [[0]], [0, 1], 'x'
    ]
    for bc in bad_cases:
        try:
            validate_idx_pairs_json(bc, 'bad')
        except ValueError:
            pass
        else:
            raise AssertionError(f'bad index accepted: {bc!r}')


def test_timed_eval_matches_unified_and_fmt_none():
    K = np.array([[540.0, 0, 320.0], [0, 540.0, 240.0], [0, 0, 1.0]])
    pts = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [-0.1, 0.1, 1.1],
                    [0.2, -0.1, 1.2], [0.05, 0.08, 1.3], [-0.12, -0.07, 1.15]], np.float64)
    uv = np.stack([K[0,0]*pts[:,0]/pts[:,2]+K[0,2], K[1,1]*pts[:,1]/pts[:,2]+K[1,2]], 1)
    u_src = np.round(uv).astype(np.int64)
    D = np.zeros((H, W), np.float64)
    for i, (x, y) in enumerate(u_src):
        D[y, x] = pts[i, 2]
    pps = np.stack([np.arange(len(pts)), np.arange(len(pts))], 1)
    res, tp, to = _eval_pair_timed(pps, u_src, pts, D, K, np.eye(4), pts)
    ref = eval_freereg_pair(pps, u_src, pts, D, K, np.eye(4), pts)
    for k in ('num_corr','num_corr_pnp','num_corr_ir','IR','FMR','RR','pose_valid','RRE','RTE','bad_pose'):
        assert res[k] == ref[k], (k, res[k], ref[k])
    assert res['n_inliers'] == ref['n_inliers']
    assert tp >= 0 and to >= 0
    assert _fmt(None) == 'N/A' and _fmt(0.123456, 3) == '0.123'


def test_output_path_policy_rejects_r0_and_outside():
    for bad in (R0_BASE, R0_BASE / 'target_depth', ROOT / 'config', ROOT):
        try:
            ensure_output_path(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'bad output path accepted: {bad}')
    ok = ensure_output_path(OUT / 'unit_path_check')
    assert str(ok).startswith(str((ROOT / 'output').resolve()))



def test_timed_empty_pair_matches_unified():
    K = np.array([[540.0, 0, 320.0], [0, 540.0, 240.0], [0, 0, 1.0]])
    pts = np.zeros((4, 3), np.float64); pts[:, 2] = 1.0
    D = np.ones((H, W), np.float64)
    u_src = np.zeros((4, 2), np.int64)
    empty = np.zeros((0, 2), np.int64)
    res, tp, to = _eval_pair_timed(empty, u_src, pts, D, K, np.eye(4), pts)
    ref = eval_freereg_pair(empty, u_src, pts, D, K, np.eye(4), pts)
    for k in ('num_corr','num_corr_pnp','num_corr_ir','IR','FMR','RR','pose_valid','RRE','RTE','bad_pose'):
        assert res[k] == ref[k], (k, res[k], ref[k])
    assert int(res.get('n_inliers', 0)) == int(ref.get('n_inliers', 0)) == 0
    assert tp == 0.0 and to >= 0.0


def test_format_summary_line_valid_and_none():
    v = dict(RR=0.5, RRE_mean=None, RRE_median=None, RTE_mean=0.2, RTE_median=0.1,
             bad_pose_total=0, bad_pose_rate=0.0, IR=None, FMR=None, n_valid_pairs=0)
    line = _format_summary_line('da3_prune_l246', v)
    assert line.startswith('da3_prune_l246 RR=0.500000 RRE=N/A/N/A')
    assert 'valid=0' in line


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn(); print('PASS', fn.__name__)
    print('ALL PASS', len(tests))


if __name__ == '__main__':
    main()
