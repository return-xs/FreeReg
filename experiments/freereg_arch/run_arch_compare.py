"""Run A/B/C architecture comparison on pair1 (self-built front-end, GT offline eval)."""
import json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
# make our experiment dir importable for arch_compare
sys.path.insert(0, str(ROOT / 'experiments'))
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics, umeyama_points
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
from experiments.freereg_biedge.depth_plane_target import extract_target_structure_edges
from experiments.freereg_biedge.self_pose import decompose_similarity
from freereg_arch.arch_compare import ArchRunner, run_architecture, _edge_summary


def _jsonify(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, tuple): return list(x)
    if isinstance(x, dict): return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, list): return [_jsonify(v) for v in x]
    return x


def pose_err_vs_gt(T, gt):
    s, R, t = decompose_similarity(T)
    Rg = gt[:3, :3]; tg = gt[:3, 3]
    rre = float(np.degrees(np.arccos(np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1))))
    rte = float(np.linalg.norm(t - tg))
    return dict(s=s, rre_deg=rre, rte_m=rte)


def corr_eval(pairs, CS, CT, gt, thr=0.15):
    if not pairs:
        return dict(n=0, inliers=0, ir=0.0, in_=0, fmr=0.0)
    Rg, tg = gt[:3, :3], gt[:3, 3]
    errs = []
    for s_idx, t_idx in pairs:
        xs = CS[s_idx]['x']; xt = CT[t_idx]['x']
        xt_gt = Rg @ xs + tg
        errs.append(float(np.linalg.norm(xt_gt - xt)))
    errs = np.array(errs)
    inl = int((errs <= thr).sum())
    return dict(n=len(pairs), inliers=inl, ir=float(inl / len(pairs)),
                in_=inl, fmr=float(inl / len(pairs)))


def summarize_result(name, res, CS, CT0, gt):
    T = res['T']
    pe = pose_err_vs_gt(T, gt) if T is not None else dict(s=0, rre_deg=999, rte_m=999)
    st = res['final_state']
    es = _edge_summary(st)
    ver = res['source_verify']
    src_status = {k: v['status'] for k, v in ver['prompts'].items()} if ver else {}
    pairs_count = 0
    # evaluate correspondences from blocks or branch results if available
    return dict(name=name, mode=res['mode'],
                pose=pe, n_edges=es['n_edges'], types=es['types'],
                n_corners=es['n_corners'], raw_verified=es['raw_verified'],
                support=es['support'], raw_edge_n=es['raw_edge_n'],
                source_verified=ver['verified'] if ver else [],
                source_active=ver['active'] if ver else [],
                source_status=src_status,
                total_time_s=res.get('total_time_s', 0.0),
                blocks=res.get('blocks', []),
                branch_results=res.get('branch_results'),
                correspondences=res.get('correspondences'))


def main():
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb.shape, Dt.shape)
    raw = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.depth.png')).astype(np.float32) / 1000.0
    source_rgb = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' / f'{src}.color.png').convert('RGB'))
    meta = json.load(open(ROOT / 'output/freereg_biedge/sam3_pair1_keyedges/sam3_meta.json'))
    masks = np.load(ROOT / 'output/freereg_biedge/sam3_pair1_keyedges/sam3_masks.npz')['masks']
    out = ROOT / 'output/freereg_arch/pair1'; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = extract_target_structure_edges(raw, Kt, max_edges=160, view_ns='pair1_arch_base')
    t_base = time.time() - t0
    runner = ArchRunner(base['rec'], Dt, Kt, Ds, Ks, source_rgb, meta, masks,
                        view_ns='pair1_arch')
    base_skel = base['edge_info']['skeleton']
    base_D = base['rec']['D_rec']
    configs = [
        ('A_dual_branch', 'A', None, 1),
        ('B_rgb196', 'B', 'rgb', 2),
        ('B_depth196', 'B', 'depth', 2),
        ('B_adaptive', 'B', None, 2),
        ('C_nested_dual', 'C', None, 2),
    ]
    results = {}; summary = []
    for name, mode, fm, nb in configs:
        t1 = time.time()
        res = run_architecture(mode, runner, base['edges'], base['corners'],
                               base_skel, base_D, n_blocks=nb, fixed_major=fm)
        res['total_time_s'] = time.time() - t1
        # offline eval correspondences: collect last block/branch unique pairs
        corr_eval_info = None
        if mode == 'A':
            # pairs from branch results not stored; evaluate T error only
            corr_eval_info = dict(note='branch pairs stored in branch counts; T evaluated')
        else:
            # rebuild CT from final state corners for eval? last block pairs
            if res['blocks'] and 'correspondences' in res['blocks'][-1]:
                ci = res['blocks'][-1]['correspondences']
                corr_eval_info = ci
        # direct summary with offline GT
        gt = np.asarray(e['gt'], float)
        pe = pose_err_vs_gt(res['T'], gt) if res['T'] is not None else dict(s=0, rre_deg=999, rte_m=999)
        es = _edge_summary(res['final_state'])
        ver = res['source_verify']
        recsum = dict(
            name=name, mode=mode, fixed_major=fm, n_blocks=nb,
            pose=pe, n_edges=es['n_edges'], types=es['types'],
            n_corners=es['n_corners'], raw_verified=es['raw_verified'],
            support=es['support'], raw_edge_n=es['raw_edge_n'],
            source_verified=ver['verified'] if ver else [],
            source_active=ver['active'] if ver else [],
            source_status={k: v['status'] for k, v in ver['prompts'].items()} if ver else {},
            correspondences=res.get('correspondences'),
            branch_results=res.get('branch_results'),
            blocks=res.get('blocks'),
            total_time_s=res['total_time_s'])
        summary.append(recsum)
        results[name] = res
        print('   branch:', res.get('branch_results'))
        print(f"{name}: pose {pe['rre_deg']:.2f} deg / {pe['rte_m']:.3f} m s={pe['s']:.3f} | "
              f"edges {es['n_edges']} {es['types']} corners {es['n_corners']} | "
              f"raw_ver {es['raw_verified']} | time {res['total_time_s']:.2f}s")
        if res.get('blocks'):
            for b in res.get('blocks', []):
                print('   block', b.get('block'), 'major', b.get('major'),
                      'srcver', b.get('source_verified'), 'edges', b.get('target', {}).get('n_edges'),
                      'time %.2fs' % b.get('time_s', 0),
                      'corr', {k: v for k, v in b.get('correspondences', {}).items() if k in ('pairs', 'unique_pairs', 'rgb_pairs', 'depth_pairs', 'scale')})
    json.dump(_jsonify(dict(base_time_s=t_base, summary=summary,
                            base_edges=len(base['edges']),
                            base_corners=len(base['corners']))),
              open(out / 'arch_compare_result.json', 'w'), indent=1, ensure_ascii=False)
    print('saved', out, 'base_time', round(t_base, 2))


if __name__ == '__main__':
    main()
