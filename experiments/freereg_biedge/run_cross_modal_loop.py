"""Run self-built cross-modal bidirectional loop v1.2 on pair1 (no FreeReg branch; self_pose H)."""
import json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
from experiments.freereg_biedge.cross_modal_loop import run_cross_modal_loop
from experiments.freereg_biedge.self_pose import (
    estimate_pose_from_structures, decompose_similarity)
from experiments.freereg_biedge.depth_plane_target import (
    extract_target_structure_edges, merge_adjacent_planes, edge_geometry_valid)
from experiments.freereg_biedge.edge_depth_v2 import (
    extract_edges_v2, corners_from_edges_and_junctions)


def _jsonify(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, tuple): return list(x)
    if isinstance(x, dict): return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, list): return [_jsonify(v) for v in x]
    return x


def depth_err(D, gtd):
    m = (gtd > 0) & (D > 0)
    e = np.abs(D[m] - gtd[m])
    return dict(median=float(np.median(e)), le5=float((e <= .05).mean()),
                le10=float((e <= .10).mean()), p95=float(np.percentile(e, 95)),
                p99=float(np.percentile(e, 99)))


def ablation_b1_fixed_bg(rec, Dt, Kt, view_ns='target10_cross_modal'):
    """Fixed target-side hybrid background replacement only (no source prior)."""
    D_rec, L0 = rec['D_rec'], rec['L']
    mg = merge_adjacent_planes(D_rec, L0, rec['plane_normals'], rec['plane_d'],
                               Kt, label_layer=rec['label_layer'])
    Lm, Nm = mg['L'], mg['plane_normals']
    old2new = mg['old_to_new']
    new_lay = np.zeros(int(old2new.max()) + 1 if len(old2new) else 0, np.int8)
    for old_i, nl in enumerate(old2new):
        if nl >= 0:
            new_lay[nl] = rec['label_layer'][old_i]
    lay = new_lay
    lp = np.where(Lm >= 0, lay[np.clip(Lm, 0, len(lay) - 1)], 0)
    bg = (Lm >= 0) & (lp == 2)
    D = D_rec.copy()
    use = bg & np.isfinite(Dt) & (Dt > 0)
    D[use] = Dt[use]
    H, W = D.shape
    edges, _, info = extract_edges_v2(
        D, Kt, L=Lm, plane_normals=Nm, is_source=False, max_edges=160,
        raw_valid=np.zeros((H, W), bool), raw_depth=None, view_ns=view_ns,
        compute_corners=False)
    edges = [e for e in edges if edge_geometry_valid(e, D, Kt)]
    return dict(D=D, n_edges=len(edges), types=dict(Counter(e['type'] for e in edges)))


def main():
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb_src = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb_src.shape, Dt.shape)
    raw = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.depth.png')).astype(np.float32) / 1000.0
    source_rgb = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' / f'{src}.color.png').convert('RGB'))
    meta = json.load(open(ROOT / 'output/freereg_biedge/sam3_pair1_keyedges/sam3_meta.json'))
    masks = np.load(ROOT / 'output/freereg_biedge/sam3_pair1_keyedges/sam3_masks.npz')['masks']
    out = ROOT / 'output/freereg_biedge/cross_modal_loop_pair1'
    out.mkdir(parents=True, exist_ok=True)
    # baseline single-side target structure edges + corners (our own module)
    base = extract_target_structure_edges(raw, Kt, max_edges=160,
                                          view_ns=f'target{tgt}_cross_modal')
    t_pose = time.time()
    sp = estimate_pose_from_structures(meta, masks, Ds, Ks, base['corners'])
    t_pose = time.time() - t_pose
    if 'T' not in sp:
        raise RuntimeError('self-built structure pose produced no hypothesis')
    T = sp['T']
    res = run_cross_modal_loop(raw, Kt, Dt, Ds, Ks, source_rgb, meta, masks, T,
                               n_rounds=2, view_ns=f'target{tgt}_cross_modal')
    edges = res['edges']; corners = res['corners']
    ct = Counter(e['type'] for e in edges)
    print('self-built pose: n_src_corners', sp['n_source_corners'],
          'n_tgt_corners', sp['n_target_corners'],
          'scale', round(sp.get('s', 0.0), 3), 'n_inliers', sp.get('n_inliers'),
          'peaks', [(round(p['center'], 3), round(p['support'], 1)) for p in (sp['peak_info'].get('peaks', [])[:3] if sp.get('peak_info') else [])],
          'hyps', len(sp.get('hypotheses', [])), 'pose_s %.2f' % t_pose)
    print('rounds:')
    for l in res['rounds']:
        print(' round', l['round'], 'labels', l['labels_before'], '->', l['labels_after'],
              'merged_pairs', l['merged_pairs'],
              'raw_edges', l['edges_raw'], 'kept', l['edges_kept'], 'corners', l['corners'],
              'verified', l['verified_prompts'], 'active', l['active_prompts'],
              'normal_delta %.1f deg' % l['max_normal_change_deg'],
              'time %.2fs' % l['time_s'])
    print('final edges', len(edges), dict(ct), 'corners', len(corners),
          'total %.2fs' % res['total_time'])
    print('source verify:')
    for k, v in res['source_verify']['prompts'].items():
        print(' ', k, 'status', v['status'], 'support %.3f depth_agree %.3f visible %.2f r_loc %.2f+/-%.2f valid %.2f' % (
            v['target_supported_frac'], v['depth_agree_frac'], v['visible_frac'],
            v['r_loc_mean_px'], v['r_loc_std_px'], v['r_loc_valid_frac']))
    print('cm support', Counter(e.get('cross_modal_support') for e in edges))
    print('merge log pairs:')
    for m in res['merge_final']['merged']:
        if m['merged'] or m.get('protected'):
            print('  ', m)
    # ablations (honest attribution)
    b1 = ablation_b1_fixed_bg(res['rec'], Dt, Kt, view_ns=f'target{tgt}_cross_modal')
    print('ablation B0 single-side:', len(base['edges']), dict(Counter(e['type'] for e in base['edges'])),
          'corners', len(base['corners']))
    print('ablation B1 fixed_bg_hybrid only:', b1['n_edges'], b1['types'])
    print('ablation B2 hybrid+source_merge no filter:', res['rounds'][0]['edges_raw'])
    print('ablation B3 full cross-modal:', len(edges), dict(ct), 'corners', len(corners))
    # offline diagnostic only (not method)
    gtd = np.array(Image.open(ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.depth.gtd.png')).astype(np.float32) / 1000.0
    diag = dict(D_rec_baseline=depth_err(base['rec']['D_rec'], gtd),
                D_b1_fixed_bg=depth_err(b1['D'], gtd),
                D_final_hybrid=depth_err(res['D_final'], gtd))
    for k, v in diag.items():
        print('diag', k, {kk: round(vv, 3) for kk, vv in v.items()})
    # pose offline diagnostic
    if 'gt' in locals():
        pass
    np.savez_compressed(out / 'cross_modal_arrays.npz',
                        raw=raw, Dt=Dt, D_rec=res['rec']['D_rec'],
                        D_b1=b1['D'], D_final=res['D_final'],
                        L_rec=res['rec']['L'], L_final=res['L_final'],
                        N_final=res['plane_normals_final'],
                        Ks=Ks, Kt=Kt, pose_T=T,
                        source_render_label=res['source_render']['label_t'].astype(np.int16),
                        source_prior_boundary=res['prior_boundary'],
                        src_depth_rendered=res['source_render']['src_depth'],
                        skeleton_final=res['edge_info']['skeleton'])
    json.dump(_jsonify(dict(
        pose=dict(T=T.tolist(), source='self_pose: source SAM3 polygon corners + target depth-plane corners -> scale multi-peak + global hypotheses (no FreeReg)',
                  n_source_corners=sp['n_source_corners'],
                  n_target_corners=sp['n_target_corners'],
                  s=sp.get('s'), n_inliers=sp.get('n_inliers'),
                  peaks=[{k: v for k, v in p.items()} for p in (sp['peak_info'].get('peaks', []) if sp.get('peak_info') else [])],
                  hypotheses=[dict(n=h['n'], s=h['s'], score=h['score']) for h in sp.get('hypotheses', [])],
                  pose_solve_s=t_pose),
        rounds=res['rounds'], verified_prompts=res['verified_prompts'],
        active_prompts=res['active_prompts'],
        source_verify=res['source_verify']['prompts'],
        merge_final={k: v for k, v in res['merge_final'].items() if k != 'plane_normals'},
        edges=edges, corners=corners, total_time=res['total_time'],
        ablation=dict(
            B0_single_side=dict(n_edges=len(base['edges']),
                                types=dict(Counter(e['type'] for e in base['edges'])),
                                n_corners=len(base['corners'])),
            B1_fixed_bg_hybrid=dict(n_edges=b1['n_edges'], types=b1['types']),
            B2_hybrid_source_merge_no_filter=dict(
                n_edges=res['rounds'][0]['edges_raw'] if res['rounds'] else 0),
            B3_full_cross_modal=dict(n_edges=len(edges), types=dict(ct),
                                     n_corners=len(corners))),
        offline_depth_diagnostic=diag)),
        open(out / 'cross_modal_result.json', 'w'), indent=1, ensure_ascii=False)
    print('saved', out)


if __name__ == '__main__':
    main()
