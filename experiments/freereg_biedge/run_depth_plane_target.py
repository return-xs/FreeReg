"""Run depth-image-first plane reconstruction + structural edges on pair1 target (implemented via M.load_pair)."""
import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
from experiments.freereg_biedge.depth_plane_target import extract_target_structure_edges


def _jsonify(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, tuple):
        return list(x)
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonify(v) for v in x]
    return x


def main():
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb.shape, Dt.shape)
    raw_path = ROOT / 'data/scannet' / scene / 'query' / f'{tgt}.depth.png'
    raw = np.array(Image.open(raw_path)).astype(np.float32) / 1000.0
    out = ROOT / 'output/freereg_biedge/depth_plane_target_pair1'
    out.mkdir(parents=True, exist_ok=True)
    res = extract_target_structure_edges(raw, Kt, max_edges=120,
                                         view_ns=f'target{tgt}_depth_plane')
    rec, mg = res['rec'], res['merge']
    D = rec['D_rec']
    edges = res['edges']
    corners = res['corners']
    from collections import Counter
    ct = Counter(ed['type'] for ed in edges)
    print('recon meta', rec['meta'])
    print('merge labels', mg['n_before'], '->', mg['n_after'], 'merged pairs', len(mg['merged']))
    print('edges', len(edges), dict(ct), 'corners', len(corners), 'geom_dropped', res['n_edges_geom_dropped'])
    print('times rec=%.2fs merge=%.2fs extract=%.2fs post=%.2fs total=%.2fs' % (rec['elapsed'], res['merge_time'], res['extract_time'], res['post_time'], res['total_time']))
    print('near planes:')
    for p in rec['near_planes']:
        print(' ', p['id'], 'n=', np.round(p['n'], 2), 'd=', round(p['d'], 3),
              'cnt=', p['count'], 'zmed=', round(p['zmed'], 2),
              'bbox=', p['bbox'], 'comps=', p['components'])
    print('bg planes:', [(p['id'], int(p['count']), round(p['zmed'], 2)) for p in rec['bg_planes']])
    print('edge lengths/types/prov:')
    for ed in edges[:15]:
        print(' ', ed['type'], round(ed['length'], 3), ed['provenance'],
              'support=%.2f' % ed['raw_support_frac'],
              'plane=%d area=%d' % (ed['plane_label'], ed['plane_area_px']))
    # save arrays for notebook
    np.savez_compressed(out / 'target_depth_plane_arrays.npz',
                        raw=raw, D_rec=D, L_raw=rec['L'], L_merged=mg['L'],
                        plane_normals=mg['plane_normals'], plane_d=mg['plane_d'],
                        K=Kt, layer_map=rec['layer_map'],
                        has_near=rec['has_near'], near_mask=rec['near_mask'],
                        skeleton=res['edge_info']['skeleton'],
                        l_mask=res['edge_info']['l_mask'],
                        l_occ=res['edge_info']['l_occ'],
                        l_crease=res['edge_info']['l_crease'],
                        n_sk=res['edge_info']['n_sk'])
    json.dump(_jsonify(dict(meta=rec['meta'], near_planes=rec['near_planes'],
                            bg_planes=rec['bg_planes'],
                            merged=mg['merged'], all_pairs=mg['all_pairs'],
                            edges=edges, corners=corners,
                            times=dict(rec=rec['elapsed'], merge=res['merge_time'],
                                       extract=res['extract_time'],
                                       post=res['post_time'],
                                       total=res['total_time']),
                            stage_times=res['stage_times'],
                            n_edges_before_geom=res['n_edges_before_geom'],
                            n_edges_geom_dropped=res['n_edges_geom_dropped'])),
              open(out / 'target_depth_plane_result.json', 'w'),
              indent=1, ensure_ascii=False)
    print('saved', out)


if __name__ == '__main__':
    main()
