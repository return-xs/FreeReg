"""Analyze Mask R-CNN instance masks: boundary polygons, corners, overlap with depth edges."""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_biedge import edge_depth_v2 as E
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M

def run():
    out = ROOT / 'output/freereg_biedge/maskrcnn_pair1'
    masks = np.load(out / 'maskrcnn_masks.npz')['masks']
    meta = json.load(open(out / 'maskrcnn_meta.json'))['detections']
    rgb = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
    H, W = rgb.shape[:2]
    # drop exact duplicate/overlapping low-score duplicate instances (e.g. laptop vs tv)
    polys = []
    boundary = np.zeros((H, W), bool)
    for i, m in enumerate(masks):
        u8 = (m.astype(np.uint8) * 255)
        cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        per = cv2.arcLength(c, True)
        eps = max(2.0, 0.012 * per)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        poly = approx.tolist()
        # boundary pixels from contour rasterization
        bm = np.zeros((H, W), np.uint8)
        cv2.drawContours(bm, [c.reshape(-1, 1, 2)], -1, 1, 1)
        boundary |= bm.astype(bool)
        polys.append(dict(i=i, name=meta[i]['name'], score=meta[i]['score'],
                          area=int(m.sum()), polygon=poly, n_corners=len(poly),
                          perimeter=float(per)))
    # depth-edge skeleton for overlap analysis
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb2 = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb2.shape, Dt.shape)
    S = M.fit_planes_labels(Ls, Ds, Ks, 14)
    Ls_m = np.full_like(Ls, -1)
    for pi, p in enumerate(S):
        for lab in p['labels']:
            Ls_m[Ls == lab] = pi
    NS = np.stack([p['n'] for p in S])
    es, cs, inf = E.extract_edges_v2(Ds, Ks, L=Ls_m,
                                     plane_normals=NS, view_ns='source_da3')
    sk = inf['skeleton']
    # 2D boundary may include masks touching image border; restrict metrics to interior
    border = boundary.copy(); border[:3, :] = False; border[-3:, :] = False
    border[:, :3] = False; border[:, -3:] = False
    # mask boundary near extracted structure skeleton / vice versa (within 5 px)
    d_inst = ndi.distance_transform_edt(~boundary)
    d_sk = ndi.distance_transform_edt(~sk)
    # our skeleton pixels that are inside/near some instance mask
    union_mask = masks.any(0)
    # focus on abrupt/object skeleton B pixels vs all
    sk_in = sk & ndi.binary_dilation(union_mask, iterations=3)
    cov_inst_by_sk = float((d_sk[border] <= 5).mean()) if border.any() else 0.0
    cov_sk_by_inst = float((d_inst[sk] <= 5).mean()) if sk.any() else 0.0
    cov_sk_in_by_inst = float((d_inst[sk_in] <= 5).mean()) if sk_in.any() else 0.0
    res = dict(n_instances=len(polys),
               total_polygon_corners=sum(p['n_corners'] for p in polys),
               instance_boundary_px=int(boundary.sum()),
               instance_boundary_near_skel_5px=cov_inst_by_sk,
               skel_near_instance_5px=cov_sk_by_inst,
               skel_inside_inst_near_boundary_5px=cov_sk_in_by_inst,
               skel_inside_inst_px=int(sk_in.sum()),
               polys=polys)
    json.dump(res, open(out / 'instance_analysis.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'polys'}, indent=1))
    for p in polys:
        print(p['i'], p['name'], 'score', round(p['score'], 2), 'area', p['area'],
              'corners', p['n_corners'], 'poly', p['polygon'])

if __name__ == '__main__':
    run()
