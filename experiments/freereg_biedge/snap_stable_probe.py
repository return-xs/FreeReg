"""Filter stable SNAP masks (prompt-consensus + compactness + depth discontinuity + raw support)
and combine with depth dihedral C edges for target-side key structural edges."""
import sys, json
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
ROOT = Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0, str(ROOT))
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M
from experiments.freereg_biedge import edge_depth_v2 as E

def main():
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb.shape, Dt.shape)
    raw = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/10.depth.png')).astype(np.float32) / 1000
    H, W = Dt.shape
    out = ROOT / 'output/freereg_biedge/snap_text_grid_pair1'
    z = np.load(out / 'snap_text_grid.npz')
    masks = z['masks']; sc = z['scores']; py = z['sampled_px_y']; px = z['sampled_px_x']
    # 1) prompt-consensus clustering: masks connected if IoU >= 0.5
    t = torch.from_numpy(masks.astype(np.float32)).to('cuda:0')
    areas = t.sum(1).cpu().numpy()
    inter = (t @ t.T).cpu().numpy()
    iou = inter / np.maximum(areas[:, None] + areas[None, :] - inter, 1)
    eligible = np.where(sc >= 0.30)[0]
    adj = csr_matrix(iou[np.ix_(eligible, eligible)] >= 0.5)
    nc, lab = connected_components(adj)
    # raw 3D points
    ry, rx = np.nonzero(raw > 0); rz = raw[ry, rx]
    R = np.stack([(rx - Kt[0, 2]) / Kt[0, 0] * rz,
                  (ry - Kt[1, 2]) / Kt[1, 1] * rz, rz], 1).astype(np.float32)
    rtree = cKDTree(R)
    jump = (np.abs(ndi.sobel(Dt, axis=1)) + np.abs(ndi.sobel(Dt, axis=0))) > 0.08
    tree2 = cKDTree(np.stack([px, py], 1).astype(float))
    ay, ax = np.nonzero(Dt > 0)
    dd, nn = tree2.query(np.stack([ax, ay], 1).astype(float), k=1)
    # depth C edges (same as target result)
    Tp = M.fit_planes_labels(Lt, Dt, Kt, 14); Ltm = np.full_like(Lt, -1)
    for pi, p in enumerate(Tp):
        for lab_id in p['labels']: Ltm[Lt == lab_id] = pi
    NT = np.stack([p['n'] for p in Tp])
    et, ct, it = E.extract_edges_v2(Dt, Kt, L=Ltm, plane_normals=NT, view_ns='target_dense')
    def proj(x): return (Kt[0, 0] * x[0] / max(x[2], 1e-6) + Kt[0, 2], Kt[1, 1] * x[1] / max(x[2], 1e-6) + Kt[1, 2])
    c_segs = []
    for ed in et:
        if ed['type'] == 'C' and ed['length'] >= 0.06 and ed['dihedral'] >= 8.0:
            u0 = proj(np.asarray(ed['p0'])); u1 = proj(np.asarray(ed['p1']))
            if np.hypot(u0[0] - u1[0], u0[1] - u1[1]) >= 8.0:
                c_segs.append([u0[0], u0[1], u1[0], u1[1]])
    # evaluate clusters
    selected = []
    b_mask = np.zeros((H, W), bool)
    mask_fill = np.full((H, W), -1, np.int32)
    for c in range(nc):
        ids = eligible[lab == c]
        if len(ids) < 3: continue
        rep = int(ids[np.argmax(sc[ids])])
        mk = masks[rep][nn] & (dd <= 3.0)
        img = np.zeros((H, W), bool); img[ay[mk], ax[mk]] = True
        img = ndi.binary_closing(img, iterations=2); img = ndi.binary_fill_holes(img)
        if img.sum() < 500 or img.sum() > 60000: continue
        clab, ncomp = ndi.label(img, np.ones((3, 3)))
        sizes = ndi.sum(img, clab, range(1, ncomp + 1)) if ncomp else np.array([0])
        largest = float(sizes.max() / max(img.sum(), 1))
        if ncomp > 4 or largest < 0.85: continue
        bd = img & ~ndi.binary_erosion(img, iterations=1)
        by, bx = np.nonzero(bd)
        B = np.stack([(bx - Kt[0, 2]) / Kt[0, 0] * Dt[by, bx],
                      (by - Kt[1, 2]) / Kt[1, 1] * Dt[by, bx], Dt[by, bx]], 1).astype(np.float32)
        d, _ = rtree.query(B, k=1)
        raw_near = float((d <= 0.05).mean()) if len(d) else 0.0
        # raw boundary coverage: 8 angular bins around centroid
        if len(d):
            cx, cy = bx.mean(), by.mean()
            ang = np.arctan2(by - cy, bx - cx)
            bins = np.clip(((ang + np.pi) / (2 * np.pi) * 8).astype(int), 0, 7)
            ok_bins = set(bins[d <= 0.05]); raw_cov = len(ok_bins) / 8.0
        else:
            raw_cov = 0.0
        jump_frac = float(jump[by, bx].mean()) if len(by) else 0.0
        rec = dict(mask=int(rep), support=int(len(ids)), iou=float(sc[rep]),
                   pix=int(img.sum()), ncomp=int(ncomp), largest=largest,
                   raw_bd_frac=raw_near, raw_cov=raw_cov, jump_bd=jump_frac)
        # stable filter: consensus, compact, boundary at depth discontinuity, raw support
        stable = (len(ids) >= 3 and ncomp <= 4 and largest >= 0.85 and
                  jump_frac >= 0.15 and raw_near >= 0.5)
        rec['stable'] = bool(stable)
        if stable:
            b_mask |= bd
            mask_fill[img] = len(selected)
            selected.append(rec)
    # corners from selected mask contours
    corners = []
    for k in range(len(selected)):
        img = (mask_fill == k)
        u8 = (img.astype(np.uint8) * 255)
        cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts: continue
        cnt = max(cnts, key=cv2.contourArea); per = cv2.arcLength(cnt, True)
        if per < 80: continue
        ap = cv2.approxPolyDP(cnt, max(4.0, 0.025 * per), True).reshape(-1, 2)
        corners.extend(ap.tolist())
    np.savez_compressed(out / 'stable_result_arrays.npz',
                        b_mask=b_mask, c_segs=np.asarray(c_segs, float),
                        corners=np.asarray(corners, float), Dt=Dt)
    json.dump(dict(selected=selected, n_clusters=int(nc), n_stable=len(selected),
                   n_c_segs=len(c_segs), n_corners=len(corners)),
              open(out / 'stable_selection.json', 'w'), indent=1)
    print('clusters', nc, 'stable masks', len(selected))
    for r in selected: print(r)
    print('C segs', len(c_segs), 'corners', len(corners))

if __name__ == '__main__':
    main()
