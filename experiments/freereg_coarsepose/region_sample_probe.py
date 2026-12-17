"""Region-growing + boundary-containment probe for cloud-side structures.
No GT, no training, no manual labels. Outputs visual samples only when run via make_region_samples.py."""
import sys, json, time, argparse
from pathlib import Path
from collections import deque
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from experiments.freereg_coarsepose import adaptive_features as AF

ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_edgepx import dense_points as DP
from experiments.freereg_biedge.edge_depth_v2 import moment_normals_valid, crossing_number
from experiments.freereg_arch import data_io


def norm_smooth(D, valid, sigma=1.5):
    Dv = np.where(valid, D, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(Dv * valid.astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    return np.where(valid & (den > 1e-3), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)


def _plane_fit(Xm):
    cen = Xm.mean(0)
    Xc = Xm - cen
    if len(Xc) > 4000:
        idx = np.linspace(0, len(Xc) - 1, 4000).astype(int)
        Xs = Xc[idx]
    else:
        Xs = Xc
    _, _, vt = np.linalg.svd(Xs, full_matrices=False)
    rn = vt[2].astype(np.float64)
    rn /= max(np.linalg.norm(rn), 1e-12)
    rms = float(np.sqrt(np.mean((Xc @ rn) ** 2)))
    return rn.astype(np.float32), cen.astype(np.float32), rms


def _fit_with_p90(pts):
    cen = pts.mean(0)
    sub = pts if len(pts) <= 4000 else pts[np.linspace(0, len(pts) - 1, 4000).astype(int)]
    _, _, vt = np.linalg.svd(sub - cen, full_matrices=False)
    n = vt[2].astype(np.float64); n /= max(np.linalg.norm(n), 1e-12)
    dist = np.abs((pts - cen) @ n)
    return n.astype(np.float32), cen.astype(np.float32), float(np.sqrt(np.mean(dist ** 2))), float(np.percentile(dist, 90))


def _fill_mask(mem, H, W):
    m = np.zeros((H, W), np.uint8)
    m[mem[:, 0], mem[:, 1]] = 1
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fm = np.zeros((H, W), np.uint8)
    if cnts:
        cv2.drawContours(fm, cnts, -1, 1, thickness=-1)
    return fm.astype(bool)


def extract_regions(D, K, stride=2, local_ang=16.0, global_ang=32.0, jump_thr=0.08,
                    plane_tol=0.12, min_px=180, min_keep=30, max_rms=0.10, min_seed=6,
                    merge_ang=20.0, merge_rms=0.12, merge_dist=0.12, merge_iters=20,
                    absorb_ang=30.0, absorb_tol=0.10, absorb_iters=4,
                    frag_merge=True, frag_ratio=0.10, frag_dom=0.85,
                    frag_dist=0.08, frag_ang=75.0,
                    plane_complete=True, plane_small_n=1500, plane_gap=3,
                    plane_rms=0.10, plane_p90=0.16,
                    plane_attach_radius=2, plane_attach_tol=0.04,
                    plane_cluster_attach_tol=0.12, plane_cluster_attach_radius=5,
                    plane_attach_iters=2,
                    contain_ratio=0.80, contain_frac=0.55,
                    crease_deg=18.0, occl_jump=0.085,
                    suppress_inner_boundary=True, min_boundary_comp=8,
                    noise_adaptive=False, sigma_ref=0.0023,
                    sigma_clip=(0.5, 2.0)):
    t0 = time.time()
    D = np.asarray(D, np.float32)
    valid = np.isfinite(D) & (D > 0.1)
    D = np.where(valid, D, 0.0).astype(np.float32)
    Dsm = norm_smooth(D, valid, 1.5)
    Nf, _, _, Xf = moment_normals_valid(Dsm, valid, K, win=25)
    dot = np.sum(Nf * Xf, 2); Nf[(dot > 0) & valid] *= -1
    for k in range(3):
        Nf[..., k] = cv2.GaussianBlur(Nf[..., k] * valid.astype(np.float32), (0, 0), 1.5)
    Nf /= np.maximum(np.linalg.norm(Nf, axis=2, keepdims=True), 1e-9)
    s = int(stride)
    ys0 = np.arange(0, D.shape[0], s); xs0 = np.arange(0, D.shape[1], s)
    yy, xx = np.meshgrid(ys0, xs0, indexing='ij')
    Dc = D[yy, xx]; vc = valid[yy, xx]; Nc = Nf[yy, xx].copy()
    H, W = Dc.shape
    X = np.zeros((H, W, 3), np.float32)
    X[..., 0] = (xx - K[0, 2]) / K[0, 0] * Dc
    X[..., 1] = (yy - K[1, 2]) / K[1, 1] * Dc
    X[..., 2] = Dc

    # ---------- 0. optional local-noise normalization (D1/D2) ----------
    adaptive_scale = 1.0
    sigma_med = None
    if bool(noise_adaptive):
        sig = AF.local_depth_noise_scale(X, Nc, vc)
        sigma_med = float(np.median(sig[vc])) if vc.any() else float(sigma_ref)
        adaptive_scale = float(np.clip(sigma_med / max(float(sigma_ref), 1e-9),
                                      float(sigma_clip[0]), float(sigma_clip[1])))
        # scale metric thresholds only; angular/pixel/count thresholds stay fixed
        jump_thr = float(jump_thr) * adaptive_scale
        plane_tol = float(plane_tol) * adaptive_scale
        max_rms = float(max_rms) * adaptive_scale
        merge_rms = float(merge_rms) * adaptive_scale
        merge_dist = float(merge_dist) * adaptive_scale
        absorb_tol = float(absorb_tol) * adaptive_scale
        frag_dist = float(frag_dist) * adaptive_scale
        plane_rms = float(plane_rms) * adaptive_scale
        plane_p90 = float(plane_p90) * adaptive_scale
        plane_attach_tol = float(plane_attach_tol) * adaptive_scale
        plane_cluster_attach_tol = float(plane_cluster_attach_tol) * adaptive_scale
        occl_jump = float(occl_jump) * adaptive_scale

    # ---------- 1. seed growth with local continuity ----------
    labels = np.full((H, W), -1, np.int32)
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    cos_loc = np.cos(np.radians(local_ang)); cos_glob = np.cos(np.radians(global_ang))
    raw = {}; rid = 0
    for sy in range(H):
        for sx in range(W):
            if not vc[sy, sx] or labels[sy, sx] != -1:
                continue
            n0 = Nc[sy, sx]; nn = float(np.linalg.norm(n0))
            if nn < 0.5:
                labels[sy, sx] = -2; continue
            n0 = (n0 / nn).astype(np.float32)
            p0 = X[sy, sx]
            q = deque([(sy, sx)]); labels[sy, sx] = rid
            mem = [(sy, sx)]
            while q:
                py, px = q.popleft()
                npn = Nc[py, px]; npl = float(np.linalg.norm(npn))
                if npl < 0.5: continue
                npn = (npn / npl).astype(np.float32)
                for dy, dx in nbrs:
                    qy, qx = py + dy, px + dx
                    if not (0 <= qy < H and 0 <= qx < W): continue
                    if not vc[qy, qx] or labels[qy, qx] != -1: continue
                    if abs(float(Dc[qy, qx] - Dc[py, px])) > jump_thr: continue
                    nq = Nc[qy, qx]; nnq = float(np.linalg.norm(nq))
                    if nnq < 0.5: continue
                    nq = nq / nnq
                    if abs(float(nq @ npn)) < cos_loc: continue
                    if abs(float(nq @ n0)) < cos_glob: continue
                    if abs(float((X[qy, qx] - p0) @ n0)) > plane_tol: continue
                    labels[qy, qx] = rid
                    mem.append((qy, qx)); q.append((qy, qx))
            if len(mem) < max(3, int(min_px)):
                labels[np.asarray(mem)[:, 0], np.asarray(mem)[:, 1]] = -2
            else:
                raw[rid] = len(mem); rid += 1

    def rebuild_regions(labels_in):
        regs = {}
        ys, xs = np.nonzero(labels_in >= 0)
        ls = labels_in[ys, xs]
        if len(ls) == 0: return regs
        order = np.argsort(ls, kind='stable'); ls = ls[order]; ys = ys[order]; xs = xs[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ls)) + 1]; ends = np.r_[starts[1:], len(ls)]
        for a, b in zip(starts, ends):
            lab = int(ls[a])
            mem = np.stack([ys[a:b], xs[a:b]], 1).astype(np.int32)
            if len(mem) < max(3, int(min_seed)):
                continue
            Xm = X[mem[:, 0], mem[:, 1]]
            n, cen, rms = _plane_fit(Xm)
            regs[lab] = dict(members=mem, n=len(mem), normal=n, centroid=cen, rms=rms)
        return regs

    regs = rebuild_regions(labels)
    # drop labels that failed min_seed
    for lab in [int(v) for v in np.unique(labels) if v >= 0]:
        if lab not in regs:
            labels[labels == lab] = -2

    # ---------- 2. merge adjacent coplanar pieces (same-plane over-segmentation) ----------
    cos_merge = np.cos(np.radians(merge_ang))
    def adjacent_pairs(labels_in):
        pairs = set()
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if dy == 0:
                a = labels_in[:, :-1]; b = labels_in[:, 1:]
            elif dx == 0:
                a = labels_in[:-1, :]; b = labels_in[1:, :]
            elif dx == 1:
                a = labels_in[:-1, :-1]; b = labels_in[1:, 1:]
            else:
                a = labels_in[:-1, 1:]; b = labels_in[1:, :-1]
            m = (a >= 0) & (b >= 0) & (a != b)
            if not m.any(): continue
            aa = a[m].astype(np.int64); bb = b[m].astype(np.int64)
            lo = np.minimum(aa, bb); hi = np.maximum(aa, bb)
            for x, y in set(zip(lo.tolist(), hi.tolist())):
                pairs.add((x, y))
        return pairs

    for _it in range(int(merge_iters)):
        pairs = adjacent_pairs(labels)
        cand = []
        for ra, rb in pairs:
            if ra not in regs or rb not in regs: continue
            A, B = regs[ra], regs[rb]
            ang = float(np.degrees(np.arccos(np.clip(abs(float(A['normal'] @ B['normal'])), 0, 1))))
            if ang > merge_ang: continue
            # centroid-to-other-plane distances (sanity gate)
            dA = abs(float((B['centroid'] - A['centroid']) @ A['normal']))
            dB = abs(float((A['centroid'] - B['centroid']) @ B['normal']))
            if max(dA, dB) > merge_dist: continue
            mem = np.concatenate([A['members'], B['members']], 0)
            Xm = X[mem[:, 0], mem[:, 1]]
            n, cen, rms = _plane_fit(Xm)
            if rms > merge_rms: continue
            # combined plane must remain close to both original normals
            if abs(float(n @ A['normal'])) < cos_merge or abs(float(n @ B['normal'])) < cos_merge: continue
            score = rms + 0.001 * ang
            cand.append((score, ra, rb, mem, n, cen, rms))
        if not cand: break
        cand.sort(key=lambda z: z[0])
        used = set(); changed = False
        for _, ra, rb, mem, n, cen, rms in cand:
            if ra in used or rb in used: continue
            if ra not in regs or rb not in regs: continue
            labels[labels == rb] = ra
            regs[ra] = dict(members=mem, n=len(mem), normal=n, centroid=cen, rms=rms)
            del regs[rb]
            used.add(ra); used.add(rb); changed = True
        if not changed: break

    # ---------- 3. absorb unlabeled same-plane fragments into adjacent region ----------
    cos_abs = np.cos(np.radians(absorb_ang))
    def absorb_unlabeled():
        for _ in range(int(absorb_iters)):
            changed = False
            todo_y, todo_x = np.nonzero(vc & (labels < 0))
            if len(todo_y) == 0: break
            # compute assignments from current snapshot to avoid order bias
            newlab = labels.copy(); assigned = 0
            for y, x in zip(todo_y, todo_x):
                best = None; bestscore = -1
                p = X[y, x]
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0: continue
                        qy, qx = y + dy, x + dx
                        if not (0 <= qy < H and 0 <= qx < W): continue
                        lr = int(labels[qy, qx])
                        if lr < 0 or lr not in regs: continue
                        if abs(float(Dc[y, x] - Dc[qy, qx])) > jump_thr: continue
                        R = regs[lr]
                        nrm = Nc[y, x]; nn = float(np.linalg.norm(nrm))
                        if nn < 0.5: continue
                        nrm = nrm / nn
                        if abs(float(nrm @ R['normal'])) < cos_abs: continue
                        if abs(float((p - R['centroid']) @ R['normal'])) > absorb_tol: continue
                        score = float(nrm @ R['normal'])
                        if score > bestscore:
                            bestscore = score; best = lr
                if best is not None:
                    newlab[y, x] = best; assigned += 1
            if assigned:
                labels[:] = newlab
                changed = True
            if not changed: break
        return rebuild_regions(labels)

    regs = absorb_unlabeled()
    # retain only live labels
    live = set(regs)
    bad = (labels >= 0) & ~np.isin(labels, list(live))
    labels[bad] = -2

    # ---------- 4. region containment (brick inside windshield -> absorb brick) ----------
    suppressed_regions = 0
    fills = {}
    for lab, R in regs.items():
        fills[lab] = _fill_mask(R['members'], H, W)
    erased = set()
    for ra in sorted(regs, key=lambda r: regs[r]['n']):
        if ra in erased: continue
        A = regs[ra]
        best = None; best_area = -1
        for rb in sorted(regs, key=lambda r: -regs[r]['n']):
            if rb == ra or rb in erased: continue
            B = regs[rb]
            if A['n'] > contain_ratio * B['n']: continue
            inside = fills[rb][A['members'][:, 0], A['members'][:, 1]].mean()
            if inside >= contain_frac and B['n'] > best_area:
                best = rb; best_area = B['n']
        if best is not None:
            labels[labels == ra] = best
            erased.add(ra); suppressed_regions += 1
    for ra in erased:
        regs.pop(ra, None)
    regs = rebuild_regions(labels)

    # ---------- 4b. merge a few embedded fragments into surrounding regions ----------
    # Purely a pixel relabel on top of the fixed segmentation above: a small
    # region is reassigned to its dominant adjacent region when it is tiny,
    # almost fully surrounded by that region, and lies on/near its plane with a
    # compatible normal.  No pixel is dropped; the labeled set is unchanged.
    frag_merged = []
    if bool(frag_merge) and float(frag_ratio) > 0:
        n_labeled_before = int((labels >= 0).sum())
        for _ in range(4):
            # shared boundary lengths between retained regions
            adj = {}
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if dy == 0:
                    a, b = labels[:, :-1], labels[:, 1:]
                elif dx == 0:
                    a, b = labels[:-1, :], labels[1:, :]
                elif dx == 1:
                    a, b = labels[:-1, :-1], labels[1:, 1:]
                else:
                    a, b = labels[:-1, 1:], labels[1:, :-1]
                m = (a >= 0) & (b >= 0) & (a != b)
                if not m.any(): continue
                for x, y in zip(a[m].ravel(), b[m].ravel()):
                    key = (min(int(x), int(y)), max(int(x), int(y)))
                    adj[key] = adj.get(key, 0) + 1
            per = {}; best = {}
            for (ra, rb), cnt in adj.items():
                if ra not in regs or rb not in regs: continue
                per[ra] = per.get(ra, 0) + cnt; per[rb] = per.get(rb, 0) + cnt
                for a_, b_ in ((ra, rb), (rb, ra)):
                    if a_ not in best or cnt > best[a_][1]:
                        best[a_] = (b_, cnt)
            merged_this = 0
            for ra in sorted(list(regs), key=lambda r: regs[r]['n']):
                if ra not in regs or ra not in best or ra not in per: continue
                A = regs[ra]; rb, cnt = best[ra]
                if rb not in regs: continue
                B = regs[rb]
                if A['n'] > float(frag_ratio) * B['n']: continue
                dom = cnt / max(per.get(ra, 1), 1)
                if dom < float(frag_dom): continue
                ang = float(np.degrees(np.arccos(np.clip(abs(float(A['normal'] @ B['normal'])), 0, 1))))
                if ang > float(frag_ang): continue
                dA = abs(float((A['centroid'] - B['centroid']) @ B['normal']))
                if dA > float(frag_dist): continue
                # merge: reassign every pixel of A to B (no deletion)
                labels[labels == ra] = rb
                frag_merged.append(dict(small=int(ra), big=int(rb), n=int(A['n']),
                                        dom=round(float(dom), 3), ang=round(float(ang), 1),
                                        plane_dist=round(float(dA), 4)))
                del regs[ra]; merged_this += 1
            if merged_this == 0:
                break
            regs2 = rebuild_regions(labels)
            regs.clear(); regs.update(regs2)
            for lab in [int(v) for v in np.unique(labels) if v >= 0]:
                if lab not in regs:
                    raise RuntimeError(f'fragment merge unexpectedly lost label {lab}')
        if int((labels >= 0).sum()) != n_labeled_before:
            raise RuntimeError('fragment merge changed labeled pixel count')

    # ---------- 4c. fragmented-plane completion ----------
    # Broken point sets often form parallel lines with missing points between
    # them (monitor screen, tabletop).  Cheap pixel-connectivity segmentation
    # leaves many small coplanar fragments; here we link fragments across small
    # image gaps by joint-plane fitting, merge connected coplanar clusters (>=3
    # fragments), then attach nearby unlabeled line points lying on the plane.
    plane_merges = []
    n_gap_attached = 0
    if bool(plane_complete):
        # (i) graph of small coplanar fragments allowing small gaps between them
        for _round in range(4):
            frag_ids = sorted([int(r) for r in regs if regs[r]['n'] < int(plane_small_n)])
            if len(frag_ids) < 3:
                break
            parent = {r: r for r in frag_ids}
            def _find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]; x = parent[x]
                return x
            for r in frag_ids:
                regs[r]['_frag'] = True
            trees = {r: cKDTree(regs[r]['members'][:, ::-1]) for r in frag_ids}
            for i, a in enumerate(frag_ids):
                for b in frag_ids[i + 1:]:
                    A, B = regs[a], regs[b]
                    mina = A['members'].min(0); maxa = A['members'].max(0)
                    minb = B['members'].min(0); maxb = B['members'].max(0)
                    if (mina[0] > maxb[0] + int(plane_gap) or minb[0] > maxa[0] + int(plane_gap) or
                            mina[1] > maxb[1] + int(plane_gap) or minb[1] > maxa[1] + int(plane_gap)):
                        continue
                    sa = A['members'][::max(1, len(A['members']) // 200)][:, ::-1]
                    sb = B['members'][::max(1, len(B['members']) // 200)][:, ::-1]
                    da, _ = trees[b].query(sa); db, _ = trees[a].query(sb)
                    if min(float(da.min()), float(db.min())) > int(plane_gap) + 1.0:
                        continue
                    mem = np.concatenate([A['members'], B['members']], 0)
                    n, cen, rms, p90 = _fit_with_p90(X[mem[:, 0], mem[:, 1]])
                    if rms <= float(plane_rms) and p90 <= float(plane_p90):
                        ra, rb = _find(a), _find(b)
                        if ra != rb:
                            parent[rb] = ra
            comps = {}
            for r in frag_ids:
                comps.setdefault(_find(r), []).append(r)
            merged_any = False
            for root, rs in comps.items():
                if len(rs) < 3:
                    continue
                mem = np.concatenate([regs[r]['members'] for r in rs], 0)
                n, cen, rms, p90 = _fit_with_p90(X[mem[:, 0], mem[:, 1]])
                # whole cluster must still be one planar surface
                if rms > float(plane_rms) or p90 > float(plane_p90):
                    continue
                keep = int(rs[0])
                for r in rs[1:]:
                    labels[labels == r] = keep
                    del regs[r]
                regs[keep] = dict(members=mem, n=len(mem), normal=n,
                                  centroid=cen, rms=rms, p90=p90)
                plane_merges.append(dict(a=keep, merged=[int(r) for r in rs],
                                         n=int(len(mem)), rms=round(float(rms), 4),
                                         p90=round(float(p90), 4)))
                merged_any = True
            if not merged_any:
                break
            regs2 = rebuild_regions(labels)
            regs.clear(); regs.update(regs2)

        # (ii) thin-line unlabeled gap filling on region planes
        for _it in range(int(plane_attach_iters)):
            regs_cur = {}
            for l in np.unique(labels):
                if l < 0: continue
                ys_, xs_ = np.nonzero(labels == l)
                if len(ys_) < 3: continue
                n_, cen_, rms_, p90_ = _fit_with_p90(X[ys_, xs_])
                regs_cur[int(l)] = (n_, cen_)
            unl = vc & (labels < 0)
            ys_u, xs_u = np.nonzero(unl)
            if len(ys_u) == 0:
                break
            newlab = labels.copy(); assigned = 0
            rad = int(plane_attach_radius)
            cluster_ids = set(int(z['a']) for z in plane_merges)
            max_tol_q = max(float(plane_attach_tol), float(plane_cluster_attach_tol))
            rad_big = int(plane_cluster_attach_radius)
            for y, x in zip(ys_u, xs_u):
                p = X[y, x]; best = None; bscore = max_tol_q
                y0, y1 = max(0, y - rad_big), min(H, y + rad_big + 1)
                x0, x1 = max(0, x - rad_big), min(W, x + rad_big + 1)
                sub = labels[y0:y1, x0:x1]
                for ly, lx in zip(*np.nonzero(sub >= 0)):
                    qy_, qx_ = y0 + ly, x0 + lx
                    ql = int(sub[ly, lx])
                    if ql not in regs_cur: continue
                    if ql not in cluster_ids and abs(qy_ - y) > rad:
                        continue
                    if ql not in cluster_ids and abs(qx_ - x) > rad:
                        continue
                    n_, cen_ = regs_cur[ql]
                    d = abs(float((p - cen_) @ n_))
                    tol_q = float(plane_cluster_attach_tol) if ql in cluster_ids else float(plane_attach_tol)
                    if d < tol_q and d < bscore:
                        bscore = d; best = ql
                if best is not None:
                    newlab[y, x] = best; assigned += 1
            if assigned == 0:
                break
            labels[:] = newlab
            n_gap_attached += assigned
        regs = rebuild_regions(labels)
        for r in regs:
            regs[r].pop('_frag', None)

    # ---------- 5. boundaries between final regions / unlabeled same-plane gaps ----------
    bmask = np.zeros((H, W), bool); btype = np.empty((H, W), object); btype[:] = None
    for dy, dx in ((0, 1), (1, 0)):
        a = labels[:H - dy, :W - dx]; b = labels[dy:, dx:]
        va = vc[:H - dy, :W - dx]; vb = vc[dy:, dx:]
        da = Dc[:H - dy, :W - dx]; db = Dc[dy:, dx:]
        ys, xs = np.nonzero(va & vb)
        for y, x in zip(ys, xs):
            la, lb = int(a[y, x]), int(b[y, x])
            if la == lb: continue
            if la < 0 and lb < 0: continue
            jump = abs(float(da[y, x] - db[y, x]))
            if la >= 0 and lb >= 0:
                na, nb = regs[la]['normal'], regs[lb]['normal']
                ang = float(np.degrees(np.arccos(np.clip(abs(float(na @ nb)), 0, 1))))
                typ = 'B' if jump > occl_jump else ('C' if ang >= crease_deg else 'P')
            else:
                if jump <= occl_jump: continue
                typ = 'B'
            for py, px in ((y, x), (y + dy, x + dx)):
                old = btype[py, px]
                if old is None or (typ == 'B' and old != 'B') or (typ == 'C' and old == 'P'):
                    btype[py, px] = typ
            bmask[y, x] = True; bmask[y + dy, x + dx] = True

    # ---------- 6. internal boundary suppression: no boundary inside another region's outer contour ----------
    n_inner_suppressed = 0
    if suppress_inner_boundary:
        keep_ring = np.zeros((H, W), bool)
        for ra, R in regs.items():
            fm = fills.get(ra)
            if fm is None:
                fm = _fill_mask(R['members'], H, W)
            # outer silhouette band of the region (2px thick)
            er = ndi.binary_erosion(fm, structure=np.ones((3, 3)), iterations=2)
            keep_ring |= fm & ~er
        drop = bmask & ~keep_ring
        # Keep boundaries that are shared between two regions on the outer silhouette band.
        # Everything strictly inside a region silhouette is internal and dropped.
        n_inner_suppressed = int(drop.sum())
        if n_inner_suppressed:
            bmask[drop] = False
            btype[drop] = None

    # remove short boundary components per type
    if int(min_boundary_comp) > 0:
        for typ in ('B', 'C', 'P'):
            mt = np.zeros((H, W), bool)
            for y in range(H):
                for x in range(W):
                    if btype[y, x] == typ: mt[y, x] = True
            lab_c, n_c = ndi.label(mt, structure=np.ones((3, 3)))
            if n_c:
                sizes = ndi.sum(mt, lab_c, range(1, n_c + 1))
                keep_ids = np.nonzero(sizes >= int(min_boundary_comp))[0] + 1
                keep = np.isin(lab_c, keep_ids)
                drop2 = mt & ~keep
                if drop2.any():
                    bmask[drop2] = False
                    btype[drop2] = None

    nB = sum(1 for z in btype.ravel() if z == 'B')
    nC = sum(1 for z in btype.ravel() if z == 'C')
    nP = sum(1 for z in btype.ravel() if z == 'P')
    info = dict(time_s=time.time() - t0, n_regions=len(regs), n_suppressed=suppressed_regions,
                n_inner_boundary_suppressed=n_inner_suppressed,
                n_frag_merged=len(frag_merged), frag_merged_px=int(sum(z['n'] for z in frag_merged)),
                frag_merged=frag_merged,
                n_plane_merges=len(plane_merges), plane_merges=plane_merges,
                n_gap_attached=int(n_gap_attached),
                noise_adaptive=bool(noise_adaptive),
                adaptive_scale=float(adaptive_scale),
                sigma_med=(None if sigma_med is None else float(sigma_med)),
                n_boundary_px=int(bmask.sum()), n_B=nB, n_C=nC, n_P=nP,
                valid_frac=float(vc.mean()), H=H, W=W, stride=s,
                ys0=ys0, xs0=xs0)
    return dict(labels=labels, bmask=bmask, btype=btype, info=regs,
                suppressed=set(range(suppressed_regions)),
                Dc=Dc, vc=vc, Nc=Nc, X=X, meta=info)
