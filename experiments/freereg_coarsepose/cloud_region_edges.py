"""Extract classified key-structure edges from cloud-side retained regions.

Input: final retained-region label map (from region_sample_probe.extract_regions),
region plane info, coarse depth and validity.  No GT / no training.

Edges are boundaries between retained regions (or region vs unlabeled where a
depth discontinuity exists), classified as:
  B : depth discontinuity / occlusion boundary
  C : plane crease (dihedral >= crease_deg)
  P : planar seam / weak boundary
Skeletonized to 1-px curves and short components removed.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def _clean(mask, min_comp):
    if min_comp <= 0 or not mask.any():
        return mask
    ll, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, ll, range(1, n + 1))
    keep = np.nonzero(sizes >= int(min_comp))[0] + 1
    return np.isin(ll, keep)


def extract_region_edges(labels, regs, Dc, vc, occl_jump=0.085,
                         crease_deg=22.0, min_comp=8):
    H, W = labels.shape
    # candidate boundary pixels + raw type priority B > C > P
    btype = np.empty((H, W), object); btype[:] = None
    # pair-level region ids (for diagnostics/future matching)
    pair_a = np.full((H, W), -1, np.int32)
    pair_b = np.full((H, W), -1, np.int32)

    for dy, dx in ((0, 1), (1, 0)):
        a = labels[:H - dy, :W - dx]; b = labels[dy:, dx:]
        va = vc[:H - dy, :W - dx]; vb = vc[dy:, dx:]
        da = Dc[:H - dy, :W - dx]; db = Dc[dy:, dx:]
        ys, xs = np.nonzero(va & vb)
        for y, x in zip(ys, xs):
            la, lb = int(a[y, x]), int(b[y, x])
            if la == lb:
                continue
            if la < 0 and lb < 0:
                continue
            jump = abs(float(da[y, x] - db[y, x]))
            if la >= 0 and lb >= 0:
                na, nb = regs[la]['normal'], regs[lb]['normal']
                ang = float(np.degrees(np.arccos(np.clip(
                    abs(float(na @ nb)), 0, 1))))
                if jump > float(occl_jump):
                    typ = 'B'
                elif ang >= float(crease_deg):
                    typ = 'C'
                else:
                    typ = 'P'
            else:
                if jump <= float(occl_jump):
                    continue
                typ = 'B'
            for py, px in ((y, x), (y + dy, x + dx)):
                old = btype[py, px]
                if old is None or (typ == 'B' and old != 'B') or \
                        (typ == 'C' and old == 'P'):
                    btype[py, px] = typ
                    if la >= 0 and lb >= 0:
                        pair_a[py, px] = la; pair_b[py, px] = lb
                    else:
                        pair_a[py, px] = max(la, lb); pair_b[py, px] = -1

    # per-type skeleton + remove short components
    sk = np.zeros((H, W), bool)
    skt = np.empty((H, W), object); skt[:] = None
    counts = {}
    n_seg = {}
    for typ in ('B', 'C', 'P'):
        mt = np.zeros((H, W), bool)
        mt = np.array([[btype[y, x] == typ for x in range(W)]
                       for y in range(H)], bool)
        if not mt.any():
            counts[typ] = 0; n_seg[typ] = 0
            continue
        st = skeletonize(mt)
        st = _clean(st, min_comp)
        sk[st] = True
        skt[st] = typ
        counts[typ] = int(st.sum())
        ll, nn = ndi.label(st, structure=np.ones((3, 3)))
        n_seg[typ] = int(nn)
    # resolve overlaps (should be rare): B > C > P
    if sk.any():
        for typ in ('P', 'C', 'B'):
            # write in increasing priority order; B last
            st = np.array([[skt[y, x] == typ for x in range(W)]
                           for y in range(H)], bool)
            if not st.any(): continue
            # keep only pixels currently assigned and reassign to this type
            skt[st] = typ
    info = dict(n_B=counts['B'], n_C=counts['C'], n_P=counts['P'],
                n_edge_px=int(sk.sum()),
                n_seg_B=n_seg['B'], n_seg_C=n_seg['C'], n_seg_P=n_seg['P'])
    return dict(edge_mask=sk, edge_type=skt, info=info,
                pair_a=pair_a, pair_b=pair_b)
