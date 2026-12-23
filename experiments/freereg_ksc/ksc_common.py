"""KSC-TF minimal Stage0/Stage1 prototype: KSF tokens/relations + D4-KSC tree + D5-KSC MAP.

Training-free, no GT inference, no threshold classification. This is a minimal
feasibility prototype on existing D1-D3 structural caches, not the final method.
"""
from __future__ import annotations
import itertools, numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

ROOT = Path('/home/data/return/paper_exam/FreeReg')
CACHE_BASE = ROOT / 'output/freereg_coarsepose/7scenes/structural_cache'
SRC_DIR = CACHE_BASE / 'src'
TGT_DIR = CACHE_BASE / 'tgt_conf_adap_v2'
VOXEL = 0.20
MAX_TOKENS = 16
MAX_TRIPLES = 10000
NEIGHBOR_TRIPLES = 2
D4_BEAM = 32
SIG_D = 0.60
SIG_N = 0.60
POINT_EVAL = 200
EPS = 1e-12


def load_pair_cache(row):
    s = np.load(SRC_DIR / row['image_file'].replace('.png', '.npz'))
    t = np.load(TGT_DIR / row['cloud_file'].replace('.npy', '.npz'))
    return ({k: np.asarray(s[k], float) for k in ('P', 'NP', 'wP', 'tr')},
            {k: np.asarray(t[k], float) for k in ('P', 'NP', 'wP', 'tr')})


def _normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def extract_ksf_tokens(cloud, voxel=VOXEL, max_tokens=MAX_TOKENS):
    """Voxel-aggregate structural points into fixed-budget geometric tokens.

    Token = weighted centroid + mean unit normal + mass + support count +
    local covariance eigenvalues + mean tangent residual. No hard threshold:
    mass/confidence are continuous weights; top max_tokens is a budget.
    """
    P = np.asarray(cloud['P'], float)
    N = _normalize(np.asarray(cloud['NP'], float))
    w = np.maximum(np.asarray(cloud['wP'], float), 0.0)
    tr = np.asarray(cloud['tr'], float)
    keys = np.floor(P / float(voxel)).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    K0 = len(uniq)
    mass = np.bincount(inv, weights=w, minlength=K0)
    cnt = np.bincount(inv, minlength=K0)
    C = np.stack([np.bincount(inv, weights=w * P[:, d], minlength=K0) /
                  np.maximum(mass, 1e-12) for d in range(3)], axis=1)
    zero = mass <= 0
    if zero.any():
        for j in np.where(zero)[0]:
            C[j] = P[inv == j].mean(0)
    Nsum = np.stack([np.bincount(inv, weights=w * N[:, d], minlength=K0)
                     for d in range(3)], axis=1)
    trs = np.bincount(inv, weights=w * tr, minlength=K0) / np.maximum(mass, 1e-12)
    if zero.any():
        for j in np.where(zero)[0]:
            trs[j] = float(np.mean(tr[inv == j]))
    Nn = _normalize(Nsum)
    # deterministic budget: rank by (mass desc, support desc, voxel coords asc)
    order = np.lexsort((uniq[:, 2], uniq[:, 0], uniq[:, 1], -cnt, -mass))[:max_tokens]
    order = np.sort(order)
    mass_o = mass[order]
    mass_o = mass_o / max(mass_o.sum(), 1e-12)
    eig = np.zeros((len(order), 3))
    for ii, j in enumerate(order):
        m = inv == j
        X = P[m] - C[j]
        if len(X) >= 4:
            ww = w[m]
            cov = (X * ww[:, None]).T @ X / max(ww.sum(), 1e-12)
            eig[ii] = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    return dict(C=C[order], N=Nn[order], mass=mass_o,
                count=cnt[order].astype(float), tr=trs[order],
                eig=eig, voxel=float(voxel))


def token_relations(tokens):
    """Spatial relations between tokens: displacement, distance, abs normal angle."""
    C = tokens['C']; N = tokens['N']; K = len(C)
    i, j = np.triu_indices(K, 1)
    d = C[j] - C[i]
    dist = np.linalg.norm(d, axis=1)
    absdot = np.abs(np.sum(N[i] * N[j], axis=1))
    return dict(i=i, j=j, vec=d, dist=dist, abs_dot=absdot)


def _triangle_invariants(C, N, tri_idx):
    # tri_idx (M,3) indices; invariant = normalized sorted side lengths + sorted pairwise |normal dot|
    Pts = C[tri_idx]  # M,3,3
    d01 = np.linalg.norm(Pts[:, 0] - Pts[:, 1], axis=1)
    d02 = np.linalg.norm(Pts[:, 0] - Pts[:, 2], axis=1)
    d12 = np.linalg.norm(Pts[:, 1] - Pts[:, 2], axis=1)
    sides = np.sort(np.stack([d01, d02, d12], 1), axis=1)
    scale = np.maximum(sides.sum(1, keepdims=True), 1e-9)
    sides_n = sides / scale
    Ns = N[tri_idx]
    a01 = np.abs(np.sum(Ns[:, 0] * Ns[:, 1], 1))
    a02 = np.abs(np.sum(Ns[:, 0] * Ns[:, 2], 1))
    a12 = np.abs(np.sum(Ns[:, 1] * Ns[:, 2], 1))
    ang = np.sort(np.stack([a01, a02, a12], 1), axis=1)
    return np.concatenate([sides_n, ang], axis=1)


def _triangle_order(C, idx):
    """Order triangle vertices by distance from centroid descending (rigid invariant)."""
    pts = C[idx]
    cen = pts.mean(0)
    rad = np.linalg.norm(pts - cen, axis=1)
    return np.argsort(-rad, kind='stable')


def _umeyama(A, B, nA=None, nB=None):
    """Rigid transform mapping A -> B; optional normal-aware normalized fit.

    Point centered residuals are normalized by the constellation RMS radius, so
    adding unit normal rows is dimensionless (no tunable scale weight). Normals
    are already matched by invariant and are in camera frames.
    """
    if len(A) < 3:
        return None
    ca = A.mean(0); cb = B.mean(0)
    Ac = A - ca; Bc = B - cb
    if nA is not None and nB is not None:
        scale = max(float(np.sqrt(np.mean(np.sum(Ac * Ac, axis=1) +
                                           np.sum(Bc * Bc, axis=1)) / 2.0)), 1e-9)
        H = (Ac / scale).T @ (Bc / scale) + nA.T @ nB
    else:
        H = Ac.T @ Bc / max(len(A), 1)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    if d == 0:
        d = 1.0
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def d4_ksc_candidates(src_tok, tgt_tok, beam=D4_BEAM, score_fn=None):
    """D4-KSC minimal constraint-growing hypothesis tree.

    Minimal constraint = 3 token centers (non-collinear triangle). Search
    source/target token triples by geometric invariants (side ratios + normal
    angle cosines), solve rigid pose with Umeyama, keep fixed beam by token
    kernel. No threshold classification / no multi-view stream.
    """
    Cs, Ns = src_tok['C'], src_tok['N']
    Ct, Nt = tgt_tok['C'], tgt_tok['N']
    Ks, Kt = len(Cs), len(Ct)
    if Ks < 3 or Kt < 3:
        I = np.eye(4)[None]
        return I, dict(n_tri_src=0, n_tri_tgt=0, n_pairs=0, n_solved=0,
                       n_unique=1, beam_kept=1, beam=beam, error='few_tokens_identity')
    tris_s = np.array(list(itertools.combinations(range(Ks), 3)), np.int64)
    tris_t = np.array(list(itertools.combinations(range(Kt), 3)), np.int64)
    if len(tris_s) > MAX_TRIPLES:
        tris_s = tris_s[:MAX_TRIPLES]
    if len(tris_t) > MAX_TRIPLES:
        tris_t = tris_t[:MAX_TRIPLES]
    inv_s = _triangle_invariants(Cs, Ns, tris_s)
    inv_t = _triangle_invariants(Ct, Nt, tris_t)
    tree = cKDTree(inv_t)
    kq = min(NEIGHBOR_TRIPLES, len(tris_t))
    _, nn = tree.query(inv_s, k=kq)
    if nn.ndim == 1:
        nn = nn[:, None]
    poses = [np.eye(4)]; poses_raw = []
    n_pairs = 0; n_solved = 0
    for si in range(len(tris_s)):
        src_order = _triangle_order(Cs, tris_s[si])
        for q in range(nn.shape[1]):
            tj = int(nn[si, q]); n_pairs += 1
            tgt_order = _triangle_order(Ct, tris_t[tj])
            si_ord = tris_s[si][src_order]
            tj_ord = tris_t[tj][tgt_order]
            A = Cs[si_ord]; B = Ct[tj_ord]
            nA = Ns[si_ord]; nB = Nt[tj_ord]
            for perm in ((0, 1, 2), (0, 2, 1)):
                pp = list(perm)
                T = _umeyama(A, B[pp])
                if T is None:
                    continue
                if np.linalg.det(T[:3, :3]) < 0.5:
                    continue
                poses.append(T); n_solved += 1
    poses = np.asarray(poses)
    # Dedup by rounded pose (fixed quantized key, no threshold classification)
    keys = np.round(poses[:, :3, 3] / 1e-4).astype(np.int64).tolist()
    rotkeys = np.round(poses[:, :3, :3].reshape(len(poses), -1) / 1e-3).astype(np.int64).tolist()
    seen = set(); uniq = []
    for q in range(len(poses)):
        key = (tuple(rotkeys[q]), tuple(keys[q]))
        if key not in seen:
            seen.add(key); uniq.append(q)
    poses = poses[np.asarray(uniq, np.int64)]
    # Beam ranking uses the unified structural likelihood (point structural
    # kernel) when supplied; otherwise token kernel (module/test default).
    # Using the same evidence family in D4 and D5 avoids losing hypotheses to
    # the unreliable coarse token kernel. Fixed beam budget, no threshold.
    if score_fn is None:
        scores = np.array([token_loglik(T, src_tok, tgt_tok) for T in poses])
    else:
        scores = np.array([float(score_fn(T)) for T in poses])
    order = np.argsort(-np.where(np.isfinite(scores), scores, -np.inf),
                       kind='stable')[:int(beam)]
    return poses[order], dict(n_tri_src=len(tris_s), n_tri_tgt=len(tris_t),
                              n_pairs=n_pairs, n_solved=n_solved,
                              n_unique=int(len(uniq)), beam_kept=int(len(order)),
                              beam=beam)


def _token_kernel_direction(Cs, Ns, ms, Ct, Nt, mt, sig_d=SIG_D):
    d = Cs[:, None, :] - Ct[None, :, :]
    d2 = np.sum(d * d, axis=2)
    dot = np.abs(np.sum(Ns[:, None, :] * Nt[None, :, :], axis=2))
    k = (np.exp(-0.5 * d2 / (sig_d * sig_d)) *
         (0.2 + 0.8 * dot * dot))
    w = ms[:, None] * mt[None, :]
    return float(np.sum(w * k) / max(ms.sum() * mt.sum(), EPS))


def token_loglik(T, src_tok, tgt_tok, sig_d=SIG_D):
    """Symmetric fixed-denominator token kernel (F0 partial-observation factor)."""
    T = np.asarray(T, float); R = T[:3, :3]; t = T[:3, 3]
    St = src_tok['C'] @ R.T + t
    Sn = src_tok['N'] @ R.T
    f = _token_kernel_direction(St, Sn, src_tok['mass'],
                                tgt_tok['C'], tgt_tok['N'], tgt_tok['mass'], sig_d)
    Tinv = np.eye(4); Tinv[:3, :3] = R.T; Tinv[:3, 3] = -R.T @ t
    Bt = tgt_tok['C'] @ R + Tinv[:3, 3]
    Bn = tgt_tok['N'] @ R
    r = _token_kernel_direction(Bt, Bn, tgt_tok['mass'],
                                src_tok['C'], src_tok['N'], src_tok['mass'], sig_d)
    return float(np.log(max(0.5 * (f + r), EPS)))


def point_loglik(T, scloud, tcloud, n_eval=POINT_EVAL):
    """Fixed-denominator continuous point-to-plane structural likelihood (no GT)."""
    P = np.asarray(scloud['P'], float)[::max(1, len(scloud['P']) // n_eval)][:n_eval]
    N = _normalize(np.asarray(scloud['NP'], float)[::max(1, len(scloud['NP']) // n_eval)][:n_eval])
    wP = np.asarray(scloud['wP'], float)[::max(1, len(scloud['P']) // n_eval)][:n_eval]
    Q = np.asarray(tcloud['P'], float)[::max(1, len(tcloud['P']) // n_eval)][:n_eval]
    NQ = _normalize(np.asarray(tcloud['NP'], float)[::max(1, len(tcloud['NP']) // n_eval)][:n_eval])
    wQ = np.asarray(tcloud['wP'], float)[::max(1, len(tcloud['P']) // n_eval)][:n_eval]
    R = T[:3, :3]; t = T[:3, 3]
    pt = P @ R.T + t
    treeQ = cKDTree(tcloud['P'])
    treeP = cKDTree(scloud['P'])
    d, j = treeQ.query(pt, k=1)
    rr = pt - np.asarray(tcloud['P'], float)[j]
    rn = np.sum(rr * NQ[j], 1)
    rt2 = np.maximum(np.sum(rr * rr, 1) - rn * rn, 0.0)
    al = np.maximum(np.sum((N @ R.T) * NQ[j], 1), 0.0)
    cw = wP * wQ[j]
    f = float(np.mean(cw * np.exp(-0.5 * ((rn / 0.15) ** 2 + rt2 / (0.40 ** 2))) *
                      (0.2 + 0.8 * al * al)))
    Tinv = np.linalg.inv(T)
    qs = Q @ Tinv[:3, :3].T + Tinv[:3, 3]
    d2, j2 = treeP.query(qs, k=1)
    rr2 = qs - np.asarray(scloud['P'], float)[j2]
    rn2 = np.sum(rr2 * N[j2], 1)
    rt22 = np.maximum(np.sum(rr2 * rr2, 1) - rn2 * rn2, 0.0)
    al2 = np.maximum(np.sum((NQ @ Tinv[:3, :3].T) * N[j2], 1), 0.0)
    cw2 = wQ * wP[j2]
    b = float(np.mean(cw2 * np.exp(-0.5 * ((rn2 / 0.15) ** 2 + rt22 / (0.40 ** 2))) *
                       (0.2 + 0.8 * al2 * al2)))
    return float(np.log(max(0.5 * (f + b), EPS)))


class D5Scorer:
    """Prebuilt fixed-evidence continuous scorer for fast minimal D5-KSC runs."""
    def __init__(self, src_tok, tgt_tok, scloud, tcloud, n_eval=POINT_EVAL):
        self.src_tok = src_tok; self.tgt_tok = tgt_tok
        P = np.asarray(scloud['P'], float); N = _normalize(np.asarray(scloud['NP'], float))
        Q = np.asarray(tcloud['P'], float); NQ = _normalize(np.asarray(tcloud['NP'], float))
        wP = np.asarray(scloud['wP'], float); wQ = np.asarray(tcloud['wP'], float)
        step = max(1, len(P) // n_eval)
        self.P = P[::step][:n_eval]; self.N = N[::step][:n_eval]; self.wP = wP[::step][:n_eval]
        self.Q = Q[::step][:n_eval]; self.NQ = NQ[::step][:n_eval]; self.wQ = wQ[::step][:n_eval]
        self.allP = P; self.allNQ = NQ; self.allQ = Q; self.allN = N
        self.allwP = wP; self.allwQ = wQ
        self.treeQ = cKDTree(Q); self.treeP = cKDTree(P)

    def point_loglik(self, T):
        R = T[:3, :3]; t = T[:3, 3]
        pt = self.P @ R.T + t
        _, j = self.treeQ.query(pt, k=1)
        rr = pt - self.allQ[j]
        rn = np.sum(rr * self.allNQ[j], 1)
        rt2 = np.maximum(np.sum(rr * rr, 1) - rn * rn, 0.0)
        al = np.maximum(np.sum((self.N @ R.T) * self.allNQ[j], 1), 0.0)
        f = float(np.mean(self.wP * self.allwQ[j] *
                          np.exp(-0.5 * ((rn / 0.15) ** 2 + rt2 / (0.40 ** 2))) *
                          (0.2 + 0.8 * al * al)))
        Tinv = np.linalg.inv(T)
        qs = self.Q @ Tinv[:3, :3].T + Tinv[:3, 3]
        _, j2 = self.treeP.query(qs, k=1)
        rr2 = qs - self.allP[j2]
        n2 = self.allN[j2]
        nqt = self.NQ @ Tinv[:3, :3].T
        rn2 = np.sum(rr2 * n2, 1)
        rt22 = np.maximum(np.sum(rr2 * rr2, 1) - rn2 * rn2, 0.0)
        al2 = np.maximum(np.sum(nqt * n2, 1), 0.0)
        b = float(np.mean(self.wQ * self.allwP[j2] *
                          np.exp(-0.5 * ((rn2 / 0.15) ** 2 + rt22 / (0.40 ** 2))) *
                          (0.2 + 0.8 * al2 * al2)))
        return float(np.log(max(0.5 * (f + b), EPS)))

    def components(self, T):
        return (float(token_loglik(T, self.src_tok, self.tgt_tok)),
                float(self.point_loglik(T)))

    def score(self, T):
        a, b = self.components(T)
        return float(a + b)

def d5_ksc_score(T, src_tok, tgt_tok, scloud, tcloud):
    """Unified minimal D5-KSC log-likelihood: token + point structural factors."""
    return float(token_loglik(T, src_tok, tgt_tok) +
                 point_loglik(T, scloud, tcloud))



def extract_surfel_tokens(cloud, max_tokens=MAX_TOKENS, cell=0.15):
    """Stable structural point tokens: max-weight real point per spatial cell.

    Unlike voxel centroids, token centers are actual observed 3D surface/edge
    points carrying their observed normals; spatial cell only enforces fixed
    token diversity budget; ranking by structural weight is a fixed budget.
    """
    P = np.asarray(cloud['P'], float)
    N = _normalize(np.asarray(cloud['NP'], float))
    w = np.maximum(np.asarray(cloud['wP'], float), 0.0)
    keys = np.floor(P / float(cell)).astype(np.int64)
    # group cells deterministically; choose max-weight point within cell
    order = np.lexsort((np.arange(len(P)), -w))
    seen = set(); sel = []
    for ii in order:
        key = tuple(keys[ii])
        if key in seen:
            continue
        seen.add(key); sel.append(int(ii))
        if len(sel) >= int(max_tokens):
            break
    sel = np.asarray(sel, np.int64)
    mass = w[sel]
    mass = mass / max(mass.sum(), 1e-12)
    return dict(C=P[sel].copy(), N=N[sel].copy(), mass=mass,
                count=np.ones(len(sel)), tr=np.asarray(cloud['tr'], float)[sel],
                eig=np.zeros((len(sel), 3)), voxel=float(cell))


def d4_pair_candidates(src_tok, tgt_tok, beam=D4_BEAM, score_fn=None,
                       neighbor_pairs=2):
    """D4-KSC oriented point-pair seed (PPF-style invariant, fixed budget).

    Minimal constraint = pair of oriented structural points: distance,
    |normal·line|, |normal-normal| invariant; frames from two normals give R,
    first point gives t. Legal SE(3) only; beam ranked by unified score_fn.
    """
    Cs, Ns = src_tok['C'], _normalize(src_tok['N'])
    Ct, Nt = tgt_tok['C'], _normalize(tgt_tok['N'])
    def pair_features(C, N):
        K = len(C); i, j = np.triu_indices(K, 1)
        d = C[j] - C[i]; dist = np.linalg.norm(d, axis=1)
        u = d / np.maximum(dist[:, None], 1e-12)
        a = np.abs(np.sum(N[i] * u, axis=1)); b = np.abs(np.sum(N[j] * u, axis=1))
        lo = np.minimum(a, b); hi = np.maximum(a, b)
        nn = np.abs(np.sum(N[i] * N[j], axis=1))
        feat = np.stack([dist, lo, hi, nn], axis=1)
        return i, j, feat
    si, sj, fs = pair_features(Cs, Ns)
    ti, tj, ft = pair_features(Ct, Nt)
    if len(fs) == 0 or len(ft) == 0:
        return np.eye(4)[None], dict(n_pairs_src=int(len(fs)), n_pairs_tgt=int(len(ft)),
                                     n_matches=0, n_solved=0, n_unique=1,
                                     beam_kept=1, beam=beam, mode='pair')
    # normalize feature scales by average pair distance (dimensionless matching;
    # all four invariants are geometric ratios/cosines)
    sc = max(float(np.median(fs[:, 0])), 1e-9)
    fs2 = fs.copy(); ft2 = ft.copy()
    fs2[:, 0] /= sc; ft2[:, 0] /= sc
    tree = cKDTree(ft2)
    kq = min(int(neighbor_pairs), len(ft))
    _, nn = tree.query(fs2, k=kq)
    if nn.ndim == 1:
        nn = nn[:, None]
    poses = [np.eye(4)]
    n_matches = 0; n_solved = 0
    for q in range(len(fs)):
        for qq in range(nn.shape[1]):
            tq = int(nn[q, qq]); n_matches += 1
            # both endpoint orientations; unordered invariant, so two mappings
            for a, b in ((ti[tq], tj[tq]), (tj[tq], ti[tq])):
                p1, p2 = Cs[si[q]], Cs[sj[q]]
                n1, n2 = Ns[si[q]], Ns[sj[q]]
                q1, q2 = Ct[a], Ct[b]
                m1, m2 = Nt[a], Nt[b]
                def frame(a, b):
                    u = a / max(np.linalg.norm(a), 1e-12)
                    v = b - u * np.dot(u, b)
                    nv = np.linalg.norm(v)
                    if nv < 1e-6:
                        return None
                    v = v / nv
                    return np.stack([u, v, np.cross(u, v)], axis=1)
                Fs_ = frame(n1, n2); Ft_ = frame(m1, m2)
                if Fs_ is None or Ft_ is None:
                    continue
                R = Ft_ @ Fs_.T
                if np.linalg.det(R) < 0.5:
                    continue
                T = np.eye(4); T[:3, :3] = R; T[:3, 3] = q1 - R @ p1
                poses.append(T); n_solved += 1
    poses = np.asarray(poses, float)
    # dedup rounded pose
    keys_t = np.round(poses[:, :3, 3] / 1e-4).astype(np.int64)
    keys_r = np.round(poses[:, :3, :3].reshape(len(poses), -1) / 1e-3).astype(np.int64)
    seen = set(); uniq = []
    for q in range(len(poses)):
        key = (tuple(keys_r[q]), tuple(keys_t[q]))
        if key not in seen:
            seen.add(key); uniq.append(q)
    poses = poses[np.asarray(uniq, np.int64)]
    if score_fn is None:
        scores = np.array([token_loglik(T, src_tok, tgt_tok) for T in poses])
    else:
        scores = np.array([float(score_fn(T)) for T in poses])
    order = np.argsort(-np.where(np.isfinite(scores), scores, -np.inf),
                       kind='stable')[:int(beam)]
    return poses[order], dict(n_pairs_src=int(len(fs)), n_pairs_tgt=int(len(ft)),
                              n_matches=int(n_matches), n_solved=int(n_solved),
                              n_unique=int(len(uniq)), beam_kept=int(len(order)),
                              beam=beam, mode='pair')

def token_overlap_gt(src_tok, tgt_tok, T_gt, radius=0.10):
    """Offline diagnostic only: token-center overlap under GT pose."""
    R = T_gt[:3, :3]; t = T_gt[:3, 3]
    C = src_tok['C'] @ R.T + t
    d, _ = cKDTree(tgt_tok['C']).query(C, k=1)
    m = src_tok['mass']
    return float(np.sum(m * (d < radius)) / max(m.sum(), EPS))
