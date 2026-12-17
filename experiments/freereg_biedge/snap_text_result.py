"""Render target-side key structural edges: SNAP text-prompted B masks + depth dihedral C."""
import sys, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, open_clip, cv2
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
ROOT = Path('/home/data/return/paper_exam/FreeReg')
sys.path.insert(0, str(ROOT))
from experiments.freereg_biedge import edge_depth_v2 as E
from experiments.freereg_biedge.baseline_fixes import load_camera_intrinsics
from experiments.freereg_edgecorner import e0c_edge_corner_2x2 as M

def main():
    e, scene, src, tgt, Ds, Dt, Ls, Lt, rgb_s = M.load_pair(1)
    Ks, Kt = load_camera_intrinsics(scene, src, tgt, rgb_s.shape, Dt.shape)
    trgb = np.array(Image.open(ROOT / 'data/scannet/scene0578_01/query/10.color.png').convert('RGB'))
    H, W = Dt.shape
    out = ROOT / 'output/freereg_biedge/snap_text_grid_pair1'
    z = np.load(out / 'snap_text_grid.npz')
    masks = z['masks']; tokens = z['tokens']; scores = z['scores']; vocab = list(z['vocab'])
    py = z['sampled_px_y']; px = z['sampled_px_x']
    # CLIP text matching (raw phrase, SNAP GUI style)
    terms = ['table', 'wall', 'whiteboard', 'chair', 'computer desk', 'monitor', 'floor',
             'water bottle', 'keyboard', 'mouse', 'desk', 'tv', 'bottle']
    clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai', device='cpu')
    clip_model.eval()
    with torch.no_grad():
        tf = F.normalize(clip_model.encode_text(open_clip.tokenize(terms)).float(), p=2, dim=-1)
        mt = F.normalize(torch.from_numpy(tokens).float(), p=2, dim=-1)
        sim = (mt @ tf.T).numpy()
    best_term = sim.argmax(1); best_sim = sim.max(1)
    order = np.argsort(-(best_sim * 0.6 + scores * 0.4))
    keep = []
    for i in order:
        if best_sim[i] < 0.15 or masks[i].sum() < 150 or masks[i].sum() > 6000: continue
        dup = False
        for j in keep:
            mi, mj = masks[i], masks[j]
            inter = (mi & mj).sum(); union = (mi | mj).sum()
            if inter / max(union, 1) > 0.5: dup = True; break
        if not dup: keep.append(int(i))
        if len(keep) >= 12: break
    print('selected SNAP text masks:', [(i, terms[best_term[i]], round(float(best_sim[i]), 2),
                                         round(float(scores[i]), 2), int(masks[i].sum())) for i in keep])
    # map all depth pixels to nearest sampled grid point (2D) -> dense mask images
    tree2 = cKDTree(np.stack([px, py], 1).astype(float))
    all_y, all_x = np.nonzero(Dt > 0)
    dd, nn = tree2.query(np.stack([all_x, all_y], 1).astype(float), k=1)
    colors = plt.cm.tab20(np.linspace(0, 1, 20))[:, :3]
    fig_b = np.zeros((H, W), bool)   # SNAP B boundaries
    fig_c = np.zeros((H, W), bool)   # depth dihedral C
    labels_img = np.zeros((H, W), np.int32) - 1
    for k, i in enumerate(keep):
        mk = masks[i][nn] & (dd <= 3.0)
        img = np.zeros((H, W), bool); img[all_y[mk], all_x[mk]] = True
        img = ndi.binary_closing(img, iterations=2)
        img = ndi.binary_fill_holes(img)
        bd = img & ~ndi.binary_erosion(img, iterations=1)
        fig_b |= bd
        labels_img[img] = k
    # depth C crease candidates from plane-label boundary dihedral
    Tp = M.fit_planes_labels(Lt, Dt, Kt, 14)
    Ltm = np.full_like(Lt, -1)
    for pi, p in enumerate(Tp):
        for lab in p['labels']: Ltm[Lt == lab] = pi
    NT = np.stack([p['n'] for p in Tp])
    lm, lscore = E.label_boundary_fast(Ltm, NT, min_angle=0.0)
    c_mask = lm.astype(bool) & (lscore >= 8.0) & (Dt > 0)
    # thin and keep moderate components
    c_sk = skeletonize(ndi.binary_closing(c_mask, iterations=1))
    fig_c = c_sk
    # depth dihedral C finite segments from target extraction (filtered)
    et, ct, it = E.extract_edges_v2(Dt, Kt, L=Ltm, plane_normals=NT, view_ns='target_dense')
    c_segs = []
    def _proj(x):
        return (Kt[0,0]*x[0]/max(x[2],1e-6)+Kt[0,2], Kt[1,1]*x[1]/max(x[2],1e-6)+Kt[1,2])
    for ed in et:
        if ed['type'] != 'C' or ed['length'] < 0.06 or ed['dihedral'] < 8.0:
            continue
        u0 = _proj(np.asarray(ed['p0'])); u1 = _proj(np.asarray(ed['p1']))
        if np.hypot(u0[0]-u1[0], u0[1]-u1[1]) < 8.0:
            continue
        c_segs.append((u0, u1, float(ed['dihedral'])))
    print('C finite segments:', len(c_segs))
    # visualization: unified depth-pixel coordinate frame for both panels
    B = '#ff2d55'; C = '#00d4ff'; J = '#ffd60a'
    # polygon corners from selected dense masks (data-driven J)
    corners = []
    for k, i in enumerate(keep):
        mk = masks[i][nn] & (dd <= 3.0)
        img = np.zeros((H, W), bool); img[all_y[mk], all_x[mk]] = True
        img = ndi.binary_closing(img, iterations=2)
        img = ndi.binary_fill_holes(img)
        u8 = (img.astype(np.uint8) * 255)
        cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts: continue
        cnt = max(cnts, key=cv2.contourArea)
        per = cv2.arcLength(cnt, True)
        if per < 60: continue
        approx = cv2.approxPolyDP(cnt, max(4.0, 0.025 * per), True).reshape(-1, 2)
        corners.extend(approx.tolist())
    fig, ax = plt.subplots(1, 2, figsize=(18, 8))
    ax[0].imshow(Dt, cmap='turbo')
    ax[0].set_title('target dense depth：SNAP 文本提示 B 轮廓 + 深度二面角 C 折棱 + 角点 J', fontsize=10)
    ax[0].axis('off')
    ax[1].imshow(trgb, extent=[0, W, H, 0])
    ax[1].set_title('target RGB（仅可视化，不参与方法）同坐标叠加', fontsize=10)
    ax[1].axis('off')
    ys_b, xs_b = np.nonzero(fig_b); ys_c, xs_c = np.nonzero(fig_c)
    for a in ax:
        a.scatter(xs_b, ys_b, s=0.45, c=B, alpha=0.8, zorder=4)
        for u0, u1, _d in c_segs:
            a.plot([u0[0], u1[0]], [u0[1], u1[1]], color=C, lw=2.4, solid_capstyle='round', zorder=6)
        if corners:
            cc = np.asarray(corners)
            a.scatter(cc[:, 0], cc[:, 1], s=26, c=J, edgecolors='black', linewidths=0.5, zorder=8)
    # annotate selected text terms at mask centroid (top 6 by area)
    for k, i in enumerate(keep[:6]):
        ids = np.nonzero(masks[i])[0]
        if len(ids) == 0: continue
        cx, cy = px[ids].mean(), py[ids].mean()
        ax[1].text(cx, cy, '%s %.2f' % (terms[best_term[i]], best_sim[i]), fontsize=8,
                   color='black', bbox=dict(fc='white', alpha=0.7, ec='none', pad=1), zorder=9)
    handles = [
        Line2D([0], [0], color=B, lw=2.5, label='SNAP text-prompt masks 外轮廓 → B 候选'),
        Line2D([0], [0], color=C, lw=2.5, label='depth plane-label dihedral ≥8° → C 折棱候选'),
        Line2D([0], [0], marker='o', color=J, markerfacecolor=J, markeredgecolor='black',
               markersize=8, lw=0, label='SNAP mask 多边形主顶点 → 候选角点 J'),
    ]
    ax[1].legend(handles=handles, loc='upper left', fontsize=9, framealpha=0.7,
                 facecolor='black', labelcolor='white', edgecolor='white')
    plt.tight_layout()
    fig.savefig(ROOT / 'idea-stage/figures/snap_text_target_edges.png', dpi=150, bbox_inches='tight')
    # also save selected mask metadata
    json.dump(dict(terms=terms, selected=[dict(mask=i, term=terms[best_term[i]],
                                               text_sim=float(best_sim[i]), iou=float(scores[i]),
                                               area=int(masks[i].sum())) for i in keep],
                   n_b_px=int(fig_b.sum()), n_c_px=int(fig_c.sum())),
              open(out / 'snap_text_selected.json', 'w'), indent=1)
    print('B px', int(fig_b.sum()), 'C px', int(fig_c.sum()), 'corners', len(corners))

if __name__ == '__main__':
    main()
