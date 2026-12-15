"""E57: visualise the normal-map + 25-px plane-boundary structural edge operator."""
import json
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, '.')
from experiments.freereg_multiedge.common import load_pair  # noqa: E402
from experiments.freereg_multiedge.structedge import structural_edges  # noqa: E402


def normal_rgb(N):
    return np.clip((N + 1) / 2, 0, 1)


def label_rgb(L):
    rng = np.random.default_rng(3)
    cols = rng.uniform(0.25, 1, (max(L.max() + 1, 1), 3))
    out = np.zeros(L.shape + (3,))
    m = L >= 0
    out[m] = cols[L[m]]
    return out


def main(pi=0, out=None):
    P = load_pair(pi)
    t = time.time()
    E = structural_edges(P)
    dt = time.time() - t
    img = P['image']
    H, W = img.shape[:2]
    fig, ax = plt.subplots(2, 3, figsize=(19, 9))
    ax[0, 0].imshow(img); ax[0, 0].set_title('RGB'); ax[0, 0].axis('off')
    ax[0, 1].imshow(normal_rgb(E['N'])); ax[0, 1].set_title('normal map (25 px, DA3)'); ax[0, 1].axis('off')
    ax[0, 2].imshow(label_rgb(E['L'])); ax[0, 2].set_title('plane labels (%d planes)' % len(E['planes'])); ax[0, 2].axis('off')
    im = ax[1, 0].imshow(E['side'], cmap='magma', vmin=0, vmax=60)
    ax[1, 0].set_title('25-px symmetric side-plane angle'); ax[1, 0].axis('off')
    plt.colorbar(im, ax=ax[1, 0], fraction=0.04)
    im = ax[1, 1].imshow(E['label_score'], cmap='magma', vmin=0, vmax=90)
    ax[1, 1].set_title('label-boundary dihedral'); ax[1, 1].axis('off')
    plt.colorbar(im, ax=ax[1, 1], fraction=0.04)
    ax[1, 2].imshow(img, alpha=0.45)
    ys, xs = np.nonzero(E['skeleton'])
    ax[1, 2].scatter(xs, ys, s=0.6, c='cyan')
    ax[1, 2].set_title('structural edges (skeleton, %d px)' % len(xs)); ax[1, 2].axis('off')
    plt.tight_layout()
    out = out or 'idea-stage/figures/e57_struct_edges_%d.png' % pi
    plt.savefig(out, dpi=100, bbox_inches='tight')
    print('saved', out, 'in %.1f s' % dt)
    return dict(pair=pi, planes=len(E['planes']),
                side_px=int(E['side_mask'].sum()),
                label_px=int(E['label_mask'].sum()),
                skeleton_px=int(E['skeleton'].sum()), seconds=round(dt, 1))


if __name__ == '__main__':
    pis = [int(x) for x in sys.argv[1:]] or [0]
    rows = [main(p) for p in pis]
    json.dump(rows, open('experiments/freereg_multiedge/e57_struct_edges.json', 'w'), indent=1)
