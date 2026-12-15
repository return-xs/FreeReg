# freereg_sparse_match (E10)

Sparse rendered-target matching for training-free image-to-point-cloud registration.

## Motivation

At a candidate pose the cloud renders into a depth image whose **structural edge
anchors** are the only target keypoints we have (they carry the 3D identity used
by PnP). On some pairs the visible set is tiny — scene0457_023: 378 targets vs
18k image edge pixels. The E9 front-end (frozen MatchAnything EfficientLoFTR
coarse cross-attention features + mutual NN + Lowe ratio 0.92) then keeps
**0 matches**, so the pair cannot be registered at all.

## What was tried and rejected (GT used only for scoring)

| Fix | Result on the sparse pairs |
|---|---|
| target-centric top-1/3/5/10 | 13-80 matches, precision@5px 0.00 (p5) / 0.07-0.10 (p6) |
| mutual NN without ratio | 21-131 matches, precision 0.00 / 0.08 |
| top-K candidate pools + displacement voting (distinct targets, 40 px / 6 px, S=4) | keeps 60-90% of candidates; precision unchanged (0.03 on p6) |
| translation-prior RANSAC (2-point, fixed R) | wrong consensus (dt 0.32-0.40 m on p6, 0.03 m on p0) |
| USAC 3-point P3P, 5000 iters | 146° / 44° on p5 / p6 — wrong coherent consensus |
| denser render (splat 4/6), hole inpainting, median fill | precision stays 0 on p5 |
| source anchors restricted to validated segments, or edge-map input on both sides | p5 rank improves, PnP still fails; p0 degrades |

**Diagnosis.** Rank of the best *correct* source inside each target's similarity
list (`diag_rank.py`): p5 median percentile 0.51 (correct sources rank no better
than chance — note the proper null for m≈30 correct sources is ≈0.03, so the
descriptor is actively misleading), p6 0.0096 with 36% inside the top-100, p0
0.0008. So sparse-target failure is **not** an assignment/competition problem:
on p5 the frozen LoFTR descriptor has no usable cross-modal signal, and on p6
the wrong matches form a geometrically coherent consensus that robust estimators
prefer.

## Delivered change

Only the frozen front-end changes: **RoMa** (DINOv2 dense matcher, same image /
rendered-depth pair, frozen) replaces EfficientLoFTR. Anchors, RANSAC PnP and the
soft-L1 reprojection refit are shared. RoMa's sampling is seeded (torch + numpy);
three seeds are run and a cell is a **stable pass** when ≥2/3 seeds pass.

Two 3D-support protocols are reported because they answer different claims:

- **edge**: a match's 3D point must be a visible cloud edge point within 3 px,
  otherwise the match is dropped. This is the strict "structural anchor"
  support and is identical for A and B.
- **mixed**: nearest cloud point within 3 px, else the metric rendered depth is
  used to lift the pixel. This widens support for sparse targets but is no
  longer pure edge anchoring (reported separately, not merged into the claim).

An earlier revision passed the *normalised grey depth image* (0-255) to the
depth-lift branch and searched the whole cloud for the nearest point; the review
caught it. The numbers below are after that fix (metric depth, valid-pixel
mask), and the seeds now control RoMa's sampling rather than only cv2's RNG.

## Results (7 pairs x 4 candidate views; pass = RRE <=5 deg and ||dt|| <=0.1 m)

Stable pass (>=2/3 seeds), median over seed-cells:

| protocol | config | stable | strict | median RRE | median RTE |
|---|---|---:|---:|---:|---:|
| edge | A: LoFTR + PnP | 10/28 | 10 | 2.80° | 0.130 m |
| edge | A + refit | 13/28 | 13 | 2.58° | 0.086 m |
| edge | A + refit + line | 12/28 | 12 | 2.54° | 0.087 m |
| edge | B: RoMa + PnP | 9/28 | 8 | 3.44° | 0.126 m |
| edge | **B + refit** | **14/28** | 13 | **2.38°** | **0.077 m** |
| edge | B + refit + line | 14/28 | 13 | 2.50° | 0.073 m |
| mixed | A: LoFTR + PnP | 10/28 | 10 | 2.89° | 0.154 m |
| mixed | A + refit | 13/28 | 13 | 2.63° | 0.086 m |
| mixed | A + refit + line | 12/28 | 12 | 2.55° | 0.094 m |
| mixed | B: RoMa + PnP | 11/28 | 6 | 3.75° | 0.132 m |
| mixed | **B + refit** | **16/28** | 16 | 2.66° | 0.088 m |
| mixed | B + refit + line | 15/28 | 15 | 2.64° | 0.088 m |

Per view (B+refit, stable): edge gt 4/7, rotx5 3/7, roty5 3/7, t0.1 4/7;
mixed gt 5/7, rotx5 5/7, roty5 3/7, t0.1 3/7.

After the fix the gain is **modest and front-end dependent**: with the same
refit, A -> B is 13 -> 16 (mixed) and 13 -> 14 (edge). It is not a breakthrough,
and the two sparse pairs remain failures on the GT view (mixed: scene0457_023
54.0°/1.96 m, scene0457_022 7.8°/0.35 m; edge: p5 n/a, p6 19.5°/0.91 m).

The line term adds no net gain here (mixed 16 -> 15, edge 14 -> 14) and the
support coverage is only 3-14% of matches; E9's positive line result compared
against raw PnP without a refit-only control, so it cannot be attributed to the
line term alone either.

Cost: RoMa ~0.43 s, LoFTR ~0.26 s, 3D association ~0.004 s, PnP+refit ~0.04 s
per 640x480 candidate view on one GPU; RoMa-only front-end ~0.47 s/view. The 3x
FreeReg FPS budget is still unmeasured.

## Files

- `assign.py` — mutual_nn / target-centric assignment variants (negative results)
- `common.py` — anchors and descriptors shared with E9
- `diag_sim.py` — assignment comparison with precision@5px
- `diag_rank.py` — correct-source rank diagnostic
- `diag_render.py` — render density / hole filling test
- `roma_test.py` — RoMa front-end with strict vs lifted 3D association
- `run_e10.py` — the reported experiment (A/B, 4 views, 3 seeds; per-pair JSON + matches;
  `E10_SEED` selects the seed and names the outputs `e10_pair{pi}_seed{sd}.json`)
- `summarize_e10.py` — aggregate table
- `diag_depth_desc.py`, `run_e11.py` — depth-structure descriptor (DA3 vs metric render) diagnostics
- `make_e10_notebooks.py` — per-pair notebooks (`idea-stage/pilots/e10_sparse_notebooks/`);
  each candidate view is drawn as one canvas: left = rendered cloud view, right = RGB,
  correspondence lines crossing the gap (red = LoFTR, cyan = RoMa)

Run from the repo root:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD:/home/data/return/paper_exam/MatchAnything \
  /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  experiments/freereg_sparse_match/run_e10.py 0 1 2 3 4 5 6
```

`return-unicorrn` needs `loguru yacs nvidia-ml-py kornia==0.6.12` for the
MatchAnything/RoMa wrappers (installed for this experiment).

## Open issues

1. Pair 5's front-end has no signal; no assignment or render tweak tried here
   fixes it. It needs a different cross-modal descriptor or a non-correspondence
   mechanism (pose scoring / render verification).
2. B alone (7/28 stable) is not better than A (10/28): the gain comes from RoMa's
   denser matches feeding the robust reprojection refit. Rotx5 regresses under
   B alone — the refit recovers most of it. The line term adds nothing here.
3. The 4 candidate views are GT perturbations, not the real candidate search;
   end-to-end behavior still needs the no-GT candidate generator.
