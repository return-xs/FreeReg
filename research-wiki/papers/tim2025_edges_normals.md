# Retraining-Free Camera Localization in Indoor Point Clouds Using Edges and Normals (IEEE TIM 2025)

- **DOI**: [10.1109/TIM.2025.3597621](https://doi.org/10.1109/TIM.2025.3597621)
- **Venue**: IEEE Transactions on Instrumentation and Measurement, 2025
- **Status**: metadata only. Full text not read (publisher page blocked / paywalled); the summary below comes from the sixth-round reviewer's description and the author publication page, not from the PDF. Treat as a pointer, not a parsed paper.

## Why it matters to FreeReg

The sixth review flagged it as the nearest neighbor: it already combines

- edge reprojection cost,
- a normal-distribution (NID) cost,
- adaptive weighting,
- and retraining-free indoor camera localization against point clouds.

That means "edges + normals + no retraining + weight fusion" is **not by itself a novel contribution** for this project. Our possible delta must be narrower and evidence-backed:

1. image-to-point-cloud with **monocular source depth only** (no target RGB, no trained pose regressor);
2. a **view-normalized** structural comparison (render target metric geometry at the source pose), with a characterized basin;
3. an **identity-free, multi-scale edge residual** with explicit edge-type separation and visibility, plus a verification/abstention rule;
4. honest negative results: crease identity is not identifiable at 6°, VGGT translation is corrupted, edge DT is density-dominated unless direction/identity is added.

## What we still need to check (when full text is available)

- Exact residual forms and whether they use a known initial pose / tracking prior.
- Whether they assume a metric depth sensor (like ours) or a monocular depth with scale.
- Their edge extraction: 3D crease vs depth discontinuity vs image gradient; visibility handling.
- Their evaluation protocol and failure cases; whether they report a basin/attraction radius.
- Runtime: is it real-time, and what is the pair/s?

## Follow-up

- Try to obtain the PDF via the lab network/proxy or interlibrary access; if obtained, replace this note with a full module-by-module analysis (innovation, module roles, failure modes, conditions where it breaks).
- Until then, cite it only as related work, not as a verified baseline.
