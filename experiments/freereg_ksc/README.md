# freereg_ksc — minimal KSC-TF prototype (stage0 + D4-KSC → D5-KSC)

Training-free minimal feasibility implementation on existing 7Scenes structural caches; no GT in inference/selection; no threshold classification.
- `ksc_common.py`: KSF voxel tokens (mass/centroid/normal/covariance/uncertainty) + spatial relations; D4-KSC single constraint-growing hypothesis tree (token triple invariants → legal SE(3) Umeyama seeds, fixed beam); D5-KSC unified token+point structural likelihood with fixed denominators.
- `run_stage0_ksf.py`: full 2629-pair Stage-0 token/relation extraction validation (offline GT overlap correlation only).
- `run_ksc_minimal.py`: full 2629-pair minimal end-to-end KSF→D4-KSC→D5-KSC experiment.
- `test_ksc_units.py`: 3/3 PASS.
- `build_ksc_process_notebook.py`: builds & executes `idea-stage/KSC_PROCESS_VIS.ipynb` Plotly visualizations (structure fields, tokens/relations, aligned poses vs GT offline reference).
- Flow diagram: `idea-stage/figures/ksc_architecture_v4_flow.png`; plan `idea-stage/KSC_ARCHITECTURE_V4_20261223.md`.
Outputs: `output/freereg_ksc/stage0_full2629.json`, `minimal_full2629.json`; notebook `idea-stage/KSC_PROCESS_VIS.ipynb`.
Current minimal result is a feasibility baseline only (full2629 RR .0303, RRE 41.23°, RTE .666m); does not validate/invalidate KSC mechanism and must not be reported as final method.

## Update 2026-12-23 (image-plane visualization + constraint-preserving improvement)
- Notebook updated: per pair now includes source/target KSF structure field + tokens/relations on **image plane (pixel coordinates)** in addition to 3D point cloud and alignment pose views. Outputs 19; 2.5MB; 0 errors.
- Improvement v4: removed arbitrary `MAX_TRIPLES=300` truncation (now all token triples within fixed 16-token budget), candidate D4 tree uses legal SE(3) Umeyama fits only; full2629 wall 24.2s, RR .0329 / RRE 41.80° / RTE .656m / bad2596 (small feasibility improvement over .0303; still far from usable).
- Tried normal-aware normalized rigid fit (v2) and branching both point/normal fits (v3): RR .0108 / .0144, worse than point-only; documented negative, reverted (no tuning/threshold gate).
- Variables: voxel 0.20m (existing D1-D3 structural scale), token budget 16, triplet budget all C(16,3)=560, beam 32, sigma_d=.60m / point kernels (.15,.40) reuse structural scale; fixed compute budgets not scene thresholds.

## Bottleneck diagnosis 2026-12-23 (full 2629)
- `diagnose_ksc_bottleneck.py` → `output/freereg_ksc/diag_bottleneck_full2629.json`.
- D4 beam oracle any-RR1 **4.07% (107/2629)**, median best RRE **14.59°**; comb selection RR .0329 vs point-only .0334 vs token-only .0021.
- Conclusion: primary bottleneck is KSF/D4 candidate generation (96% pairs have no RR1 in beam), not D5 channel weighting. Next: replace voxel-centroid triangle seeds with stable constraint seeds (edge/plane/intersection/incidence/spacing), verify oracle-beam coverage before D5 work; no threshold/phenotype branches/tuning.
- Notebook `idea-stage/KSC_PROCESS_VIS.ipynb` updated with rendered image-plane panels: source RGB + KSF field + target projection under GT/KSC, D3 edge heatmaps (source DA3/target rendered depth) + native KSF tokens, plus 3D alignment; 14MB, 31 outputs, 0 errors.

## 2026-12-23 v5 update (KSF render clarity + D4 beam unified likelihood)
- KSF blur clarity: prior notebook downsampled D3 stride8 and RGB/projection 4x; restored RGB [::2] and D3 stride2 same as TF-Global diagnostic notebook; kept native tokens overlay. Notebook 65MB/31 outputs/0 errors.
- D4-KSC fix: beam ranking now uses `D5Scorer.point_loglik` (unified point structural likelihood same family as D5) instead of coarse token kernel; fixed beam 32, no thresholds/weights.
- Full 2629 v5: RR .0484 / RRE 28.31° / RTE .515m / bad 2582 (wall 119.9s 48 jobs) vs v4 .0329/41.80/.656; oracle beam any-RR1 4.07%→7.27%, best RRE med 14.59°→7.23°. point-only .0491/27.30/.507; token-only .0038. Token kernel still harmful; next replace voxel token with stable constraint tokens, keep point backbone, no token weight tuning. See `idea-stage/KSC_V5_UPDATE_20261223.md`.

## v6 negative attempts (reverted; v5 remains best minimal)
- `extract_surfel_tokens` (real max-weight point per 0.15m cell + normal) + `d4_pair_candidates` (PPF-style oriented pair frame, fixed beam, point-likelihood ranking): full2629 wall29.3s RR .0062/RRE53.64/RTE.929/bad2614.
- surfel+triple: wall119.9s RR .0209/RRE44.57/RTE.810/bad2609.
- Worse than v5 voxel+triple+point-beam (.0484/28.31/.515); reverted default to v5. Next KSF must use multi-support plane/edge/intersection/incidence/spacing constraints, not raw point normals or voxel centroids.
