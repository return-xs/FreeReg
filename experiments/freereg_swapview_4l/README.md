# freereg_swapview_4l

Four-likelihood frozen-pool experiment (2026-12-23, training-free, F0 raw):
- `swap4l_common.py`: `FourLLEngine` with views `orig`, `srcview`, `tgtview`, `crossswap`; crossswap is fixed-ID 3D mass-denominator consistency; subset scores equal log mean.
- `run_4l_frozen.py`: evaluate all 4 views on frozen candidate pools, compare 15 non-empty subsets under equal log average + dual `sel/search`; offline `eval_ours_pair` metrics only.
- `test_swap4l_units.py`: 20/20 unit tests (fixed denominator meta.ids/missing rows, camera dims, log-domain/error states, diagnostics controls, variant status/no-floor; synthetic equivalence 200/k16 one pose, not all real candidates; repo status test covers zero/exception, reviewer adds empty/nonfinite).
- `decompose_crossswap.py` / `controls_crossswap.py`: frozen-pool visibility-vs-kernel diagnostics and GT-free selector controls.
- `run_crossswap_variants.py` / `summarize_variants.py`: frozen-pool crossswap variant controls (normal directed/undirected, fixed planarity weight, sample density, kNN); fast cross-only path validated against full evaluate; flow `idea-stage/figures/swap4l_variants_flow.png`.
- `pipeline/`: copied base pipeline.

Run:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  python experiments/freereg_swapview_4l/test_swap4l_units.py
python experiments/freereg_swapview_4l/run_4l_frozen.py --dataset 7scenes  --input output/freereg_swapview_3l/pilot_ind56_initial.json  --jobs 24 --out output/freereg_swapview_4l/frozen_56_initial_4l_fix_v2.json
```
Results: `idea-stage/SWAPVIEW_4L_RESULTS_20261223.md` (final rerun `*_fix_v2.json`, variant controls `variant_*.json`). F0 raw + normal/planarity/density/kNN diagnostic controls done (density600 & directed+planarity are post-hoc exploratory); dedicated rerender/occlusion/duplicate-ID/2x2 bridge controls, fill F1/F2 and all-subset equal-budget D4/D5 are next.
