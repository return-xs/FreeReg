# freereg_swapview_3l

Training-free SwapView-3L implementation (v3, 2026-12-22). No training, no GT
at inference; no hard threshold classification; no z-score/fixed per-channel
weights. D5 is an equal-weight log composite (no hand-tuned 0.05), with frozen
kernel/regime parameters; not adaptive reliability weighting.

Files:
- `swap3l_common.py`: raw/no-fill structural observation, three same-camera
  continuous quasi-likelihoods (`L_native`, `L_srcview`, `L_tgtview`), log-domain
  fixed-query-denominator kernel, D4 `pattern_search_l3`, D5 log sum
  `S_D5 = J3_sel + J3_search`.
- `run_pilot.py`: fixed-budget pilot using native D4 proposals only as
  initialization; D4 refines by real full `J3_search` (re-render/recompute each
  step); D5 selects; unified `eval_ours_pair` metrics computed offline only.
- `test_swap3l_units.py`: 19 unit tests (synthetic non-coplanar scene, K_s!=K_t,
  fixed-denominator two-cluster + nearest-neighbour non-monotonicity counterexample,
  empty/zero log domain, D5 no 0.05, J3 three-view coupling, evaluator inverse,
  multi-scale pattern-search probes/history, all-nonfinite selector rejection,
  view_soft_proposal validity, D5 pool/extraction including rejected probes, region-location diagnostic, region/empty-view fixed-denominator regressions, real synthetic optimization).
- `region_diag.py`: similarity-region location/soft-correspondence diagnostic.
- Region proposals: `--region-proposals {response,uniform,shuffle}` consume the same 24-probe budget and all scored probes enter D5.
- `summarize_pilot.py`: protocol macro mean/median and paired W/L/T.
- `pipeline/`: copied base pipeline per repository convention.

Run:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python experiments/freereg_swapview_3l/test_swap3l_units.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python experiments/freereg_swapview_3l/run_pilot.py --limit 4 --jobs 4 \
  --out output/freereg_swapview_3l/pilot_ind4.json
```

Pilot status: 19/19 unit tests pass; v3 fixed D5 pool + two-scale 24-probe pilot remains
negative versus native D5 top1 on dev56 seen diagnosis subsets; region proposals are
also diagnostic only; see
`idea-stage/SWAPVIEW_3L_RESULTS_20261222.md`. No default config was changed.

## Visualization notebook
- `idea-stage/SWAPVIEW_3L_PROCESS_VIS.ipynb` (builder: `build_process_notebook.py`): executed Plotly visualization of flow, structural fields, three likelihoods, D4/D5 trajectory, RGB-pixel <-> depth-plane point-cloud correspondences (colored lines), and protocol summary for dev56 pair `pair_104ce87bf0204d87deb76839`.
