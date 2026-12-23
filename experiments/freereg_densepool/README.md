# freereg_densepool

Cross-dataset training-free architecture experiment: **TF-Global base
(anchor/D4) + dense-source SP extension (sp_raw/sp_filled) pool x frozen
M_dual** (compat code `pool_dense x M_dual`).

- Phase 1 (`run_selection.py`): GT-free; reads frozen inference-side evidence
  and proposal files for 7Scenes/ScanNet/RGBD-v2, validates complete identity,
  dedup, proposal maps and provenance bindings, computes pool-local zscore
  M_dual selection and saves complete selection JSON before any GT load.
  `meta.rule` is the shared `RULE_SPEC`; `n_errors=0`; strict integer checks.
- Phase 2 (`eval_densepool.py`): GT-only after full selection replay, exact
  `RULE_SPEC`/binding/n_errors checks, strict replay of selected/default rows,
  frozen reference validation (pinned hashes + schema + fixed 231 denominator
  for both RGBD-v2 DA3 layers), GT whitelist/order checks, and evaluation of
  selected original T_i2c and frozen default T with unified
  `eval_agreement_v2.eval_ours_pair(T_i2c, inv(source_pose)@target_pose,
  target_cloud)`; fixed manifest denominator; strict all-metric checks.
- `summarize_crossds.py`: validates each eval artifact against current frozen
  context/pinned references, recomputes checks, and aggregates the three.
- `test_units.py`: CPU tests; run first.

Run from repo root (fail-fast):
```bash
set -euo pipefail
python experiments/freereg_densepool/test_units.py
python experiments/freereg_densepool/run_selection.py --dataset all
for d in 7scenes scannet rgbdv2; do
  python experiments/freereg_densepool/eval_densepool.py --dataset "$d"
done
python experiments/freereg_densepool/summarize_crossds.py
python experiments/freereg_densepool/test_units.py
```
All outputs under `output/freereg_densepool/`; no GT in Phase 1; no new
proposal/refinement; default config untouched. Architecture was selected by
screening these three test sets: exploratory post-hoc evaluation, not blind
confirmation.
