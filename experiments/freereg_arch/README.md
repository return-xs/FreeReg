# freereg_arch: P0 matcher/acceptance + unified A/B/C executor

Training-free, self-built, no FreeReg branch/cache/features, no GT in method.

## Modules
- `struct_match.py`: aligned incident-edge corner descriptors; typed subset
  injection with near-optimal assignment maps reused consistently for
  type/within-corner-angle/frame-angle/direction residuals; multi-peak scale +
  fixed-budget RANSAC triples + batched Umeyama + shared-direction refinement.
- `state_clean.py`: multi-instance mask NMS, polygon border-clipped vertex
  removal, target corner cleanup (near-parallel edge dedup, multi-instance
  preservation, finite-segment intersection), object boundary witness points.
- `acceptance.py`: spatial-block 50/50 raw sparse depth split (`raw_recon` vs
  `raw_holdout`); independent witness (raw_holdout 3D NN support, depth pixel
  agreement, fixed single-side skeleton, reverse raw->source DA3 agreement);
  spatial-group CV; branch pose consistency; ancestry dedup.
- `executor.py`: unified executor switches `dual/cycle/major/dedup/
  branch_validate/merge_branches/accept_gate/gate_variant/budget_mode/
  fixed_state_reproposal`; atomic commit; fit-time correspondence snapshots;
  per-config fresh caches.
- `data_io.py`: manifest-only raw-file loader (no pickle/GT); verifies md5 of
  verified DA3 source depth (`output/freereg_da3/strict-full-scannet/...`) and
  refuses legacy Zoe/FreeReg depth paths.
- `configs.py`: codename mapping (A/B/C + ablations, 29 configs); fixed match
  budget caps top-28 source / top-48 target corners per call.
- `build_manifests.py`: dev24 (existing adjacent pairs) + test24 (unseen scenes,
  fixed gap 5) raw manifests.
- `run_sam3_batch.py`: offline SAM3 mask precompute (conda env return-unicorrn).
- `run_formal_compare.py`: parallel sealed runner.
- `eval_formal.py`: GT-only evaluator (structural position IR/IN/FMR, IR_dir
  frozen-map diagnostic, official pixel-gtd variant, RR/RRE/RTE/FPS, identity
  baseline, completeness checks, A/C k1 equivalence).
- `test_p0_regressions.py`: targeted P0 regression checks.
- `report_tables.py`, `analyze_formal.py`: markdown tables / paired contrasts.
- `arch_compare.py`, `run_arch_compare.py`: legacy first-round pair1 prototype.

## Standard commands
```bash
python experiments/freereg_arch/build_manifests.py
CUDA_VISIBLE_DEVICES=2 conda run -n return-unicorrn python \
  experiments/freereg_arch/run_sam3_batch.py \
  --manifest output/freereg_arch/manifests/scannet_dev24.json \
  --manifest output/freereg_arch/manifests/scannet_test24.json
conda run -n return-freereg python experiments/freereg_arch/run_formal_compare.py \
  --manifest output/freereg_arch/manifests/scannet_test24.json --workers 20
conda run -n return-freereg python experiments/freereg_arch/eval_formal.py \
  --sealed output/freereg_arch/formal/sealed_scannet_test24.json
```
