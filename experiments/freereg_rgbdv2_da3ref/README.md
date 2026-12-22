# freereg_rgbdv2_da3ref

GT-free FreeReg DA3+prune B reference on RGBDScenesV2 test 231 curated pairs,
with Phase-2 unified AGENTS v2 evaluation of both pre-registered official layer
lists under the common 7Scenes-style config.

- `common.py`: paths/constants/hash/json/output path policy.
- `binding.py`: full Phase-1 input/feature contract validation before GT.
- `prepare_inputs.py`: render target depth from target cloud+K, verify DA3
  provenance and strict parity with frozen R0 target-depth caches.
- `extract_features.py`: copied original `pipeline_feat`; union save_layers
  [0,2,4,6] in one forward; source RGB+DA3, target rendered depth; no GT.
- `match_prune.py`: copied original `pipeline_match` PCA/fusion/mutual-NN and
  exact prune_edges(tau=.3,grid=9,min_edges=6,seed=2929) for variant l246 or
  l046; fresh PCA cache under run output with variant+config+feature-meta key.
- `eval_reference.py`: Phase-2 GT-only evaluator; validates all Phase-1
  bindings and feature files before loading GT; timed evaluator cross-checked
  against `eval_agreement_v2.eval_freereg_pair`.
- `test_units.py`: 12 CPU unit tests.

Run order (from repo root; formal outputs under `output/freereg_rgbdv2_da3ref`):
```
CUDA_VISIBLE_DEVICES='' python experiments/freereg_rgbdv2_da3ref/prepare_inputs.py
CUDA_VISIBLE_DEVICES=<least-busy> TMPDIR=$PWD/output/freereg_rgbdv2_da3ref/tmp \
  python -u experiments/freereg_rgbdv2_da3ref/extract_features.py
for v in l246 l046; do
  CUDA_VISIBLE_DEVICES=<least-busy> TMPDIR=$PWD/output/freereg_rgbdv2_da3ref/tmp \
    python -u experiments/freereg_rgbdv2_da3ref/match_prune.py --variant $v
done
python experiments/freereg_rgbdv2_da3ref/eval_reference.py
python experiments/freereg_rgbdv2_da3ref/test_units.py
```
All Phase-1 scripts only read the whitelist inference manifest and GT-free
DA3/target-cloud inputs. GT manifest is read only by `eval_reference.py` after
all Phase-1 contracts pass. Default configs and frozen R0/R1 artifacts are
untouched. No training, no hard-threshold classification, no sample deletion.
