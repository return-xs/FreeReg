# freereg_densepool_e2e

End-to-end single-pose architecture **E2E-DensePool-Mdual**:

- `run_pose_e2e.py`: one inference worker per pair takes only inference-side
  inputs (source DA3 depth, target cloud, K, frozen D1-D3 structural feature
  caches), generates anchor/D4/SP_raw/SP_filled candidates in-worker, validates
  and deduplicates them, computes all 7 continuous evidence channels, applies
  the frozen M_dual selector, and writes ONE original pose `T_i2c`. Per-pair
  atomic result files with fingerprints allow resume; no GT is read.
- `eval_e2e.py`: separate offline evaluator; reads ONLY the completed pose JSON
  (`{7s,sn,rgbdv2}_poses.json`) and GT manifest; uses the unified AGENTS v2
  `eval_ours_pair`; compares frozen default and DA3 references; strict gate.
- `summarize_crossds.py`: validates eval artifacts, rebuilds summaries from
  per-pair metrics, recomputes checks, writes cross_dataset_summary.json.
- `audit_equivalence.py`: audit-only comparison of fixed smoke pairs against
  old frozen densepool artifacts (old artifacts never enter inference).
- `test_e2e_units.py`: CPU unit tests (10 tests, including K/content fingerprints, merge/selection schema, finite guards, worker-death detection).

Run from repo root (`set -euo pipefail`):
```bash
PY=/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python
$PY experiments/freereg_densepool_e2e/test_e2e_units.py
rm -rf output/freereg_densepool_e2e/smoke
for d in 7scenes scannet rgbdv2; do
  $PY experiments/freereg_densepool_e2e/run_pose_e2e.py \
    --dataset "$d" --limit 2 --debug \
    --out-dir output/freereg_densepool_e2e/smoke
done
$PY experiments/freereg_densepool_e2e/audit_equivalence.py
for d in 7scenes scannet rgbdv2; do
  $PY experiments/freereg_densepool_e2e/run_pose_e2e.py --dataset "$d" --jobs 48
done
for d in 7scenes scannet rgbdv2; do
  $PY experiments/freereg_densepool_e2e/eval_e2e.py --dataset "$d"
done
$PY experiments/freereg_densepool_e2e/summarize_crossds.py
```
All outputs under `output/freereg_densepool_e2e/`; default config unchanged;
training-free; exploratory post-hoc evaluation (not blind confirmation).
