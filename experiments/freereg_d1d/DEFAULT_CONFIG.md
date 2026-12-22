# StructBank-MEV Default Configuration

**StructBank-MEV (Structural Interleaved-Bank Multi-Evidence Verification)** is
the default registration configuration for this project. Its internal code
name remains `d1d_fixedbudget_multievidence` / version
`d1d_fixedbudget_multievidence_v2_20261220` for artifact and fingerprint
compatibility.

Canonical config: [`config/d1d_default.yaml`](../../config/d1d_default.yaml).

Frozen method identity:
`d1d_fixedbudget_multievidence_v2_20261220`.

Architecture:
1. Frozen TF-Global V2 default top1 anchor (mandatory, not GT) + TF-Global D4
   proposals + Structural-prior `dense_grid+raw` proposals.
2. Selector-independent fixed-budget bank: anchor + first 13 unique proposals
   from deterministic rank-interleaved stream `D4_0, SP_0, D4_1, SP_1, ...`
   (`rtol=0, atol=1e-9` duplicate skip; no duplicate votes; legal underfill).
3. Five continuous evidence channels per candidate: frozen D5 composite
   likelihood, `FixedSourceViewObjective(dense_source_grid, raw_target_field)`
   `normal_dot` and `edge_cd`, frozen D1-A multi-scale rotation kernel
   (`E_rot`), and weighted nearest-neighbor absolute normal alignment
   (`E_nn_abs`).
4. Per-bank population z-score, frozen weights
   `3*z_D5 + 4*z_normal_dot + 2*z_edge_cd + 2*z_rot + z_nn_abs`, argmax with
   anchor-first tie resolution, and return the selected original candidate
   `T_s2t` unchanged.

No training, no GT in selection, no threshold-based classification, no local
refinement, no RoMa, no FreeReg branch/cache.

Evaluators:
- 7Scenes full 2629: `experiments/freereg_d1d/eval_full_d1d.py`
  (approved scenario `7scenes_full`).
- ScanNet full 551: `experiments/freereg_d1d/eval_full_d1d_scannet.py`
  (frozen evaluator + approved scenario `scannet_full`).

The selector module defaults (`D1D_SCORER_VERSION`, `D1D_WEIGHTS`,
`D1D_PROPOSAL_SLOTS`, etc.) in
`experiments/freereg_d1d/d1d_multievidence_selector.py` match this YAML.
Note: this YAML records the frozen constants and default architecture; the
current evaluators hardcode the same frozen constants and do not load the YAML.
The ScanNet D4 JSON (`tf_candidates_scannet551.json`) omits top-level `n`;
`eval_full_d1d_scannet.py` adapts only that approved D4 metadata in memory
(`n=len(rows)=551`) while preserving rows, hashes and all evaluator checks.
