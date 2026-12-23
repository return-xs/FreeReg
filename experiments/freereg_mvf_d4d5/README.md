# freereg_mvf_d4d5 — MVF-D4D5 clean architecture

Multi-View Structural Field (Φ = {S_dense, S_cache} × {T_obs, T_fill}) + unified D4 candidate bank C(D4) + four-family D5 final score:

`D5_MVF(T) = 3 z(E_D5) + 4 G(T) + 2 z(E_rot) + 1 z(E_nn)`, where
`G(T) = 2 * 0.5*(z(E_ND_obs)+z(E_ND_fill)) + 0.5*(z(E_EC_obs)+z(E_EC_fill))`.
The averages are computed AFTER per-channel pool standardization and are not re-standardized. Four semantic families encapsulate seven underlying standardized quantities; this is algebraically identical to the historical 7-channel `M_dual` score (measured max abs diff ~1e-14, not a bitwise claim). Candidate bank is the unified deterministic-dedup D4 pool (frozen anchor path + canonical D4 path + multi-view prior proposals); the anchor is a separate canonical continuous initial-solution path, not claimed to be a D4 cache top1. This validation is a frozen GT-free candidate/evidence replay; D4 search algorithms are unchanged.
No GT in inference/selection; independent AGENTS v2 offline evaluator uses GT only after pose file is finalized.

Run:
```bash
python experiments/freereg_mvf_d4d5/test_mvf_units.py
python experiments/freereg_mvf_d4d5/run_mvf_d4d5.py --dataset 7scenes
python experiments/freereg_mvf_d4d5/run_mvf_d4d5.py --dataset scannet
```
Protocol note: this evaluator rejects incomplete/invalid pose files instead of silently substituting identity or shrinking the denominator; within a valid complete pose file, invalid individual poses would follow AGENTS v2 bad_pose accounting. The fixed denominator (2629/551) and all-valid output requirement are enforced.
Scope note: this validation uses frozen GT-free multi-view proposal/evidence caches to verify the unified score/candidate contract and full evaluator metrics; proposal generation code is the existing multi-view D4/SP modules. No claim of fresh end-to-end proposal timing.
