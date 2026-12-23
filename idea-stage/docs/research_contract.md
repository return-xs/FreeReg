# Research Contract: MVF-D4D5 — Multi-View Structural Field + Unified D4 Candidate Bank + Four-Family D5 Score

## Selected Idea
- **Run**: `mvf-d4d5-20261222` (2026-12-22)
- **Status**: design/code/review/full frozen replay verification complete; 7S RR .542424, SN RR .732451 targets met under unified AGENTS v2; 7/7 tests PASS; Codex review thread `01a29dd5-222f-71c1-a154-ede12d0ced10` ACCEPT WITH FIXES (all fixes applied).
- **Description**: 用户明确可修改 D4/D5 并使用额外结构场，但架构不可丑陋。将 D1-D3 额外场统一为多视图结构场 Φ={S_dense,S_cache}×{T_obs,T_fill}；D4 统一候选库 C(D4)（固定顺序多视图候选 numeric dedup）；D5 唯一最终四族评分 `3 z(E_D5)+4G+2 z(E_rot)+1 z(E_nn)`，`G=2*zbar_ND+zbar_EC`，`zbar_ND=0.5*(z(ND_obs)+z(ND_fill))` 在逐通道池内 zscore 后平均且不再标准化；argmax 输出原 T。底层仍含 7 个标准化统计量（四族是语义分组）；与历史 7 通道 M_dual 代数等价（max diff ~1e-14；非 bitwise 声称）。
- **Sources**: `idea-stage/MVF_D4D5_PLAN_20261222.md`; `idea-stage/figures/mvf_d4d5_flow.png`; `experiments/freereg_mvf_d4d5/`; outputs `output/freereg_mvf_d4d5/`; review log `output/freereg_mvf_d4d5/review_log_20261222.md`.

## Core Claims / Scope
1. The unified candidate bank contract, deterministic dedup and D5_MVF score reproduce historical `pool_unique × M_dual` selection to 0 mismatch on 2629+551 pairs (same raw candidate/pose hash), with measured max algebra score diff ~1e-14 (not bitwise).
2. Under unified AGENTS v2 independent evaluator: 7S 2629 RR .542424, RRE 6.298839/4.227014, RTE .169255/.130061, bad 1639, checks/user_goal True; SN 551 RR .732451, RRE 4.605133/2.456057, RTE .129975/.097330, bad 224, checks/user_goal True. Both fixed denominators and default/DA3 reproduction checks pass.
3. Honest scope: frozen GT-free multi-view candidate/evidence replay verification of the clean D5/candidate contract; D4 search algorithms unchanged; anchor is a separate canonical continuous initial-solution path, not D4 cache top1; no training/GT in selection/threshold-classification/dataset branch; not an end-to-end FPS claim.

## Hard Prerequisites / Stop Rules
- Reject duplicate evidence, non-strict ints, manifest/evidence mismatch, bad candidate id/source/rank/hash, non-contiguous/wrong dedup pool, NaN, invalid T, input fingerprint mismatch, evidence/proposal SHA mismatch, architecture/version/arm mismatch.
- Candidate bank order = anchor -> d4 -> sp_raw -> sp_filled -> sp_point; numeric dedup `rtol=0, atol=1e-9` first occurrence; pool zscore ddof=0 std≤1e-12→0.
- Historical exploratory/migration disclosures remain; no claim independent blind confirmation or fresh proposal FPS.

## Next Step
- Optional end-to-end fresh proposal regeneration/profile if an FPS claim is needed; current target verification complete.
