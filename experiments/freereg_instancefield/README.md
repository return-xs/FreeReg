# freereg_instancefield — “实例场” idea-discovery & Pilot 1

Protocol: **PICF-P1-20261220** (see `idea-stage/INSTANCE_FIELD_DISCOVERY_PLAN_20261220.md` §5–§6).
Status: ② directed occlusion ownership mechanism **NO-GO** in 72-pair pilot (7S dev56 + SN16 distinct scenes); frozen default StructBank-MEV unchanged; no training; GT offline only; no hard threshold classification; no RoMa/FreeReg branch. See `idea-stage/INSTANCE_FIELD_PILOT_RESULTS_20261220.md` and `idea-stage/INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md`.

Files:
- `pipeline/`: copied from repo `pipeline/` per experiment-directory rule (unused by pilot).
- `prepare_pilot_pairs.py`: fixes 7S dev56 (56) + ScanNet 16 distinct scenes by `RULE=PICF-P1-20261220` (md5(RULE:scene) first16, md5(RULE:pair_id) first1 each).
- `sam3_instance_field.py` (run in `return-unicorrn`, GPU low-util): local frozen SAM3 raw `model.forward_grounding()` all 200 queries/prompt × 20 fixed generic prompts; no processor threshold/NMS/top-k; `model.eval()` + `torch.inference_mode()`; logits interpolated then sigmoid; saves `M_s=max_j score_j*p_j`, same max-magnitude query signed boundary vector `(Gx_s,Gy_s)` and `B_s`; cache keyed by resolved source_rgb hash; metadata records raw query count (NOT instance count) and timings.
- `instance_field_probe.py` (CPU `return-freereg`): reconstructs frozen 14-slot bank (anchor+D4+SP); evaluates primary directed occlusion ownership in source view (`T_c2i` target cloud raw z-buffer render; ±2px sides along source mask normal; fixed source denominator; support reported) plus undirected/sign-flip/direction-shuffled/spatial-shift/DA3-only/cross controls, surface/free_safe/boundary; GT metrics offline with `T_gt_c2i=inv(T_gt_s2t)`; per-dataset scene-macro metrics, within-pair AUC with NA disclosed, repairs/regressions + scene bootstrap CI, offline conditional residuals controlling existing combined+5 channels+supports, GT observability near/far controls, offline GT-depth intervention; fixed equal-weight fusion diagnostic only for primary.
- `texture_premise_diag.py`: full 7S 2629 / SN 551 RGB gradient/entropy associations with frozen formal RR/failure; scene-internal + overlap partial Spearman.
- `test_instance_field_units.py`: pose direction, zero evidence, synthetic directed/signflip, free_safe matched/back/penetration/empty, torch query permutation/duplicate invariance (5/5 pass).

Data/outputs:
- Pilot pair list: `output/freereg_instancefield/pilot_pairs.json`
- SAM3 fields: `output/freereg_instancefield/sam3_fields/` (63 unique source frames; 66.5s inference at 0.86s/frame after 35.6s load smoke; 4000 raw queries/frame)
- Probe: `output/freereg_instancefield/pilot_results.json` / `.log` (168.6s for 72 pairs with heavy GT controls)
- Texture premise: `output/freereg_instancefield/texture_premise_diag.json` / `.log`
- Results doc: `idea-stage/INSTANCE_FIELD_PILOT_RESULTS_20261220.md`; flow `idea-stage/figures/instance_field_pilot_flow.png`

Commands:
```bash
# prepare fixed pairs
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_instancefield/prepare_pilot_pairs.py
# SAM3 raw soft fields (GPU0 selected low-utilization; return-unicorrn)
CUDA_VISIBLE_DEVICES=0 /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python experiments/freereg_instancefield/sam3_instance_field.py
# CPU probe + texture diagnostic + unit tests
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_instancefield/instance_field_probe.py
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_instancefield/texture_premise_diag.py
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_instancefield/test_instance_field_units.py
```


---

## IABEF pilot（2026-12-21，协议 PICF-IABEF-20261221；NO-GO）
- 新文件：`sam3_area_weight.py`（冻结 SAM3 raw→源粗网格面积平衡场；全图插值后精确索引；A+EPS；@torch.inference_mode；cache meta v2）；`iabef_probe.py`（72对冻结 bank；uniform 精确复现 normal_dot；combined_replace_normal_dot_area 主终点；paired diffs/CI、删点压力、GT observability）；`test_iabef_units.py`（5项）、`test_sam3_area_units.py`（2项）、`test_iabef_mask_stress_units.py`（软 mask 缩放/平移/嵌套/近零压力）。
- 结果：`output/freereg_instancefield/area_fields/`（63帧v2, 52.4s）、`iabef_results.json/.log`（72对157.43s，non-control 121.26s）、`iabef_mask_stress_units.json`、`area_extract_v2.log`。
- 判定：**NO-GO**（7S primary RR .5000 vs uniform .5000/spatial .5000；SN .6875 vs uniform .5625 Δ+.125 CI[0,+.3125] vs spatial .6875 Δ0）；默认未改。详见 `idea-stage/INSTANCE_FIELD_IABEF_RESULTS_20261221.md`。
- 复现：
```bash
# v2 area fields (GPU0 low-util; run in return-unicorrn)
/mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python experiments/freereg_instancefield/sam3_area_weight.py --gpu 0
# CPU probe + tests
PYTHONPATH=. /mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_instancefield/iabef_probe.py
PYTHONPATH=. /mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_instancefield/test_iabef_units.py
PYTHONPATH=. /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python experiments/freereg_instancefield/test_sam3_area_units.py
PYTHONPATH=. /mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_instancefield/test_iabef_mask_stress_units.py
```
