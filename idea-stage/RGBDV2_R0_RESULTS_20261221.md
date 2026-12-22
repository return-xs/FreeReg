# RGBDScenesV2 test R0 基线评测与诊断结果（2026-12-21 / 数据日 2026-12-22）

探索性基线与诊断；固定 231 对（497 raw -> 468 curated -> 231 overlap>=0.5；82 图/82 云；scene 11/12/13/14=20/41/73/97）；统一 AGENTS v2；候选 T_i2c；无 GT 进推理/选择；GT 仅在 Phase-2 evaluator/diag 读取；R0 代码经 Codex gpt-6-astra(max) round1–6 REJECT 修复、round7 ACCEPT。

## 冻结方法与指标（scene-macro）

| 方法 | RR | RRE mean/med (°) | RTE mean/med (m) | bad rate/total | valid | vs default repairs/regressions |
|---|---:|---:|---:|---:|---:|---:|
| anchor | 0.5554 | 6.548/3.242 | 0.1663/0.1177 | 0.5044/142 | 231 | 14/41 |
| d5_current | 0.5554 | 6.548/3.242 | 0.1663/0.1177 | 0.5044/142 | 231 | 14/41 |
| d5_pool | 0.5554 | 6.541/3.242 | 0.1661/0.1176 | 0.5044/142 | 231 | 14/41 |
| default | 0.6512 | 5.425/2.821 | 0.1548/0.0949 | 0.4265/121 | 231 | 0/0 |
| current_bank14::M_raw5 | 0.6512 | 5.425/2.821 | 0.1548/0.0949 | 0.4265/121 | 231 | 0/0 |
| current_bank14::M_dual | 0.7078 | 5.336/2.890 | 0.1353/0.0841 | 0.3792/107 | 231 | 24/6 |
| current_bank14::M_fill5 | 0.7257 | 3.781/2.819 | 0.1183/0.0842 | 0.3656/103 | 231 | 26/4 |
| current_bank14::M_dual_avg | 0.7042 | 3.610/2.774 | 0.1266/0.0889 | 0.3769/106 | 231 | 19/3 |
| current_bank14::M_raw5_geomx2 | 0.6500 | 10.649/3.070 | 0.2064/0.0933 | 0.4319/120 | 231 | 11/8 |
| pool_unique::M_raw5 | 0.6434 | 6.054/2.729 | 0.1582/0.0941 | 0.4382/121 | 231 | 12/14 |
| pool_unique::M_dual | 0.7232 | 5.930/2.859 | 0.1405/0.0751 | 0.3733/101 | 231 | 32/8 |
| pool_unique::M_dual_avg | 0.7137 | 4.825/2.764 | 0.1311/0.0866 | 0.3936/108 | 231 | 27/9 |
| pool_unique::M_fill5 | 0.7265 | 5.017/2.754 | 0.1215/0.0833 | 0.3739/101 | 231 | 34/12 |
| pool_unique::M_raw5_geomx2 | 0.6743 | 8.120/2.949 | 0.1767/0.0828 | 0.4187/116 | 231 | 18/9 |
| bank_b14_rr4::M_dual | 0.6696 | 5.760/3.087 | 0.1361/0.0789 | 0.4095/111 | 231 | 28/17 |

- R0 冻结默认 `default = current_bank14::M_raw5`：RR **0.6512**，RRE mean 5.4249°，RTE mean 0.1548 m，bad 121/231；场景 RR：scene11 0.8000(20), scene12 0.9268(41), scene13 0.5068(73), scene14 0.3711(97)。
- identity baseline：RR 0.0709，RRE 18.529°，RTE 0.3528 m，bad 222/231。
- anchor-only RR 0.5554；D5-only 与 anchor 相同（D5 argmax 选 anchor/D4_0 231/231，D5 单独 top1 RR 0.5554）。
- 诊断对照（非目标方法、非默认改动）：`current_bank14::M_fill5` RR 0.7257、RRE 3.781°、RTE 0.1183 m、bad 103；`pool_unique::M_dual` RR 0.7232；证明 fill 目标场/多通道仍有选择空间。

## 失败归因与 oracle（固定 231 分母，离线 GT）

- 归因：success 127 (0.6512)；selection_gap 57 (0.1958)；retention_gap 14 (0.0502)；generation_gap 33 (0.1027)。
- Oracle RR=1 scene-macro：raw_full/pool_unique 0.8973；bank_b14 0.8470；bank_rr4 0.8331。
- 逐 scene failure：{"rgbd-scenes-v2-scene_11": {"generation_gap": 1, "retention_gap": 1, "success": 16, "selection_gap": 2}, "rgbd-scenes-v2-scene_12": {"success": 38, "generation_gap": 1, "selection_gap": 2}, "rgbd-scenes-v2-scene_13": {"success": 37, "selection_gap": 26, "retention_gap": 5, "generation_gap": 5}, "rgbd-scenes-v2-scene_14": {"success": 36, "selection_gap": 27, "generation_gap": 26, "retention_gap": 8}}
- default 选中来源：{"d4": 113, "sp_raw": 59, "anchor": 59}；失败来源：{"d4": 53, "anchor": 24, "sp_raw": 27}

## 通道诊断（raw pool 内，offline GT）

| 通道 | mean Spearman vs RR1 | mean AUC RR1 | B14 top1 RR | pool top1 RR |
|---|---:|---:|---:|---:|
| d5 | 0.3509 | 0.8035 | 0.5554 | 0.5554 |
| rot | -0.0657 | 0.4630 | 0.1894 | 0.1098 |
| nn | 0.2463 | 0.7158 | 0.5226 | 0.4743 |
| raw_normal_dot | 0.3368 | 0.7641 | 0.5698 | 0.5554 |
| raw_edge_cd | 0.3560 | 0.8069 | 0.3388 | 0.2158 |
| raw_support_edge | 0.1425 | 0.6057 | 0.0773 | 0.0257 |
| raw_support_depth | 0.1425 | 0.6057 | 0.0773 | 0.0257 |
| raw_support_normal | 0.1425 | 0.6057 | 0.0773 | 0.0257 |
| fill_normal_dot | 0.4205 | 0.8533 | 0.6597 | 0.6474 |
| fill_edge_cd | 0.2800 | 0.7464 | 0.2471 | 0.0868 |
| fill_support_edge | 0.2226 | 0.6963 | 0.1508 | 0.0317 |
| fill_support_depth | 0.2226 | 0.6963 | 0.1508 | 0.0317 |
| fill_support_normal | 0.2226 | 0.6963 | 0.1508 | 0.0317 |

- d5 vs fill_normal_dot Spearman 0.310；d5 vs nn 0.639；raw_normal_dot vs fill_normal_dot 0.778；raw_edge_cd vs fill_edge_cd 0.729。

## 成本/FPS（实际并发 stage wall，非逐 pair 求和/估算）

- selector-only full R0: 59.96s (3.853 pairs/s, jobs=16)；default-only actual: 23.52s (9.819 pairs/s, jobs=16, default_match_full_selection=True)。
- cache first-build: DA3 8.5s + jobs/target/src/tgt stages cold {"jobs": {"cold_build_record": {"stage": "jobs", "wall_s": 0.021989822387695312, "n_jobs": 82, "n_pairs": 231, "env": {"platform": "Linux-6.8.0-90-generic-x86_64-with-glibc2.10", "cpu_count": 64, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, "complete": true, "inference_manifest_sha256": "746329677c31f05c0aafe0db229f4d9cb23246489942863e69c2e1d10a80b785", "job_manifest_sha256": "67f6a7234b4530db4d49ed02d9a153e67acc73851d3a0d2656019d78b771c855", "timestamp": 1797866; cache_build_available=True total=18.217578172683716s。
- proposals full: 2147.3s (anchor=195.3s d4=205.8s sp_raw=690.6s sp_filled=428.1s sp_point=627.6s)。
- aggregate: end-to-end first-build full 2225.5s (0.1038 pairs/s); cache-amortized marginal full 2207.3s (0.1047 pairs/s); default end-to-end 1133.4s (0.2038 pairs/s)。
- 硬件/并发见 cost JSON (`env`, gpu, jobs)；共享机器负载波动导致 SP walls 较慢；未将 selector-only FPS 冒充端到端。

## 结论与下一步

- R0 默认显著优于 identity/anchor；但 selection_gap 57 对（24.7%）是最大瓶颈，且 D5 单独在 bank 中几乎总选 anchor（其优化目标）；fill 目标场连续证据明显更强（fill_normal_dot AUC 0.853，M_fill5 RR 0.7257）。
- R1 方向：H-NAT1 D6 源视角渲染/可见性连续结构似然，在同一冻结 B14 bank 内直接选候选（不扩池、不手调 z-score 权重、training-free、无 GT），主终点 scene-macro RR > 0.6512；R1 因基于 R0 GT 诊断选择，标记为探索性验证。
