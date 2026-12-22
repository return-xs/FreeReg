# 全量 7Scenes / ScanNet：3 个 representation 组合 vs TF-Global V2（2026-12-20）

## 范围与产物

- 用户选定组合（全量）：`dense_grid+raw`、`dense_grid+filled`、`point2500+raw`。
- 数据：7Scenes test 2629 对（7 scene）、ScanNet test 551 对（31 scene）；固定全 manifest 分母。
- 候选：7Scenes D4 full `tf_candidates_7s_full.json`（2629/2629, 0 error, 13槽）；ScanNet 复用 `tf_candidates_scannet551.json`（551/551, 13槽）；三个 SP 组合 7Scenes/ScanNet 全量候选各 0 error、0 contract failures：
  - `structural_full_7s_rep_{dense_grid_raw,dense_grid_filled,point2500_raw}.json`（2629 行）
  - `structural_full_scannet551_rep_{dense_grid_raw,dense_grid_filled,point2500_raw}.json`（551 行）
- 统一全量 evaluator：`experiments/freereg_swapview/eval_full_representation_compare.py`；对比历史归档 `TF_GLOBAL_CONF_ADAP_V2.json`，按 `compare_*_conf_adap_v2.json` 逐对协议校对。
- 输出：`output/freereg_swapview/full_eval_7s_rep3_vs_tfglobal.json`、`full_eval_scannet_rep3_vs_tfglobal.json`。
- 完整性：两个数据集均 `evaluation_complete=True`, `n_eval_errors=0`, `n_contract_failures=0`, baseline compare protocol `passed`：7Scenes 2629/2629、ScanNet 551/551，mismatches=0。全部候选/选择/评测在 `return-freereg` Python3.8.5 / NumPy1.23.1 / SciPy1.9.1 / OpenCV4.3.0，`OMP/OPENBLAS/MKL=1` 环境生成；campaign 分块续跑完成（2026-12-19 20:51 → 2026-12-20 07:28）。
- 合法 underfill（规范位姿精确去重后 SP 候选少于13槽，实际配额和元数据一致，逐对记录；不缩分母、不伪造满槽）：7Scenes dense_grid+raw 13 对（min 10 槽）、dense_grid+filled 33 对（min 10）、point2500+raw 20 对（min 11）；ScanNet dense_grid+raw 5 对（min 12）、dense_grid+filled 5 对（min 11）、point2500+raw 1 对（min 12）。oracle 只在实际有效候选上计算并记录 `n_valid_candidates`（7S min 23–26；SN min 24–26）。

## 全量结果（scene 宏平均；固定 2629 / 551 分母；RRE/RTE 对 pose-valid 对）

### 7Scenes（2629 对，7 scene）

| 方法 | RRE<5 计数/率 | RRE<10 计数/率 | RRE mean/med° | RR | bad | RTE mean/med m |
|---|---:|---:|---:|---:|---:|---:|
| TF-Global V2 D5 top1（历史归档基线） | 1475/2629 (.4935) | 2311/2629 (.8619) | 8.279 / 5.388 | .3286 | 2112 | .240 / .193 |
| `dense_grid+raw` | 1696/2629 (.5977) | 2390/2629 (.8928) | 10.624 / 4.585 | .2849 | 2162 | .284 / .199 |
| `dense_grid+filled` | 1646/2629 (.5830) | 2382/2629 (.9039) | 10.201 / 4.583 | .2667 | 2184 | .271 / .195 |
| `point2500+raw` | 1689/2629 (.6060) | 2393/2629 (.8945) | 11.128 / 4.544 | .2844 | 2178 | .278 / .190 |

池 oracle（min RRE，按实际有效候选）：`dense_grid+raw` mean/med 3.065/2.540，n<5=2379，n<10=2593；`dense_grid+filled` 3.133/2.526，2370/2587；`point2500+raw` 3.062/2.570，2385/2592（全 2629 对 oracle 有效）。

### ScanNet（551 对，31 scene）

| 方法 | RRE<5 计数/率 | RRE<10 计数/率 | RRE mean/med° | RR | bad | RTE mean/med m |
|---|---:|---:|---:|---:|---:|---:|
| TF-Global V2 D5 top1（历史归档基线） | 427/551 (.7843) | 524/551 (.9527) | 4.959 / 3.051 | .6191 | 319 | .168 / .127 |
| `dense_grid+raw` | 443/551 (.8049) | 516/551 (.9407) | 8.131 / 3.113 | .4471 | 369 | .259 / .148 |
| `dense_grid+filled` | 442/551 (.8038) | 522/551 (.9504) | 6.806 / 3.016 | .4240 | 374 | .239 / .153 |
| `point2500+raw` | 437/551 (.8009) | 518/551 (.9448) | 8.469 / 3.258 | .4458 | 365 | .251 / .150 |

oracle：`dense_grid+raw` 2.095/1.690，535/548；`dense_grid+filled` 2.102/1.651，533/547；`point2500+raw` 2.162/1.721，534/548。

## 与 TF-Global V2 的逐对变化

| 数据集 / 组合 | RRE<5 W/L | RRE<10 W/L | RR W/L |
|---|---:|---:|---:|
| 7S dense_grid+raw vs V2 | 508/287 | 185/106 | 292/413 |
| 7S dense_grid+filled vs V2 | 487/316 | 191/120 | 265/465 |
| 7S point2500+raw vs V2 | 525/311 | 185/103 | 277/422 |
| SN dense_grid+raw vs V2 | 69/53 | 11/19 | 44/126 |
| SN dense_grid+filled vs V2 | 65/50 | 10/12 | 33/141 |
| SN point2500+raw vs V2 | 60/50 | 13/19 | 45/127 |

- 7Scenes：三组合 RRE<5 / RRE<10 / RRE median 相对 V2 提高（更多 W 于 L）；但 RRE mean 明显变差（尾部大姿态）、RR 变差、bad 增加、RTE 变差。`dense_grid+raw` RRE<5 count 1696 最高；`point2500+raw` RRE<5 rate .606 最高但 RRE mean 11.128 最差；`dense_grid+filled` RRE<10 count/rate 和新场景分布不错但 RR .2667 最低。
- ScanNet：三组合 RRE<5 略提高（+10~+16 对），但 RRE<10 全部低于 V2（除 dense+filled 522 vs524 低2对）、RRE mean 多 1.85–3.5°、RRE median 仅 dense_grid+filled 略优于 V2 3.016 vs3.051，RR 从 .619 大幅降到 .424–.447，bad 319→365–374，RTE .168→.239–.259。**没有组合在全量 ScanNet 击败 TF-Global V2。**
- 跨数据集一致性：dev56 上 `dense_grid+filled` 的局部 RRE 优势没有在全量 7Scenes 重现为最优（RRE<5 1646 低于 dense+raw 1696、point+raw1689；RR/ bad 也较差）；全量 ScanNet 上 dense_grid+filled 仅在 RRE<10 (522) 接近基线且 RRE median 略好，但 RR/RTE/bad 仍明显退化。当前 clustering selection 与 representation 组合对全量迁移性不足。
- 计时（归档分量，16 jobs 并发；非端到端 FPS）：7S dense_grid+raw 60.85s/pair、dense_grid+filled 34.19s/pair、point2500+raw 53.26s/pair；SN 78.93 / 48.25 / 73.24s/pair；selector mean约 3.6e-5s/pair。dense_grid+filled 最快，但不能以全量效果为由宣称效率-精度最优。

## 结论（全量 test，须诚实报告）

1. **全量实验没有支持将三个 representation 组合替换 TF-Global V2 默认配置**：7Scenes 上只改善 RRE<5/<10 覆盖与 median，牺牲 RR/bad/RTE 和 RRE 尾部；ScanNet 上三组合 RR、bad、RTE 全面差于 V2，RRE<10 也没有提升。
2. `dense_grid+filled` 在 dev56 的“最佳”没有泛化到全量：全量 7S RRE<5 低于 dense_grid+raw，RR/ bad 最差；SN RRE median 略好但 RR .424 vs .619 严重退化。不能按 dev56 排名继续宣称它是全量最佳。
3. `dense_grid+raw` 和 `point2500+raw` 的 RRE<5 覆盖略增（7S .598/.606 vs .493；SN .805/.801 vs .784），但这是以 RRE mean 尾部、RR 和 RTE 退化为代价；并且 7S/SN 中 RR 的 W/L 均为负（7S 292/413、277/422；SN 44/126、45/127）。该选择头不是可部署替代。
4. 与 dev56 的差异（dev56 含于 7S manifest 56 对，其他对、场景权重和 13→10/11槽 underfill 分布不同）说明 dev56 探索结果不具确认性；全量应如实作为负面/不可部署结果，停止继续基于 dev56 声称收益，需要重新设计粗位姿选择/representation 契约或回到 TF-Global V2 默认。
5. 完整性/协议：两个全量 evaluator `evaluation_complete=True`, `n_eval_errors=0`, baseline protocol passed；候选 error=0、contract failure=0；underfill 逐对记录（未静默缩池）。无训练/无 GT 进入候选/选择；pose-only IR/FMR=N/A；计时为归档分量非端到端 FPS。
