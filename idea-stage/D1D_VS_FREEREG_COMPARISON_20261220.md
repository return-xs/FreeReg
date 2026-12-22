# 7Scenes / ScanNet 性能对比表（StructBank-MEV 默认配置 vs FreeReg raw / FreeReg DA3，统一 AGENTS v2，2026-12-20）

> 默认配置名称：**StructBank-MEV（Structural Interleaved-Bank Multi-Evidence Verification）**；内部冻结版本 `d1d_fixedbudget_multievidence_v2_20261220`（历史文档中的 D1-D default）。

数据来源：
- 7Scenes test：固定 manifest 2629 对；ScanNet test：固定 manifest 551 对。
- FreeReg raw / FreeReg DA3 指标来自冻结官方对比归档 `compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json` 与 `compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json` 的 `summary.raw` / `summary.da3_prune`（其中 DA3 即该对比文件里的 `da3_prune` 基线条目；IR/FMR 为对应基线匹配分支的宏平均，不是 pose-only 输出）。
- TF-Global V2 baseline、D1-A reference、D1-D default 指标来自统一 AGENTS v2 离线位姿评测；D1-D 7Scenes 来自 `output/freereg_swapview/full_eval_d1d_7s.json`，ScanNet 来自 `output/freereg_swapview/full_eval_d1d_scannet.json`。
- 所有 RR/RRE/RTE/bad_pose 均为固定 manifest 分母下逐 scene 计算后再跨 scene 等权宏平均；RRE/RTE mean/median 仅对 pose-valid pair 统计；bad_pose_total 为 `RRE>=5°` 或 `RTE>=0.1m` 或无效 pair 总数，bad_pose_rate 为逐 scene 宏平均。D1-D 所有数据均 551/551、2629/2629 pose-valid。

## 主对比表（FreeReg raw / FreeReg DA3 / 当前默认 D1-D）

| 数据集 | 方法 | IR ↑ | FMR ↑ | RR ↑ | RRE mean / median (°) ↓ | RTE mean / median (m) ↓ | bad_pose total ↓ | bad_pose rate ↓ | FPS（条件见脚注） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7Scenes (2629) | FreeReg raw | 0.2057 | 0.7652 | 0.397845 | 10.6598 / 7.1147 | 0.28446 / 0.19920 | 1839 | 0.77219 | N/A（未归档该基线计时） |
| 7Scenes (2629) | FreeReg DA3 (`da3_prune`) | 0.4046 | 0.8961 | 0.516594 | 7.6434 / 5.2846 | 0.21664 / 0.16297 | 1729 | 0.71388 | N/A（未归档该基线计时） |
| 7Scenes (2629) | **D1-D default（`new_bank_14 × d1d_multiev`）** | N/A | N/A | **0.464192** | **6.3995 / 4.4861** | **0.19097 / 0.15522** | **1832** | **0.73010** | **7.645 pair/s** ᵃ |
| ScanNet (551) | FreeReg raw | 0.2834 | 0.8681 | 0.524640 | 6.5937 / 4.3784 | 0.23732 / 0.17250 | 357 | 0.63899 | N/A（未归档该基线计时） |
| ScanNet (551) | FreeReg DA3 (`da3_prune`) | 0.5322 | 0.9622 | 0.621788 | 4.8549 / 3.4708 | 0.18150 / 0.13338 | 330 | 0.57244 | N/A（未归档该基线计时） |
| ScanNet (551) | **D1-D default（`new_bank_14 × d1d_multiev`）** | N/A | N/A | **0.707939** | **4.6781 / 2.5792** | **0.14223 / 0.10472** | **253** | **0.44717** | **6.551 pair/s** ᵃ |

## 上下文对照（TF-Global V2 baseline / D1-A reference）

| 数据集 | 方法 | IR | FMR | RR | RRE mean / median (°) | RTE mean / median (m) | bad_pose total | bad_pose rate | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7Scenes | TF-Global V2 baseline | N/A | N/A | 0.328626 | 8.2793 / 5.3882 | 0.24016 / 0.19271 | 2112 | 0.82799 | 0.0610 pair/s ᵇ |
| 7Scenes | D1-A reference | N/A | N/A | 0.336605 | 7.6793 / 5.3082 | 0.23283 / 0.19009 | 2095 | 0.82318 | 70.35 pair/s ᶜ |
| ScanNet | TF-Global V2 baseline | N/A | N/A | 0.619132 | 4.9590 / 3.0513 | 0.16788 / 0.12680 | 319 | 0.55489 | 0.0560 pair/s ᵇ |
| ScanNet | D1-A reference | N/A | N/A | 0.625884 | 4.6045 / 3.0153 | 0.16309 / 0.12484 | 314 | 0.54667 | 70.42 pair/s ᶜ |

脚注：
- **IR / FMR**：pose-only 方法（TF-Global V2、D1-A、D1-D）不输出 2D-3D 对应，按 AGENTS 要求填 N/A；FreeReg raw/DA3 的 IR/FMR 为冻结对比文件中的对应基线指标（宏平均）。
- ᵃ **D1-D FPS**：48-worker 正式 selection-stage 并行 wall throughput，包含全 24–27 候选五通道 full-pool attribution 与 retained-bank replay 计时；**不是端到端 FPS**（proposal 生成来自冻结缓存，归档 D4/SP 生成成本分别见结果文档；7S retained verifier mean 4.095s/pair、ScanNet 4.502s/pair；7S 8-pair/8-worker smoke 为 0.9288s/pair）。并行 wall：7S `2629/343.89s=7.645 pair/s`，ScanNet `551/84.12s=6.551 pair/s`。
- ᵇ **TF-Global V2 FPS**：直接取自冻结 compare JSON 的逐对 `time_ours` 归档值（7S mean 16.3866s/pair、ScanNet mean 17.8664s/pair，取倒数；测量条件与 D1-D 不同，仅作归档参考）。
- ᶜ **D1-A FPS**：归档 selection wall / jobs 近似（7S 37.37s / 12 jobs = 70.35 pair/s；ScanNet 7.82s / 12 jobs = 70.42 pair/s；仅 selection 阶段，不是端到端 FPS；与 D1-D 的通道/计时负载及并发数不同，不作匹配速度比较）。
- FreeReg raw/DA3 的推理耗时未保存在冻结 compare 归档中，故 FPS 填 N/A，不编造。

## 结果解读（诚实结论）

1. **7Scenes**：D1-D default 相对 FreeReg raw 全部指标（RR/RRE/RTE/bad_rate/bad_total）改善；相对 FreeReg DA3，D1-D 的 RRE mean/median（6.3995/4.4861 vs 7.6434/5.2846）与 RTE mean/median（0.19097/0.15522 vs 0.21664/0.16297）更好，但 RR（0.464192 vs 0.516594）、bad_pose_total（1832 vs 1729）与 bad_pose_rate（0.73010 vs 0.71388）仍弱于 FreeReg DA3。IR/FMR 因为 pose-only 方法无对应输出为 N/A，不能与 FreeReg DA3 的 IR/FMR 直接比较。
2. **ScanNet**：D1-D default 相对 FreeReg raw 全部指标改善；相对 FreeReg DA3，RR（0.707939 vs 0.621788）、RRE mean/median（4.6781/2.5792 vs 4.8549/3.4708）、RTE mean/median（0.14223/0.10472 vs 0.18150/0.13338）、bad_rate（0.44717 vs 0.57244）、bad_total（253 vs 330）全部改善（IR/FMR 为 N/A）；但与内部 **D1-A reference** 相比，D1-D 的 RRE mean 略差（4.6781 vs 4.6045°，+0.0736°），其余 RR/RRE median/RTE/bad 均更好；因此 ScanNet 正式验收 `acceptance.passed=False`，失败 checks 为 `vs_d1a_reference.RRE_mean_nonweaker` 与 `selector_contribution_check_not_passed`（`new_multiev` vs `new_d5` 的 RRE mean 4.6781 vs 4.4945）。`proposal_contribution_pass=True`、evaluation_complete=True、0 eval/contract failures、历史 parity/baseline protocol/reference 重算/common-valid 全部通过；这是已完成的探索性全量结果，保留全部失败判据，不调参/不删 pair。
3. **默认配置**：冻结默认配置见 `config/d1d_default.yaml` 与 `experiments/freereg_d1d/DEFAULT_CONFIG.md`；7Scenes 与 ScanNet 使用同一方法版本 `d1d_fixedbudget_multievidence_v2_20261220`、同一权重/槽规则/五通道定义，未做任何 ScanNet 调参；ScanNet 结果不以“泛化确认通过”表述，仅作为默认配置在第二数据集上的完整探索性评测。
