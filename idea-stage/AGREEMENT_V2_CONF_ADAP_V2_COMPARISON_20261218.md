# 统一评测：FreeReg 与 Ours 对比

沿用[上一版三方法对照](AGREEMENT_V2_EVAL_20261217.md)，两条 FreeReg 对照不变，**Ours** 指采用 `TGT_CONF_ADAP_V2` 目标结构场的 TF-Global。新版与旧版 JSON 的 `pair_id`、`scene`、`overlap` 和两条 FreeReg 的逐对记录均一致。下表由新版 JSON 的逐对记录复算，结果与 `summary` 一致。未重跑模型。

**评测口径。** 两库均使用 `matchable_20261021` 的 test 可配准集合且 `overlap ≥ 50%`；ScanNet 指 `scannet_gen`，不是旧 2635 对集合。IR/FMR/RR 及 bad pose rate 均为场景等权宏平均；RRE/RTE 对所有有效位姿逐场景计算均值/中位数，再跨场景等权平均。RR 使用 `cloud→image` 位姿在目标点云上计算 RMSE `< 0.1 m`。`bad_pose` 为 `RRE ≥ 5°`、`RTE ≥ 0.1 m` 或位姿无效，括号内另列全量计数，所以**宏平均率不一定等于括号内计数除以总对数**。两份 JSON 中各法各对均有有效位姿。TF-Global 直接输出位姿、没有显式匹配，因此 IR/FMR 为 `N/A`；FreeReg 变体是 **DA3 + 剪枝 B**。

## ScanNet test · 551 对，31 场景

| 方法 | IR ↑ | FMR ↑ | RR ↑ | RRE 均值 ↓ | RRE 中位数 ↓ | RTE 均值 ↓ | RTE 中位数 ↓ | bad pose ↓（对数） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FreeReg raw | 28.34% | 86.81% | 52.46% | 6.59° | 4.38° | 0.2373 m | 0.1725 m | 63.90%（357/551） |
| FreeReg DA3 + 剪枝 B | **53.22%** | **96.22%** | **62.18%** | **4.85°** | 3.47° | 0.1815 m | 0.1334 m | 57.24%（330/551） |
| Ours | N/A | N/A | 61.91% | 4.96° | **3.05°** | **0.1679 m** | **0.1268 m** | **55.49%（319/551）** |

V2 比 DA3 + 剪枝 B 的 RR 低 **0.27 个百分点**，平均 RRE 高 **0.10°**；但 RRE 中位数、RTE 均值/中位数和 bad pose 更低。与 raw 相比，V2 的 RR 高 **9.45 个百分点**。

## 7Scenes test · 2629 对，7 场景

| 方法 | IR ↑ | FMR ↑ | RR ↑ | RRE 均值 ↓ | RRE 中位数 ↓ | RTE 均值 ↓ | RTE 中位数 ↓ | bad pose ↓（对数） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FreeReg raw | 20.57% | 76.52% | 39.78% | 10.66° | 7.11° | 0.2845 m | 0.1992 m | 77.22%（1839/2629） |
| FreeReg DA3 + 剪枝 B | **40.46%** | **89.61%** | **51.66%** | **7.64°** | **5.28°** | **0.2166 m** | **0.1630 m** | **71.39%（1729/2629）** |
| Ours | N/A | N/A | 32.86% | 8.28° | 5.39° | 0.2402 m | 0.1927 m | 82.80%（2112/2629） |

V2 的旋转和平移误差均低于 raw，但 **RR 仍比 raw 低 6.92 个百分点**，bad pose 率也更高。DA3 + 剪枝 B 在所有共同可比指标上领先。

## TF-Global 自身：旧 RENDER_TGT → V2

| 数据集 | RR | 平均 RRE | 平均 RTE | bad pose 对数 | 逐对 RR：新增 / 丢失 |
|---|---:|---:|---:|---:|---:|
| ScanNet | 57.81% → 61.91%（+4.10 pp） | 6.10° → 4.96° | 0.1684 → 0.1679 m | 321 → 319 | 39 / 37 |
| 7Scenes | 31.30% → 32.86%（+1.56 pp） | 8.71° → 8.28° | 0.2410 → 0.2402 m | 2135 → 2112 | 187 / 184 |

RR 提升是**场景宏平均**，全量逐对成功数分别只净增 **2** 和 **3**。V2 并非所有统计量都改善：7Scenes 的 RRE 中位数从 **5.35°** 微升至 **5.39°**，ScanNet 的 RTE 中位数从 **0.1260 m** 微升至 **0.1268 m**。

**计时（仅 TF-Global V2 位姿求解批处理，目标/源结构缓存预处理未计入）。** ScanNet 16 并行，623.47 s，**0.88 pair/s**，单对平均 17.87 s；7Scenes 32 并行，1353.22 s，**1.94 pair/s**，单对平均 16.39 s。历史 FreeReg 是匹配分片阶段计时，不与这里的求解吞吐并列为端到端 FPS。

## 数据来源

- [ScanNet 对比 JSON](../output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json) · [V2 求解存档](../output/freereg_coarsepose/scannet_2d3d/TF_GLOBAL_CONF_ADAP_V2.json)
- [7Scenes 对比 JSON](../output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json) · [V2 求解存档](../output/freereg_coarsepose/7scenes/TF_GLOBAL_CONF_ADAP_V2.json)
- 旧 RENDER_TGT：两库同路径的 `compare_*_test_overlap50_agreement_v2.json`；[V2 结构场记录](TF_TARGET_STRUCT_V2_20261217.md#pre-splat-v2-全量-v2-评测最终结果2026-12-18)。
