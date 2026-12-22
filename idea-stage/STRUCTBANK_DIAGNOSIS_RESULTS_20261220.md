# StructBank-MEV 架构瓶颈诊断结果（2026-12-20）

## 0. 诊断结论（先看这里）

本次诊断严格使用冻结结果 `full_eval_d1d_7s.json`（2629 对）与 `full_eval_d1d_scannet.json`（551 对）、冻结 proposal 文件、候选级通道值和离线 GT 归因；**没有修改冻结默认配置、没有调参、没有让 GT 进入推理/选择**。脚本对所有 3180 对复算 combined argmax、选中候选的 RR/RRE/RTE、新/旧 bank oracle 与归档 `proposal_coverage` 的一致性，任何不一致都会 raise；实际运行全部通过（产出见 §1）。本节的优先级是**诊断结果之后的解释与建议**，不是预注册结论（计划与流程图的预分析版本见 `STRUCTBANK_DIAGNOSIS_PLAN_20261220.md` 及其 §6 结果后修订记录）。

### 0.1 数据证明的失败结构

1. **bank 保留槽位不是主要覆盖瓶颈，但这不等于选择头是“最大瓶颈”。**
   - 14 槽 bank 已保留 oracle 的绝大部分：因预算不足丢掉正确候选的 retention failure 仅 7S 25/2629（pooled .95%，scene-macro 1.38pp）、ScanNet 11/551（pooled 2.00%，scene-macro 2.16pp）；all27 相对保留 bank 的 oracle 增量也只有 +1.38pp（7S）/ +2.16pp（SN）。
   - **注意口径**：这 1.38/2.16pp 只是“新增覆盖量”的上限；扩大候选池还可能通过候选竞争与 bank 内 z-score 改变原本已覆盖 pair 的选择，不能把这个 oracle 增量当作无条件可实现的 RR 收益。
   - 完整候选池无 RR1 的 generation coverage failure 在两套数据上都是**失败占比最大的分区**：7S 723/2629（pooled 27.50%，scene-macro **34.20pp**），ScanNet 73/551（pooled 13.25%，scene-macro **14.95pp**）；两者均大于 selection failure（7S **18.01pp**，ScanNet **12.10pp**）。脚本的 `dominant_failure_by_scene_macro` 在两个数据集均返回 `generation_coverage_failure_no_pool_RR1`。
   - 但在保留 bank 内已经存在正确候选、却被选择头选错的 **selection failure** 仍是当前可从已有候选池直接回收的最大损失（7S 501/2629，pooled 19.06%，scene-macro 18.01pp；SN 70/551，pooled 12.70%，scene-macro 12.10pp），是 retention failure 的 13.1 倍 / 5.6 倍。**因此数据只支持“保留遗漏不是主要覆盖瓶颈”，不能仅凭 oracle 增量证明选择头比新 proposal 生成更值得投入。**
2. **7S 输 DA3、ScanNet 赢 DA3：事件构成解释（scene-macro 百分点）**

| 数据集 | DA3 成功但选择错（bank 有 RR1） | DA3 成功但 bank 不覆盖（新 bank 无 RR1） | 减去本方法独有成功（选对且 DA3 失败） | DA3 − 本方法 |
|---|---:|---:|---:|---:|
| 7S | 9.36 | 12.00（其中全池也无 RR1 11.50，retention 仅 0.50） | 16.12 | **+5.24（我们输）** |
| ScanNet | 5.43 | 5.41（其中全池也无 RR1 4.70，retention 仅 0.71） | 19.46 | **−8.62（我们赢）** |

- 7S 同时承受更大的选择损失（9.36 vs 5.43）、更大的 bank 覆盖损失（12.00 vs 5.41），且本方法独有成功更少（16.12 vs 19.46），净差因此从 7S 的 +5.24pp（DA3 占优）翻为 ScanNet 的 −8.62pp（我们占优）。
- 这解释的是**事件构成层面**；它**还没有解释具体的域差异机制**（例如深度质量、场景几何、重叠/可见性、proposal 生成器迁移性等），这些需要后续实验验证。

### 0.2 建议的研究顺序与边界

1. **先研究现有 bank 上的连续证据验证/选择头（组合/校准层）——作为研究顺序的第一项，而不是“数据证明的最大瓶颈”。**
   - 理由：bank 已包含可成功候选；selection failure 7S 18.01pp / SN 12.10pp 是已有候选池内的可控损失，存在明确而可检验的优化对象。
   - 不建议：调权重、加硬阈值、按数据集删通道、或把扩容 bank 保留槽位当主要方向（仅 ≤2.16pp 新增覆盖上界，且会改变 bank 内 z-score/竞争）。
   - 需要研究的是组合/校准/冲突处理机制，而不是针对某数据集手工改权重；任何新方案都需另立计划、流程图和评审后再做固定协议评测。
2. **完整候选池覆盖不足是另一个独立、且失败占比更大的研究目标。**
   - 全池 27 候选无 RR1：7S 34.20pp / SN 14.95pp；其中 DA3 能成功的仅 11.50pp / 4.70pp，其余 22.70pp / 10.25pp 连 DA3 也失败。
   - 这需要**新的 proposal 生成机制/生成策略**，不是增大现有 bank 的保留槽位。
3. **证据通道边界：**
   - `normal_dot` 是当前比较中 **macro RR 最强的单通道**（7S .4605 vs combined .4642；SN .7031 vs combined .7079），且 AUC 最高（7S .838，SN .884）。多证据组合相对仅用 normal_dot 有明确的误差控制收益（RRE/RTE：7S 17.75°/0.306m → 6.40°/0.191m；SN 5.02°/0.152m → 4.68°/0.142m）。
   - 但**尚未证明五个通道分别必要或当前组合最优**：在 ScanNet 当前样本上，`loo_nn` 的 RR .71361 > 完整组合 .70794，RRE/RTE mean 与 median、bad_pose（248 < 253）均优于完整组合；7S 上 `loo_nn` 的 RR +0.76pp 但 RRE/RTE 变差（6.40→7.26°、0.191→0.195m）。这构成跨数据集权衡与校准空间，**不是修改冻结默认配置的建议**。
   - 7S selection miss 上与最高 combined 分数的 RR1 witness 对照，**D5 的平均加权负向分数贡献最大**（pooled −2.148；scene-macro −1.515），但 normal_dot 的 scene-macro 贡献为 −1.036，两者差距比 pooled 小；D5 的结论只表示“在该冻结选择失败集合和 witness 定义下，D5 的加权负向分数差最大”，**不证明 D5 权重过大**。7S 去掉 D5 会修复 184 对、破坏 149 对并恶化 RRE/RTE（6.40→10.03°、0.191→0.227m），说明 D5 同时提供保护与干扰。
4. **误差轴是“失败表征”，不是可直接预测收益的因果分解：**
   - 阈值表征：selection miss 中 RTE≥0.1m 占 94.0%（7S）/ 92.9%（SN）；RRE≥5° 占 40.3% / 17.1%；low-RRE/high-RTE 占 55.5% / 75.7%；both-high 占 38.5% / 17.1%。7S 有更大的旋转误差子群，ScanNet 更偏低 RRE 的平移超阈。
   - RMSE² 精确分解的均值：7S rot/trans/cross/total = 0.0740/0.0607/−0.0906/0.0441；SN = 0.2214/0.1267/−0.2405/0.1077。两数据集旋转项均值都**高于**平移项均值，且 cross 项强烈抵消；`no_cross` 占比（rot 40.6%/38.2%，trans 59.4%/61.8%）不是总 RMSE² 的因果贡献率。
   - **因此不能据此预测“只改善平移”会获得主要收益**；能说的是失败主要表现为 RTE 超阈，且 7S 还存在较大的旋转误差子群。

**一句话回答“应该优化当前架构的哪一部分”**：  
**按研究顺序，先研究现有 bank 上的连续证据验证/选择机制（组合/校准层；不扩容 bank slot、不调阈值/权重），因为正确候选已存在且失败损失可控；完整候选池覆盖不足（全池无 RR1）是另一个独立且失败占比更大的目标，需要新的 proposal 生成策略而不是扩大保留槽位。**

---

## 1. 诊断数据与可复现性

| 项 | 7Scenes | ScanNet |
|---|---|---|
| 正式全量结果 | `output/freereg_swapview/full_eval_d1d_7s.json` | `output/freereg_swapview/full_eval_d1d_scannet.json` |
| pair 数（固定 manifest） | 2629 | 551 |
| selector / version | `d1d_fixedbudget_multievidence_v2` / `d1d_fixedbudget_multievidence_v2_20261220` | 同左 |
| 冻结权重 | d5=3, normal_dot=4, edge_cd=2, rot=2, nn=1 | 同左 |
| 流程图 | `idea-stage/figures/structbank_diagnosis_flow.png` | 同左 |
| 诊断脚本 | `experiments/freereg_d1d/diag_structbank_bottleneck.py` | 同左 |
| 诊断 JSON | `output/freereg_swapview/structbank_bottleneck_diagnosis_20261220.json` | 同左 |
| 日志 | `output/freereg_swapview/structbank_bottleneck_diagnosis_20261220.log` | 同左 |

**Integrity checks（全部通过，失败会 abort）：**
- 每对候选通道长度 == `all_sources` 长度；7S features 24–27 / ScanNet 硬计算 27 顺序对齐。
- 复算各通道 bank 内 population z-score 与 combined weighted score，argmax 位置逐对等于归档 `selected_pool_index`。
- 选中候选候选级指标 RR 与归档 `branches.new_multiev.metric.RR` 逐对一致；RRE/RTE 差 <1e-6。
- `oracle_RR1`（新 bank / 旧 bank）逐对等于归档 `proposal_coverage.new_bank_14 / old_bank_14`；且验证新 bank RR1 ⊆ 全池 RR1。
- 失败分区四类互斥且计数和 == n；DA3 deficit 条件分解 scene-macro 恒等式误差 <1e-12。
- RMSE² 分解总和与归档 branch rmse² 逐对一致（相对误差 <1e-6）。
- shared-witness 加权贡献之和逐对等于 combined score gap（误差 <1e-9）。
- 脚本输出保留冻结 scorer version、weights、selector_contract 和 code fingerprints provenance。

**口径说明：** 下文的 `pooled` 是对全部 pair 的合并率，`scene_macro` 是先 each scene 求率/均值再跨 scene 等权平均；两者都给出，避免把 scene 组成差异误读。selection miss 的轴阈值（5°/0.1m）只做**描述性离线归因**，不参与选择，也没有设置任何门控。`oracle` 为上限参考，不代表可达收益。

---

## 2. 总结果与失败分区

| 指标（scene-macro RR） | 7Scenes | ScanNet |
|---|---|---|
| 当前 selected（StructBank-MEV） | **0.464192** | **0.707939** |
| 保留 14 槽新 bank oracle | 0.644248 | 0.828979 |
| 旧 14 槽 bank oracle | 0.566220 | 0.734022 |
| 全池 27 候选 oracle | 0.658002 | 0.850531 |
| FreeReg DA3 (`da3_prune`) | 0.516594 | 0.621788 |
| FreeReg raw | 0.397845 | 0.524640 |
| selection gap（新 bank oracle − selected） | **18.01pp** | **12.10pp** |
| all27 oracle − 新 bank oracle | **+1.38pp** | **+2.16pp** |
| DA3 − selected | **+5.24pp（我们输）** | **−8.62pp（我们赢）** |

### 2.1 互斥失败分区（B = 新 bank oracle RR1；U = 全池 27 oracle RR1；S = selected RR1）

| 分区 | 7S count | 7S pooled | 7S scene-macro | SN count | SN pooled | SN scene-macro |
|---|---:|---:|---:|---:|---:|---:|
| selected_success（S） | 1380 | 0.5249 | 0.4642 | 397 | 0.7205 | 0.7079 |
| selection_failure（¬S ∧ B：bank 有 RR1，选错） | **501** | **0.1906** | **0.1801** | **70** | **0.1270** | **0.1210** |
| retention_failure（¬S ∧ ¬B ∧ U：全池有 RR1，14 槽没保留） | **25** | **0.0095** | **0.0138** | **11** | **0.0200** | **0.0216** |
| generation_coverage_failure（¬S ∧ ¬B ∧ ¬U：全池无 RR1） | **723** | **0.2750** | **0.3420** | **73** | **0.1325** | **0.1495** |
| 合计 | 2629 | 1.0000 | 1.0000 | 551 | 1.0000 | 1.0000 |

**判读：**
- **保留槽位预算已接近饱和**：retention failure 仅 25 / 11 对；全池相对保留 bank 的 oracle 上限只有 +1.38 / +2.16pp。继续从现有 23–26 个 proposal 里增加槽位不是有效优化对象。
- **selection failure 是已有正确候选时最大的可控损失**：7S 18.01pp / SN 12.10pp，大于 retention failure 一个数量级。
- **generation coverage failure 是最大的总失败类**（7S 34.20pp、SN 14.95pp scene-macro），但它不是靠改选择头/保留槽位能修复的，而是 proposal generator 的覆盖上限；其中较大一部分连 DA3 也失败（7S 459 对，SN 50 对）。

### 2.2 DA3 差距条件分解（scene-macro）

| 分量 | 7S count | 7S scene-macro | SN count | SN scene-macro |
|---|---:|---:|---:|---:|
| DA3 成功、选中失败、bank 有 RR1（selection miss） | 260 | 0.09356 | 34 | 0.05428 |
| DA3 成功、选中失败、bank 无 RR1（outside bank 合计） | 280 | 0.12004 | 28 | 0.05412 |
| ├─ 全池有 RR1（仅 retention 丢掉） | 16 | 0.00502 | 5 | 0.00714 |
| └─ 全池也无 RR1（generation coverage） | 264 | 0.11502 | 23 | 0.04699 |
| 选中成功、DA3 失败（我们对 DA3 的优势） | 414 | 0.16120 | 108 | 0.19455 |
| both_success | 966 | 0.30299 | 289 | 0.51339 |
| both_fail | 709 | 0.32220 | 92 | 0.18366 |

恒等式校验：
- 7S：`0.516594 − 0.464192 = 0.052402 = 0.093564 + 0.120040 − 0.161202`
- SN：`0.621788 − 0.707939 = −0.086152 = 0.054279 + 0.054122 − 0.194553`

**为什么 ScanNet RR 能超过 DA3、而 7Scenes 低于 DA3（事件构成解释）：**
- 三个条件分量在 ScanNet 上都明显缩减：selection miss 9.36→5.43pp，DA3 成功但 bank 不覆盖 12.00→5.41pp（其中全池无 RR1 的 DA3 成功 11.50→4.70pp），同时本方法独有成功 16.12→19.46pp。净差从 7S 的 +5.24pp（DA3 占优）翻为 SN 的 −8.62pp（我们占优）。
- 7S 上 DA3 的领先并非单一原因：**bank 内选择错（9.36pp）与 bank 不覆盖（12.00pp）都大于 ScanNet 对应项**，两者合计被我们 16.12pp 的反超抵消后净剩 5.24pp。因此，“只归因于 selector”或“只归因于 proposal 不够”都不符合条件分解。
- **这还没有解释具体的域差异机制**（如深度质量、场景几何、重叠/可见性、proposal 生成器迁移性）；需要后续实验区分。

### 2.3 7S 分场景（selection failure vs generation failure vs DA3 差距）

| scene | n | RR | DA3 | new oracle | sel_fail | ret_fail | gen_fail | DA3 sel_miss | DA3 outside_bank | our wins vs DA3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chess | 347 | .519 | .700 | .795 | **.277** | .020 | .184 | .170 | .130 | .118 |
| fire | 504 | .417 | .331 | .589 | .173 | .008 | **.403** | .062 | .087 | .234 |
| heads | 60 | .267 | .583 | .467 | .200 | .050 | **.483** | .133 | .283 | .100 |
| office | 508 | .766 | .770 | .882 | .116 | .008 | .110 | .077 | .057 | .130 |
| pumpkin | 305 | .607 | .433 | .810 | **.203** | .003 | .187 | .079 | .059 | .311 |
| redkitchen | 855 | .455 | .619 | .667 | .212 | .007 | **.326** | .115 | .144 | .095 |
| stairs | 50 | .220 | .180 | .300 | .080 | .000 | **.700** | .020 | .080 | .140 |

**7S 分场景判读：** 输给 DA3 最大的 redkitchen（855 对）中，gen_fail 32.6% > sel_fail 21.2%，DA3 outside_bank 14.4pp 也略大于 selection miss 11.5pp；chess（347 对）则是 sel_fail 27.7% 最大、DA3 selection miss 17.0pp > outside 13.0pp；heads 的 gen_fail（48.3%）与 DA3 outside_bank（28.3pp）都很大，但样本仅 60；fire/pumpkin/stairs 虽然 gen_fail 高，却因为我们 wins vs DA3 也高而总体赢 DA3。**因此 7S 的 DA3 差距不是某一个场景或单一机制造成；验证头和 proposal 生成覆盖在 redkitchen/chess/heads 上各有贡献。** ScanNet 的 70 个 selection miss 分散在多个 scene（如 scene0309_00 0.333、scene0661_00 0.280、scene0223_00 0.231、scene0701_01 0.222、scene0569_00 0.211、scene0575_02 0.200、scene0493_01 0.200 等）。

---

## 3. 误差轴与 RMSE² 分解

### 3.1 selection miss 的轴统计（描述性，不用于选择）

| 指标 | 7S count | 7S 占 miss | 7S scene-macro（全部 pair 口径） | SN count | SN 占 miss | SN scene-macro（全部 pair 口径） |
|---|---:|---:|---:|---:|---:|---:|
| RRE ≥ 5° | 202 | 40.3% | 0.0860 | 12 | 17.1% | 0.0178 |
| RTE ≥ 0.1m | 471 | **94.0%** | 0.1641 | 65 | **92.9%** | 0.1079 |
| low-RRE / high-RTE（RRE<5°, RTE≥0.1） | 278 | **55.5%** | 0.0851 | 53 | **75.7%** | 0.0900 |
| high-RRE / low-RTE（RRE≥5°, RTE<0.1） | 9 | 1.8% | 0.0070 | 0 | 0.0% | 0.0000 |
| both high（RRE≥5°, RTE≥0.1） | 193 | 38.5% | 0.0790 | 12 | 17.1% | 0.0178 |
| both below（RRE<5°, RTE<0.1） | 21 | 4.2% | 0.0089 | 5 | 7.1% | 0.0132 |
| oracle 同候选 both5 仍成立 | 251 | 50.1% | 0.0901 | 53 | 75.7% | 0.0890 |
| oracle 候选 RRE<5° | 475 | 94.8% | 0.1617 | 70 | 100.0% | 0.1210 |
| oracle 候选 RTE<0.1m | 281 | 56.1% | 0.1144 | 54 | 77.1% | 0.0915 |

### 3.2 精确 RMSE² 分解（selection miss 上）

定义：`RMSE² = mean_p ||(R_gt − R_est) p||² + ||t_gt − t_est||² + 2 mean_p ((R_gt − R_est) p · (t_gt − t_est))`
= `rot_term + trans_term + cross_term`，与归档 branch `rmse²` 逐对校验一致。

| 统计 | 7S pooled mean | 7S scene-macro mean | SN pooled mean | SN scene-macro mean |
|---|---:|---:|---:|---:|
| rot_term | 0.07399 | 0.06765 | 0.22144 | 0.29937 |
| trans_term | 0.06074 | 0.05507 | 0.12672 | 0.16374 |
| cross_term | −0.09059 | −0.08466 | −0.24050 | −0.31916 |
| total RMSE² | 0.04414 | 0.03807 | 0.10766 | 0.14395 |
| 平均无 cross 占比 rot / trans | 0.406 / 0.594 | — | 0.382 / 0.618 | — |
| pair 中 rot_term > trans_term 比例 | 0.339 | 0.398 | 0.286 | 0.268 |

**宏平均有效覆盖（miss 条件）：** 7S RMSE²/witness 宏平均覆盖 **7/7 scenes，501/501 misses**；ScanNet 覆盖 **25/31 scenes，70/70 misses**（6 个 scene 没有 selection miss，故 scene-macro 只对 25 个有 miss 的 scene 等权平均；JSON 中 `scene_macro.coverage` 与 `scene_macro_coverage` 记录此信息）。

**结论（失败表征，不是因果收益分解）：** 阈值层面绝大多数学错 pair 都表现为 RTE 超阈（94%/93%），ScanNet 更是 75.7% 的低 RRE/高 RTE；但 RMSE² 分解的平均 rot_term 在两数据集都高于 trans_term，且 cross 项强负，`no_cross` 占比不是总 RMSE² 的因果贡献率。**不能据此预测仅改善平移会获得主要收益，也不能只优化旋转；可以确定的是：7S 存在更大的旋转误差子群（RRE≥5° 占 40.3%，both-high 38.5%）明显多于 ScanNet（17.1%/17.1%），而 ScanNet 的失败更集中于低 RRE 下的平移偏差。**

---

## 4. 五通道证据与选择头

### 4.1 单通道 / LOO / combined 选择指标（全部 scene-macro；RR / RRE mean,median / RTE mean,median / bad_rate,bad_total）

**7Scenes (n=2629):**

| 模式 | RR | RRE mean/median | RTE mean/median | bad_rate / bad_total |
|---|---:|---:|---:|---:|
| combined（默认） | **0.4642** | **6.400 / 4.486** | **0.1910 / 0.1552** | **0.7301 / 1832** |
| uniform | 0.4337 | 6.471 / 4.515 | 0.1993 / 0.1609 | 0.7505 / 1898 |
| only_d5 | 0.3394 | 7.836 / 5.170 | 0.2326 / 0.1908 | 0.8160 / 2063 |
| only_normal_dot | 0.4605 | 17.753 / 11.051 | 0.3059 / 0.2267 | 0.7392 / 1843 |
| only_edge_cd | 0.2842 | 15.778 / 5.582 | 0.3445 / 0.2002 | 0.8450 / 2156 |
| only_rot | 0.2504 | 17.577 / 5.159 | 0.3598 / 0.2239 | 0.8631 / 2216 |
| only_nn | 0.3177 | 8.380 / 5.304 | 0.2351 / 0.1945 | 0.8472 / 2151 |
| loo_d5 | 0.4699 | 10.028 / 4.610 | 0.2271 / 0.1560 | 0.7319 / 1831 |
| loo_normal_dot | 0.3833 | 7.062 / 4.590 | 0.2158 / 0.1745 | 0.7827 / 1980 |
| loo_edge_cd | 0.4399 | 7.833 / 4.571 | 0.2105 / 0.1644 | 0.7435 / 1881 |
| loo_rot | 0.4498 | 7.111 / 4.721 | 0.2015 / 0.1592 | 0.7525 / 1877 |
| loo_nn | 0.4718 | 7.259 / 4.512 | 0.1946 / 0.1540 | 0.7269 / 1821 |

**ScanNet (n=551):**

| 模式 | RR | RRE mean/median | RTE mean/median | bad_rate / bad_total |
|---|---:|---:|---:|---:|
| combined（默认） | **0.7079** | **4.678 / 2.579** | **0.1422 / 0.1047** | **0.4472 / 253** |
| uniform | 0.6957 | 4.766 / 2.642 | 0.1507 / 0.1059 | 0.4692 / 261 |
| only_d5 | 0.6302 | 4.495 / 3.025 | 0.1567 / 0.1218 | 0.5507 / 314 |
| only_normal_dot | 0.7031 | 5.022 / 2.731 | 0.1515 / 0.1131 | 0.4616 / 262 |
| only_edge_cd | 0.2975 | 26.209 / 15.664 | 0.5543 / 0.4277 | 0.7925 / 445 |
| only_rot | 0.4303 | 13.085 / 3.387 | 0.3264 / 0.1787 | 0.6715 / 380 |
| only_nn | 0.5777 | 6.612 / 3.319 | 0.1944 / 0.1282 | 0.5927 / 334 |
| loo_d5 | 0.6838 | 6.355 / 2.643 | 0.1758 / 0.1113 | 0.4667 / 264 |
| loo_normal_dot | 0.6537 | 5.477 / 2.781 | 0.1673 / 0.1128 | 0.4902 / 279 |
| loo_edge_cd | 0.7172 | 4.655 / 2.691 | 0.1468 / 0.1059 | 0.4474 / 258 |
| loo_rot | 0.7119 | 4.735 / 2.601 | 0.1440 / 0.1066 | 0.4632 / 265 |
| loo_nn | 0.7136 | 4.640 / 2.547 | 0.1416 / 0.1047 | 0.4372 / 248 |

**Paired LOO vs combined（repairs / regressions / net / RR macro delta）：**
- 7S: loo_d5 184/149/+35/+0.57pp；loo_nn 66/39/+27/+0.76pp；loo_normal_dot 72/348/−276/−8.09pp；loo_edge_cd 56/141/−85/−2.43pp；loo_rot 55/95/−40/−1.44pp。
- SN: loo_edge_cd 16/13/+3/+0.93pp；loo_nn 8/6/+2/+0.57pp；loo_rot 12/13/−1/+0.40pp；loo_normal_dot 10/43/−33/−5.43pp；loo_d5 15/28/−13/−2.41pp。

**判读：**
- `normal_dot` 是当前比较中 macro RR 最强的单通道（7S −0.37pp，SN −0.48pp vs combined），AUC/top1 最高（见下），且 LOO 掉点最大；但它并非在所有指标上都最优：only_normal_dot 的 RRE/RTE 在 7S 暴涨到 17.75°/0.306m，而组合为 6.40°/0.191m。
- 组合相对 only_normal_dot 有明确的**误差控制收益**，但**尚未证明五个通道分别必要或当前组合最优**：ScanNet 当前样本上 `loo_nn` 的 RR .7136 > combined .7079，RRE/RTE mean 与 median（4.640/2.547、0.1416/0.1047 vs 4.678/2.579、0.1422/0.1047）和 bad_total（248 vs 253）均更好；7S 上 loo_nn RR +0.76pp 但 RRE/RTE 变差（6.40→7.26°、0.191→0.195m）。loo_d5 在 7S 的 RR +0.57pp 也伴随 RRE +3.63°、RTE +0.036m 变差（修复 184、破坏 149）。
- 这仅是诊断性 LOO，不是允许的调参结论；它说明通道权重/交互存在跨数据集差异与校准空间，下一步应研究**证据聚合/校准机制**，而不是针对数据集手调权重或删除通道。

### 4.2 通道诊断（oracle RR1 pairs 内，pooled / scene-macro）

| 通道 | 7S AUC pooled/macro | 7S top1_RR pooled/macro | 7S Spearman(−RRE) | 7S Spearman(−RTE) | SN AUC pooled/macro | SN top1_RR pooled/macro | SN Spearman(−RRE) | SN Spearman(−RTE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d5 | .650/.676 | .530/.500 | .252/.302 | .348/.425 | .854/.852 | .749/.728 | .438/.409 | .627/.624 |
| normal_dot | **.838/.797** | **.753/.700** | .400/.343 | .492/.392 | **.884/.871** | .846/.851 | .531/.509 | .610/.562 |
| edge_cd | .697/.700 | .469/.429 | .290/.324 | .309/.326 | .528/.536 | .345/.372 | .052/.058 | −.012/.002 |
| rot | .627/.626 | .401/.377 | .385/.368 | .274/.258 | .634/.631 | .493/.486 | .434/.442 | .270/.256 |
| nn | .688/.682 | .505/.462 | .291/.328 | .371/.399 | .833/.833 | .692/.694 | .413/.397 | .569/.581 |
| combined | **.853/.849** | .734/.709 | .499/.515 | .597/.591 | **.908/.901** | **.850/.826** | .587/.565 | .686/.673 |

- 7S：normal_dot 的 pooled top1_RR（.753）甚至高于 combined（.734），但 scene-macro 低于 combined（.700 vs .709）；combined 的 AUC/Spearman 更高。说明 7S 上 normal_dot 是强单证据，组合主要在场景平衡和 RRE/RTE 上增益。
- ScanNet：edge_cd 的 AUC 仅 .528、Spearman(−RTE) ≈ −.012/.002，单通道几乎无排序能力且有负贡献；但 combined LOO edge_cd 仅 +0.93pp，影响远小于 normal_dot。存在明显的通道冗余/负交互问题，值得在验证头聚合层研究，而不是按数据集删通道。

### 4.3 selection miss 上的 shared-witness 加权贡献

定义：对每个 selection miss（bank 有 RR1 且选错），witness = bank 内 combined score 最高的 RR1 候选；每通道贡献 `w_k · (Z_witness,k − Z_selected,k)`，五通道之和逐对精确等于 `combined[witness] − combined[selected]`（均值见下，均为负因为 selected 是 combined argmax）。

| 贡献项 | 7S pooled mean | 7S median | 7S 负比例 | 7S scene-macro mean | SN pooled mean | SN median | SN 负比例 | SN scene-macro mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| total score gap | −3.310 | −2.189 | — | −3.157 | −2.211 | −1.552 | — | −2.072 |
| d5 | **−2.148** | −1.463 | **73.1%** | **−1.515** | **−0.753** | −0.331 | 68.6% | **−0.558** |
| nn | −0.533 | −0.316 | 67.9% | −0.277 | −0.112 | −0.013 | 54.3% | −0.104 |
| edge_cd | −0.294 | −0.131 | 54.9% | −0.285 | −0.443 | −0.304 | 60.0% | −0.456 |
| normal_dot | −0.187 | −0.019 | 50.1% | −1.036 | −0.495 | −0.254 | 55.7% | −0.416 |
| rot | −0.147 | 0.000 | 49.1% | −0.043 | −0.409 | −0.071 | 52.9% | −0.538 |

**宏平均有效覆盖：** 7S witness 宏平均覆盖 7/7 scenes、501/501 misses；ScanNet 覆盖 25/31 scenes、70/70 misses。`sum_check_max_abs_error` 实测 7S 3.55e-15、ScanNet 2.66e-15（均通过 <1e-9 校验）。

**判读（避免因果误读）：** 这不是“D5 单独错”，而是 combined 分数在 miss 上整体给错误候选更高的通道证据。准确表述是：**在冻结选择失败、对照最高组合分数 RR1 witness 时，D5 的平均加权负向分数贡献最大**（7S pooled −2.148，scene-macro −1.515）；但 normal_dot 的 scene-macro 贡献为 −1.036，差距比 pooled 口径小，且 pooled 与 scene-macro 的差异说明 scene 组成影响很大。这不证明“D5 权重过大”；7S 去掉 D5 修复 184 对、破坏 149 对并恶化 RRE/RTE，说明它同时提供保护与干扰。ScanNet 上贡献更分散（d5 / normal_dot / edge_cd / rot 均显著为负）。优化方向应研究**组合头的证据聚合/校准/冲突处理**，不能把“删掉 D5”作为结论。

---

## 5. 成本（仅组件/worker 耗时，不是端到端 FPS）

正式计时来自冻结全量评测（`selection_wall_sec` / worker pool 并行计时）：

| 项（mean sec / pair） | 7Scenes | ScanNet |
|---|---:|---:|
| selection worker latency (parallel pool) | 6.034 | 6.794 |
| parallel wall pairs/s (full workload) | 7.645 | 6.551 |
| retained-bank verifier replay total | 4.095 | 4.502 |
| ├─ d5 load+score | 0.0545 (1.33%) | 0.0655 (1.45%) |
| ├─ rot normals load+score | 0.4126 (10.08%) | 0.4699 (10.44%) |
| ├─ fixedfield (normal_dot+edge_cd) load+build+score | **3.6157 (88.29%)** | **3.9354 (87.42%)** |
| ├─ nn cache+sample+tree+score | 0.0122 (0.30%) | 0.0306 (0.68%) |
| └─ selector combine | 0.0004 (0.01%) | 0.0005 (0.01%) |
| full-pool 27-candidate attribution total | 5.124 | 5.736 |
| └─ fixedfield representation build | 3.174 (77.5% of retained) | 3.372 (74.9% of retained) |
| archived D4 proposal generation (not re-timed) | 12.46 s/pair | 13.48 s/pair |
| archived SP proposal generation (not re-timed) | 60.85 s/pair | 78.93 s/pair |

**披露：** `normal_dot` 与 `edge_cd` 共享一次 `FixedSourceViewObjective` 计算，计时块无法拆分二者的独立边际成本；D4/SP proposal 生成时间来自归档，不是本次重新计时；上述不是端到端 FPS，full-pool attribution 与 retained replay 不同 workload。若优化验证头，**结构表示构建（fixedfield build）占 retained 时间的 75–78%** 是主要计算成本，但 `normal_dot` 又是最强证据通道；若降低其成本需谨慎验证对 RR/RRE/RTE 的影响。

---

## 6. 下一步最小优化对象（建议，不在本轮修改代码/默认配置）

按诊断证据排序：

1. **主对象：现有 bank 上的连续证据验证/选择头（组合/校准层）**
   - 目标：回收 selection failure（7S 上限 18.01pp，SN 上限 12.10pp）中的一部分，同时保持 RRE/RTE/bad_pose 不劣化。
   - 不建议：调权重、加硬阈值、删除通道、扩容 bank slot（以上分别违反规则或证据显示无收益）。
   - 可研究方向：多通道证据冲突/置信度校准；normal_dot 主导但需与 D5/NN 的互补；7S 上 D5 权重主导的错选；edge_cd 在 ScanNet 上低 AUC/负交互的冗余处理。任何新具体方案必须另立实验计划、先画模型/推理流程图并提交评审，再在 7S/ScanNet 固定协议上验证。
2. **第二对象（独立路线）：新的 proposal 生成覆盖**
   - 全池 27 候选无 RR1：7S 34.20pp / SN 14.95pp scene-macro；其中 DA3 能成功的只有 11.50pp / 4.70pp。现有 bank 保留槽位上限仅 +1.38pp / +2.16pp，所以需要**新的 proposal 生成器/生成策略**，不是扩大保留槽位。
3. **误差轴不单独设第一优先级**：RTE≥0.1m 覆盖 94%/93% 的 miss，但 RMSE² rot/trans 能量均显著且 cross 抵消大；7S 旋转-heavy 子群需单独检查，ScanNet 更偏低 RRE 平移差。

---

## 7. 局限与诚实披露

- 所有 oracle/selection gap 是**归因上界**，不是可实现的 RR 提升；选择头达到 oracle 需要完美区分 RR1 与非 RR1，不能拿上界当承诺。
- 离线 GT 只用于错误归因；脚本没有改变推理/选择，也没有在推理中使用 GT/label/ROI。
- 轴阈值（RRE≥5°/RTE≥0.1m）只作描述性统计；RMSE² 的 cross 项可正可负，本文不把 rot/trans 能量占比当作可分解的独立可优化量。
- 通道共享 witness 定义依赖 combined score 最高的 RR1 候选；贡献分解是“分数差的加权归因”，不是因果干预。
- `normal_dot`/`edge_cd` 共享 objective 计时不可拆分，已在成本表中明确披露。
- 7S 探索与正式结果都来自已冻结同一配置；本轮未做任何调参或新选择实验。
- 本文推荐的“先研究验证头、再研究新 proposal 生成”是结果后的研究顺序建议，不是预注册优先级；原有探索性决策规则见计划文档 §4，结果后修订记录见 §6。

---

## 8. 复现命令

```bash
cd /home/data/return/paper_exam/FreeReg
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python -m py_compile experiments/freereg_d1d/diag_structbank_bottleneck.py
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_d1d/diag_structbank_bottleneck.py \
  > output/freereg_swapview/structbank_bottleneck_diagnosis_20261220.log 2>&1
```

对应流程图：`idea-stage/figures/structbank_diagnosis_flow.png`（由 `idea-stage/figures/draw_structbank_diagnosis_flow.py` 生成）。


## 9. 评审记录

- Codex MCP `gpt-6-astra`（reasoning max），thread `01a2939f-cce7-7fe2-b67a-83362200a550`。
- 第一轮（初版诊断脚本/计划）：**ACCEPT WITH FIXES**，4 MAJOR + 2 MINOR —— 互斥 failure partition（去掉 0.02 cutoff）、DA3 deficit 条件分解+恒等式、shared-witness 加权贡献与 paired LOO/AUC/Spearman/margin 的 pooled 与 scene-macro 口径、RMSE² rot/trans/cross 精确分解、integrity checks fail-fast+provenance、cost 明细与 caveat。已在 `diag_structbank_bottleneck.py` 实现并运行。
- 第二轮（修订脚本+实际输出+结论）：**ACCEPT WITH FIXES**，无 CRITICAL/推翻数字 MAJOR；要求收窄结论边界：
  1) “选择头第一优先”仅作研究顺序，不能宣称数据证明的最大瓶颈（生成覆盖失败 34.20/14.95pp 大于选择失败 18.01/12.10pp）；
  2) 不能宣称五通道分别必要/组合最优（ScanNet loo_nn 当前样本各项略优；normal_dot 是 macro RR 最强单通道，组合相对 only_normal 有误差控制收益）；
  3) 误差轴改为失败表征，不能预测只优化平移的收益；
  4) D5 结论限定为冻结 selection miss/最高 combined RR1 witness 条件，并同时报告 pooled 与 scene-macro；
  5) 补 7S 成本比例（D5 1.33%、rot 10.08%、fixedfield 88.29%、NN 0.30%、build_rep 77.49%）、ScanNet miss 宏平均覆盖 25/31 scenes 与 7S 7/7 scenes/样本数、`sum_check_max_abs_error` 实测值（7S 3.55e-15 / ScanNet 2.66e-15）、同步计划/流程图时间记录。
- 上述结论边界与元数据修正已全部落实到本文件、plan §6、流程图和 JSON，无任何冻结方法/默认配置/推理路径改动。
