# 实例场补结构场：Pilot 结果与结论（2026-12-20，protocol PICF-P1-20261220）

## 0. 研究动机重述
用户提出：当前结构场（D1–D3 平面/法向/edge field，驱动 SP proposal 与 D5/normal_dot/edge_cd 验证头）在纹理多、实例多的场景可能不适用，是否可构建一个“实例场”刚好补上结构场弱势。本轮先进行文献调研、候选机制筛选、查新、外部评审，并用最小可证伪 pilot 检验首选机制；**不训练、推理/选择不读 GT/标注/ROI、无硬阈值分类门控、无 RoMa/FreeReg 分支/特征/缓存、不修改冻结默认 StructBank-MEV**。

## 1. 本轮交付的机制与协议
- 计划与修订：`idea-stage/INSTANCE_FIELD_DISCOVERY_PLAN_20261220.md`（含 Codex brainstorm §5、评审修复 §6）；流程图：`idea-stage/figures/instance_field_pilot_flow.png`。
- 代码目录（按规约复制 pipeline）：`experiments/freereg_instancefield/`
  - `prepare_pilot_pairs.py`：固定 pilot 样本 = 7S canonical dev56（56，7 scenes×8；已知开发集，不是独立确认）+ ScanNet RULE `PICF-P1-20261220`：md5(RULE+":"+scene) 前 16 个 distinct scenes，每 scene 取 md5(RULE+":"+pair_id) 第 1 对 → 16 pairs。72 对 fixed denominator，非按结果选样；规则修订发生在运行 SAM3/pilot 前、未查看结果，旧 md5(pair_id) 初选仅用于检查 scene 覆盖（10 scenes，某 scene 3 对），未用于任何结果。
  - `sam3_instance_field.py`：本地冻结 SAM3 `model.forward_grounding()` raw 输出（`model.eval()` + `torch.inference_mode()`；绕过 `Sam3Processor` 的 score/0.5 过滤；raw mask logits 先 interpolate 再 sigmoid；全部 200 queries/prompt × 20 固定通用室内 prompt 名称 = 4000 raw query slots；不 NMS/top-k/area 阈值）；连续聚合 `M_s=max_j score_j*p_j`，以及 **same max-magnitude query** 的 signed boundary vector `(Gx_s,Gy_s)=score_j*grad p_j`、`B_s=|(Gx_s,Gy_s)|`；缓存键 `(dataset, resolved source_rgb path)` + sha1 目录，读取校验 source_rgb，避免同名 frame 冲突。
  - `instance_field_probe.py`：主机制 **有向遮挡所有权场 E_occ_dir**：对候选 T（s2t），把完整 target 点云按 `T_c2i=inv(T)` 渲染到 source 视角 raw z-buffer `D_ts`，在 source mask boundary 沿 unit normal `n_s` ±2px 取两侧；source DA3 深度差 `d_s=logD_s(+)-logD_s(-)`、target 渲染深度差 `d_t=logD_ts(+)-logD_ts(-)`；固定 source 证据分母（`B_s * |∇mask| support * |d_s| * source_support`），target 支持仅作连续权重，不重归一化；`E_occ_dir = Σ w_support * exp(-0.5*((d_s-d_t)/0.15)^2) / fixed_source_evidence`；无阈值。对照：`occ_undir`（|d_s| vs |d_t|）、`occ_signflip`（ds vs -dt 单侧符号翻转，同采样位置/权重）、`occ_shuffled`（随机方向）、`occ_spatial_shift`（边界向量空间 roll）、`occ_da3`（DA3-only geometry boundary/normal/weight，不用 SAM3）、交叉 `occ_cross_mn_gw`（mask normal + DA3 weight）、`occ_cross_gn_mw`（DA3 normal + mask weight）；另有 surface/free_safe/boundary 通道（固定 source 分母，support 分开记录）。
  - `texture_premise_diag.py`：full 7S 2629/SN 551 RGB grad/entropy 与 frozen formal RR/failure 关联（scene-internal + overlap partial Spearman）。
  - `test_instance_field_units.py`：5 项自测全部通过（pose 方向：good rmse 4.64e-16 vs wrong direction 1.534；零证据=0 非1；合成 directed match 1.0 vs flip 0.0008，signflip 对照>match；matched/penetration/back/empty free_safe 语义；torch query permutation + duplicate 不变性）。
- 冻结默认无任何修改；GT 只在离线 `_cand_metrics` 与 GT observability/GT-depth offline intervention 中使用；selected branch metric parity 逐对校验（GT 必须传 `T_gt_c2i=inv(T_gt_s2t)`，已修复初版方向 bug 并自测）。

## 2. 主要结果（72 对 pilot；per dataset separately, scene-macro）

### 2.1 Frozen bank 候选评价（primary = inst_occ_dir；固定 fusion rule = combined + z(occ_dir)*1）
**7Scenes (56 pairs, 7 scenes, 37 oracle pairs, 37 AUC defined, 0 NA):**

| 通道 | selected RR | RRE mean/median | RTE mean/median | bad_rate/total | within-pair AUC | top1 RR/oracle | repairs/regressions | ΔRR vs combined [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| existing_combined | .5000 | 5.232/4.694 | .1735/.1420 | .7143/40 | .8685 | .7160 | 0/0 | 0 |
| existing_normal_dot | .4286 | 14.972/7.621 | .3063/.2124 | .7321/41 | .7831 | .6122 | 0/4 | −.0714 [−.143,−.018] |
| existing_d5 | .3571 | 5.733/4.973 | .2062/.1628 | .7679/43 | .6588 | .5051 | 2/10 | −.1429 [−.268,−.018] |
| existing_edge_cd | .4107 | 12.133/5.690 | .2756/.1797 | .7500/42 | .7325 | .5587 | 2/7 | −.0893 [−.161,−.036] |
| **inst_occ_dir (primary)** | **.2857** | **23.565/12.558** | **.4009/.2812** | **.8393/47** | **.5669** | **.3665** | **1/13** | **−.2143 [−.304,−.125]** |
| inst_occ_undir | .3036 | 20.119/6.178 | .3710/.2393 | .8393/47 | .5909 | .3895 | 2/13 | −.1964 [−.286,−.107] |
| inst_occ_signflip | .2857 | 23.427/12.010 | .3802/.2426 | .8571/48 | .5289 | .3741 | 2/14 | −.2143 [−.339,−.089] |
| inst_occ_shuffled | .3214 | 17.019/6.229 | .3430/.1774 | .8214/46 | .5343 | .4073 | 2/12 | −.1786 [−.250,−.125] |
| inst_occ_spatial_shift | .2500 | 26.187/13.118 | .4797/.3207 | .8393/47 | .5511 | .2925 | 1/15 | −.2500 [−.429,−.071] |
| inst_occ_da3 (DA3-only) | .3214 | 22.213/16.754 | .3997/.3524 | .8571/48 | .5983 | .4677 | 3/13 | −.1786 [−.268,−.089] |
| inst_occ_cross_mn_gw | .3036 | 20.150/11.524 | .3713/.2848 | .9107/51 | .6081 | .4294 | 2/13 | −.1964 [−.286,−.107] |
| inst_occ_cross_gn_mw | .2857 | 23.274/11.872 | .4259/.3070 | .8214/46 | .5701 | .3665 | 1/13 | −.2143 [−.304,−.125] |
| inst_surface | .2321 | 17.248/7.848 | .3877/.2417 | .8214/46 | .5263 | .2857 | 2/17 | −.2679 [−.446,−.054] |
| inst_boundary | .3036 | 10.590/5.937 | .2525/.1937 | .7857/44 | .5828 | .4558 | 1/12 | −.1964 [−.304,−.107] |
| inst_free_safe | .1964 | 33.640/18.842 | .4992/.3207 | .8571/48 | .5143 | .2364 | 2/19 | −.3036 [−.482,−.143] |
| combined + z(occ_dir)*1 | .4821 | 5.238/4.492 | .1798/.1584 | .7321/41 | .8637 | .6956 | 1/2 | −.0179 [−.054,0] |
| occ_dir conditional residual (control old) | .3036 | 23.410/12.325 | .4006/.2802 | .8214/46 | .4966 | .3869 | 2/13 | −.1964 [−.286,−.107] |
| occ_dir conditional residual (+support) | .2321 | 23.515/6.307 | .4256/.2605 | .8571/48 | .4962 | .2509 | 0/15 | −.2679 [−.339,−.179] |

**ScanNet (16 pairs, 16 distinct scenes, 12 oracle pairs, 11 AUC defined, 1 NA):**

| 通道 | selected RR | RRE mean/median | RTE mean/median | bad_rate/total | within-pair AUC | top1 RR/oracle | repairs/regressions | ΔRR vs combined [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| existing_combined | .5625 | 10.591/10.591 | .2131/.2131 | .5000/8 | .8972 | .7500 | 0/0 | 0 |
| existing_normal_dot | .7500 | 2.916/2.916 | .1177/.1177 | .5000/8 | .9442 | 1.0000 | 3/0 | +.1875 [0,+.375] |
| existing_d5 | .5625 | 3.395/3.395 | .1254/.1254 | .5625/9 | .8628 | .7500 | 1/1 | 0 [−.188,+.188] |
| existing_edge_cd | .3125 | 22.840/22.840 | .4118/.4118 | .8750/14 | .5554 | .4167 | 1/5 | −.2500 [−.563,+.062] |
| **inst_occ_dir (primary)** | **.3750** | **15.229/15.229** | **.2831/.2831** | **.6875/11** | **.4063** | **.5000** | **0/3** | **−.1875 [−.375,0]** |
| inst_occ_undir | .4375 | 15.363/15.363 | .2693/.2693 | .6250/10 | .4662 | .5833 | 1/3 | −.1250 [−.375,+.125] |
| inst_occ_signflip | .3750 | 15.384/15.384 | .2795/.2795 | .8750/14 | .4405 | .5000 | 1/4 | −.1875 [−.437,+.062] |
| inst_occ_shuffled | .3125 | 12.066/12.066 | .3465/.3465 | .7500/12 | .3952 | .4167 | 0/4 | −.2500 [−.500,−.063] |
| inst_occ_spatial_shift | .1875 | 6.368/6.368 | .2309/.2309 | .7500/12 | .3246 | .2500 | 0/6 | −.3750 [−.625,−.188] |
| inst_occ_da3 | .3750 | 4.527/4.527 | .2028/.2028 | .6875/11 | .4222 | .5000 | 2/5 | −.1875 [−.500,+.125] |
| inst_occ_cross_mn_gw | .3750 | 4.886/4.886 | .1946/.1946 | .5625/9 | .4004 | .5000 | 1/4 | −.1875 [−.437,+.062] |
| inst_occ_cross_gn_mw | .3750 | 4.437/4.437 | .2336/.2336 | .7500/12 | .3959 | .5000 | 2/5 | −.1875 [−.500,+.125] |
| inst_surface | .4375 | 4.733/4.733 | .2537/.2537 | .7500/12 | .7518 | .5833 | 3/5 | −.1250 [−.500,+.188] |
| inst_boundary | .5000 | 16.392/16.392 | .3274/.3274 | .6875/11 | .6409 | .6667 | 1/2 | −.0625 [−.250,+.125] |
| inst_free_safe | .5625 | 15.415/15.415 | .2269/.2269 | .5625/9 | .8778 | .7500 | 2/2 | 0 [−.250,+.250] |
| combined + z(occ_dir)*1 | .5625 | 10.600/10.600 | .2073/.2073 | .5000/8 | .8903 | .7500 | 1/1 | 0 [−.188,+.188] |
| occ_dir conditional residual (old) | .3750 | 15.471/15.471 | .3162/.3162 | .6875/11 | .3787 | .5000 | 0/3 | −.1875 [−.375,0] |
| occ_dir conditional residual (+support) | .4375 | 4.279/4.279 | .1881/.1881 | .6250/10 | .3804 | .5833 | 0/2 | −.1250 [−.313,0] |

> 小样本 SN 上只有 16 对/12 oracle；单个通道波动大（如 free_safe 高因 one-sided 语义且 GT observability 反向，不能当正向证据）；主机制 occ_dir 在两个数据集均大幅低于 frozen combined。

### 2.2 GT 位姿可观测性（corrected controls；offline only；scene-macro mean GT−controls）
> **Erratum (research-review thread `01a293e5-0c34-74b0-b789-9d1e176002c6`)**: 初版 `CONTROL_SPECS` 的 kind 用 `near/far` 表示旋转，代码用 `'rot' in kind` 判断导致旋转控制被错误执行为 ±3m/±15m 平移。已修复为显式 `near_rot/near_tr/far_rot/far_tr`，加入 `test_control_transform_construction` 单测，重跑 72 对（候选级 RR/AUC/融合不受控制逻辑影响，数值不变；只有 GT observability/GT-depth intervention 更新）。修正后 near=±3°/±0.05m，far=±15°/±0.25m。

| 分量 | 7S near Δ / frac>0 | 7S far Δ / frac>0 | SN near Δ / frac>0 | SN far Δ / frac>0 |
|---|---:|---:|---:|---:|
| occ_dir (primary) | +0.00012 / .625 | +0.00101 / .804 | +0.00145 / .812 | +0.00223 / .938 |
| occ_undir | +0.00010 / .554 | +0.00112 / .821 | +0.00127 / .812 | +0.00225 / .938 |
| occ_signflip | −0.00002 / .464 | +0.00056 / .714 | +0.00001 / .438 | +0.00041 / .750 |
| occ_shuffled | +0.00043 / .536 | +0.00115 / .714 | +0.00076 / .688 | +0.00142 / .812 |
| occ_spatial_shift | +0.00045 / .500 | +0.00120 / .696 | +0.00105 / .562 | +0.00159 / .750 |
| occ_da3 (DA3-only) | +0.00026 / .411 | +0.00099 / .714 | +0.00185 / .688 | +0.00282 / 1.000 |
| occ_cross_mn_gw | +0.00019 / .464 | +0.00088 / .786 | +0.00192 / .625 | +0.00281 / .875 |
| occ_cross_gn_mw | +0.00031 / .536 | +0.00116 / .804 | +0.00123 / .812 | +0.00216 / .938 |
| surface | +0.00047 / .554 | +0.00428 / .875 | +0.00109 / .812 | +0.00990 / 1.000 |
| free_safe | +0.00018 / .714 | −0.00014 / .625 | +0.00058 / .875 | +0.00124 / .750 |

- **方向没有带来可靠优势**：7S near/far occ_dir (+.00012/+.00101) 不优于 undir (+.00010/+.00112)、shuffled (+.00043/+.00115)、spatial_shift (+.00045/+.00120)；SN near occ_dir (+.00145) 略高于 undir (+.00127) 但低于 DA3-only (+.00185) 与 cross_mn_gw (+.00192)，far occ_dir (+.00223) 与 undir (+.00225) 持平且低于 DA3-only (+.00282)。**按预注册 kill criteria，② directed occlusion ownership 判 NO-GO（研究评审判 ABANDON）**。
- GT-depth 仅离线干预（evaluator 读 source GT depth；subset controls）下：7S occ_dir near/far +.00048/+.00129（frac .750/.911），SN +.00127/+.00288（frac .562/.812）；DA3-only 7S near −.00101、far +.00067，SN +.00307/+.00551；surface 7S +.00221/+.00931，SN +.00175/+.01368。GT-depth 会改变这些差值，提示 DA3 深度误差影响信号，但即使 GT-depth 下 occ_dir 仍不优于 undir/DA3-only 对照（SN DA3-only 更高；7S undir 更高），不能救活机制。
- **口径提醒**：AUC 可定义分母 7S 37/56、ScanNet 11/16（ScanNet 12 个 oracle pair 中 1 对全正确/全负导致 NA；全 16 对中另有 4 对全负，故总未定义 5 对）。`surface/free_safe` 分母含随候选位姿变化的 `front(T)`（不是完全固定 source 分母），且 `free_safe` 空支持返回 0 会高于有支持的负分；因此其数值（尤其 SN AUC .8778）不能作为新机制正面证据。不同评分头 GT−controls 原始差值量纲/支持不同，不能直接比较强弱。

### 2.3 纹理前提检验（full 7S 2629 / ScanNet 551；standard rank-residual partial Spearman）
| 数据集/指标 | 全局 AUC（texture→selected RR） | 全局 Spearman | 控制 scene+overlap 的标准 partial Spearman | 最低→最高五分位 selected RR | within-scene Spearman mean / AUC mean |
|---|---:|---:|---:|---:|---:|
| 7S grad_mean | .4158 | −.146 | **−.008** | .617→.410 | −.030 / .479 |
| 7S entropy（全图直方图熵，非局部纹理） | .4853 | −.026 | −.043 | .538→.514 | −.015 / .494 |
| SN grad_mean | .5018 | .003 | **+.045** | .781→.719 | +.062 / .551 |
| SN entropy | .5525 | .082 | −.040 | .609→.766 | −.053 / .476 |

- 7S 全局五分位方向看着像“高纹理→低 RR”，但控制 scene+overlap 后标准偏 Spearman 仅 −.008（SN +.045），within-scene Spearman −.030 / AUC .479；**当前纹理代理没有显示稳定的场景内负关联**。
- 不能进一步断言“全局关系完全由场景组成造成”，也不能用整体 pipeline selected RR 直接证明结构场某模块的因果失效；重复 source pair 需要聚类统计，overlap/运动/深度质量等混杂未完全控制。entropy 是全图灰度直方图熵，不是局部空间纹理；grad_mean 是简单梯度代理。
- 4000 raw query 槽位（20 prompts×200）**不能当实例数**；instance-rich premise 未测到，需后续有效实例多样性度量或离线标注。
- 诚实动机改写建议（评审提供）：*最初假设纹理和对象复杂度可能削弱结构场；现有诊断未支持“纹理越丰富结构场越不适用”的普遍关系，对象复杂度尚未有效测量。因此检验实例关系能否提供结构场外的几何约束或误差结构，而不预设其在高纹理/多实例场景必然有效。*

### 2.4 成本（pilot 工程记录，非端到端 FPS）
- SAM3：共 63 张唯一源图；1 张 smoke（load 35.6s, infer 1.34s）+ 62 张批量（66.5s，infer mean 0.86s/frame，20 prompts × 200 raw queries；raw SAM3 query 恒 4000/frame 非实例数）。 
- Probe 72 pairs（修正控制后）184.8s：field_build 2.06s；candidate eval 57.7s；GT controls 99.1s；GT-depth intervention 20.3s；控制/渲染是 pilot 特有重负载，不是方法推理预算。
- 之前 StructBank-MEV 归档完整 proposal 生成仍 12–79s/pair；本轮未测端到端 FPS。固定常数/prompt 表/核宽全部一次冻结未按结果调参。

## 3. 主要结论（对用户问题的当前回答，边界清楚）
1. **② 有向遮挡所有权在最小可证伪 pilot 中失败并判 ABANDON（NO-GO）**：有效候选选择证据：7S directed RR .2857 vs combined .5000（undir .3036、DA3-only .3214；AUC .5669 vs .8685；1 repair/13 regressions），SN .3750 vs .5625（undir .4375、DA3-only .3750；AUC .4063 vs .8972；0/3），固定融合无净收益，in-sample OLS residual 接近随机（仅说明未发现线性残差增量，不证明所有非线性信息不存在）。不把 7S AUC .5669 说成低于 chance；directed 略高于 shuffled 但不构成可靠选择增量。**该负面结果不检验所有实例关系机制**：M_s 最大值聚合主要保留对象性/边界，跨像素“同实例”关系未进入评分。
2. **用户动机中的“纹理多导致结构场失效”在当前 full 数据场景内检验不支持**：控制 scene+overlap 后标准偏 Spearman 仅 −.008（SN +.045），不能断言完全由场景组成驱动，也不能用整体 RR 证明结构场因果失效；实例多尚未有有效度量，未测。
3. **文献上新意边界很窄**：② 与 Rotter 2022（车辆掩码有向深度校准）、Calib-Anything、EdgeCalib/PAIRS-Calib、PHOSA 等高度相关；不能宣称首次“实例边界投影验证”。若继续，必须聚焦未被这些先例覆盖的组合与可证伪增量。
4. **下一步优先级（research-review thread `01a293e5-0c34-74b0-b789-9d1e176002c6`）：② ABANDON；整体实例场方向 PROCEED WITH CAUTION；优先 ⑥ → ④ → ①；native SAM3 semantic_seg/PCM 只作工具/表示审计**。⑥ 实例相关深度误差场在候选选择前有硬性前置条件：(i) 保存逐 query 低分辨率 soft membership（现有 M_s/B_s/Gx/Gy 无法恢复；检查 query 置换/复制/prompt重复/重叠 mask 重复计票）；(ii) 离线前提（source DA3 vs GT log-depth 残差）验证真实软分组解释空间距离/深度/法向之外的相关性，失败即停；(iii) 固定边际方差 `diag(C)=1`，`Σ_ρ=σ²[(1-ρ)I+ρC]`，ρ∈{0,1/2}，主变体预注册 ρ=1/2，Δℓ_corr=logp_{Σ1/2}(r)−logp_{σ²I}(r)，σ 固定不按数据集/GT 调；logdet 固定时对候选是常数不能防实例偏置吸收错误位姿；(iv) 对照含同边际方差对角模型、全局共同偏置、空间平滑分组、DA3 几何分组、像素行置换 P C P^T（不是 mask 列置换）；(v) **缺失观测/coverage 数学处理是候选实验前硬性 NO-GO 条件**（Δℓ_corr 可负，空支持设 0 仍可击败负分候选；须冻结统一缺失模型与空支持/删点压力测试，不能用 GT 调惩罚常数）。本轮不声称 ⑥ 可运行或已有正信号。
5. **默认保持冻结**：`config/d1d_default.yaml` 与 StructBank-MEV 未修改；本轮没有任何默认/权重/阈值变更。

## 4. 外部评审与协议记录
- Brainstorm thread `01a293c0-15fe-7ce3-b237-9d064f2bedb1`（建议 ②⑥④①、raw SAM3 要点）。
- Plan/code review thread `01a293ce-8c54-7060-b9c0-f6ea5f20e73b`：**ACCEPT WITH FIXES**（修复前 NO-GO；MAJOR 1–7 已全部修复：GT c2i 方向、缓存键碰撞、free_safe 符号、scene-macro/固定分母/RRE/RTE/bad_pose/bootstrap、said raw query、signed boundary same query/zero evidence/controls/support fixed denom/free synth cases、sampling 修订、within-scene texture、timing/flow 更新）。
- Novelty thread `01a293d5-ba28-7a23-a411-96fabce06191`：四项 **PROCEED WITH CAUTION**，补充 Rotter 2022/Calib-Anything/EdgeCalib/PHOSA/P2ORM/SAM-6D/FoundationPose/FreeZe/DepthCov 等对标链；要求不宣称首次，区分 masked verification 已有工作。
- 本文件与 `INSTANCE_FIELD_DISCOVERY_PLAN_20261220.md`、`IDEA_REPORT.md`、`EXPERIMENT_TRACKER.md`、`实验树.md` 同步；代码/结果输出在 `experiments/freereg_instancefield/`、`output/freereg_instancefield/`。


## 5. Research-review 结论与修订记录（thread `01a293e5-0c34-74b0-b789-9d1e176002c6`）
- **Verdict**：② 有向遮挡所有权 **ABANDON**；整体实例场方向 **PROCEED WITH CAUTION**；下一步优先 ⑥ 实例相关深度误差，其次 ④、①；native SAM3 semantic_seg/PCM 为工具核验。
- **Must-fix 错误**：控制变换 kind 检查 bug 已修复（显式 near_rot/near_tr/far_rot/far_tr；新增 control-transform 单测；已重跑 72 对更新 observability/GT-depth；候选评分/RR/AUC/融合结果不变）。AUC 分母和 NA 口径、surface/free_safe 分母含 front(T)、纹理 partial Spearman 标准定义与结论边界均已修正；不把 ② 负结果过度泛化（7S AUC .5669 非 chance；directed 略高于 shuffled 但无可靠选择增量；OLS residual 仅线性解释）。⑥ 的缺失观测数学处理是候选实验前硬性条件，当前 NO-GO；不声称 ⑥ 可运行。
