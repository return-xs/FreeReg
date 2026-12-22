# SwapView-TF 连续判别信号固定样本验证结果（2026-12-19，评审修订版）

## 0. 用户要求与结论

**用户要求**：不要求双侧都用上，只要存在连续判别信号就是好事；不要引入各种阈值，保持连续变化；补充思路：这些失败 pair 缺少足够明显平面供 D4 贴合，容易丢失锚点。

**本轮做**：只保留**源视角交换**的连续结构一致性分数（去均值软 Dice、σ=2 coarse cells、无阈值、无训练、无 GT 推理、无 FreeReg 分支/缓存、无 RoMa），在预注册固定 56 对诊断样本上检验 `GT vs saved TF_GLOBAL` 排序；并做连续平面锚点代理的探索性关联分析。预注册：`idea-stage/SWAPVIEW_VALIDATION_PLAN_20261219.md`。

**核心结论（官方环境 `return-freereg`）**：
1. **源向连续分数有可复现判别信号**：56 对中 `S_source(GT) > S_source(ours)` 为 **40/56（71.4%）**，平均差 **+0.0498**，中位 +0.0225；双侧精确二项 p=`0.00184`，Wilcoxon 符号秩 p=`8.4e-5`；7 个 scene 的宏平均分差全为正，scene 整体交换置换检验（2^7 全枚举）分差双侧 p=`0.0156`、胜率单侧 p=`0.0469`（这些是评审补充敏感性分析，不冒充预注册主检验）。
2. 源向在 σ=0/1/2/4 上 mean gap 均为正（+0.037/+0.049/+0.050/+0.040），σ=0/1/2 的胜率 43/41/40 out of 56，σ=4 为 35/56 (二项 p=.081)；**四个 σ 不能证明数学连续性**；只能说在预注册 σ=2 及邻近设置上连续分数有稳定正分差，不依赖阈值跳变。
3. 对照（官方 env，σ=2）：source 40/56 mean +.0498；source shuffle 28/56 mean +.0003；source support-preserving shuffle 38/56 mean +.0089；source shift 38/56 mean +.0221；target 32/56 mean +.0123；sym 36/56 mean +.0311；target support/ shuffle/sps 约 29/56 mean≈0。**source 连续分差显著高于所有对照**（paired Wilcoxon diff p 1e-4–.002）；胜率高于 shuffle（McNemar p=.0118），但与 shift/support-preserving shuffle 的胜率差未达显著（McNemar p=.80/.75）。因此准确表述：**源向连续分差信号支持继续，但不能宣称胜率显著优于全部对照/全面优越**。
4. **在 D4 当前失败对上信号最大**：ours RR=0（n=37）source win **28/37 (75.7%)**，mean gap **+0.0758**；RR=1（n=19）win 12/19 (63.2%)，mean gap **-0.0007**（中位 +.0044）。source gap 与误差连续相关：RRE Spearman `.335` (p=.0115)、RTE `.535` (p=2.1e-5)、RMSE `.504` (p=7.6e-5)。
5. **每 scene 一致性**（source σ=2）：fire 8/8、stairs 7/8、chess 7/8、office 6/8、pumpkin 5/8、redkitchen 4/8、heads 3/8；7 个 scene 宏平均分差均为正，whole-scene 置换 p 分差 .0156；**不是全场景胜率一致**（heads/redkitchen 弱）。
6. **平面锚点弱**：连续 plane-mixture 探索性代理上（官方 env；cache 与 raw 渲染两版）目标侧最大平面后验质量 `pi_max` 在 RR0 低于 RR1（cache 中位 .402 vs .501；**低 pi_max 预测失败 AUC .633**；raw 渲染 .418 vs .436，AUC .624）；目标责任熵 `resp_entropy_mean` 失败组更高（cache .171 vs .128，高熵预测失败 AUC .616；raw .212 vs .094，AUC .663）。方向与“缺明显平面锚点→易失败”一致，但数值对渲染/缓存处理和样本敏感，代理不是平面面积/连通性或因果证据；`pi_max` 与 source gap 无单调关联（rho≈-.03 至 -.14, p>.30），**不能据此证明机制独立**。

**Verdict（结果评审 thread `01a28bf4-16f8-7683-b74d-530b046e4783` 修正后）**：有条件 Go/继续冻结验证；主信号是源向连续分差，不是完整方法确认；下一步进入无 GT 生成真实候选排序验证并锁定环境，修复稀疏输入边界 bug。

## 1. 固定样本与统计口径（评审后修订）

- 预注册抽样：从 7Scenes 2629 manifest 排除 named6 + DUALPOSE p2b/p3/p4/p5 的 34 个 pair_id 及其 source 图像（**按唯一 image_file 实际为 31 张 source / 33 个 target**；之前写的 62 是 image_file 与绝对 source_depth_gt 两套路径重复统计，已更正）；每 scene 剩余按 `md5(pair_id)` 升序取前 8：**7 scenes × 8 = 56 对**（`independent_pairs.json`）。
- **不是 56 个独立观测**：样本内仅 47 张唯一 source（8 张重复涉及 17 对）、53 个唯一 target（3 个重复涉及 6 对）；与所列开发集共享 source 0，但共享 target 7 个（7 对）；按评审帧号核验还有 6 个跨 source/target 角色复用帧、1 张验证 source 曾为开发 target。准确称：**相对所列开发 pair/source 排除后的固定诊断样本，仍有同场景/帧复用**；统计以 scene 为相关块报告敏感性。
- 预注册主检验：σ=2 源向 centered Dice 的 GT>ours 胜率与分差。评审指出 Wilcoxon 不是胜率检验，因此并列报告：精确二项检验（假设 pair 独立，仅参考）、Wilcoxon（分差秩）、scene 整体交换 2^7 全枚举（分差双侧 / 胜率单侧）；不事后挑单侧。
- **环境锁**：官方 `return-freereg`（Python 3.8.5, NumPy 1.23.1, SciPy 1.9.1, OpenCV 4.3.0）为主结果；默认 base（Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, OpenCV 4.12）复算 σ=2 为 41/56, mean +0.0505，定性一致但逐候选分数最大可差 .0759；**后续应固定官方环境**，当前两环境均保存（`independent_scores_return_freereg.json` 主，`independent_scores.json` 参考）。

## 2. 主结果（官方 env，σ=2，仅源向，56 对）

| 指标 | 值 |
|---|---:|
| wins (GT>ours) | **40/56 (0.714)** |
| mean gap (GT−ours) | **+0.04984** |
| median gap | +0.02254 |
| 二项检验双侧 p（独立假设参考） | 0.00184 |
| 配对 Wilcoxon p（分差） | 8.43e-5 |
| scene 宏平均胜率 / 宏平均分差 | 0.714 / +0.0498 |
| scene 整体交换置换 p 分差（双侧） | 0.0156 |
| scene 置换 p 胜率（单侧） | 0.0469 |

连续 σ 敏感性（source，官方 env）：
| σ | wins/56 | mean gap | 二项双侧 p | Wilcoxon p |
|---|---:|---:|---:|---:|
| 0 | 43 (.768) | +.0371 | 7.3e-5 | 1.85e-5 |
| 1 | 41 (.732) | +.0492 | 6.9e-4 | 2.76e-5 |
| **2（主）** | **40 (.714)** | **+.0498** | **.00184** | **8.4e-5** |
| 4 | 35 (.625) | +.0402 | .0814 | .00205 |

注：σ=4 胜率二项 p>.05，但分差 Wilcoxon p=.002；四个离散 σ 不能证明严格数学连续性；只说明预注册 σ=2 及邻近 σ 连续分差为正。D3 仍含逐候选 ECDF 秩/中位数尺度，**不能宣称整个流程对位姿严格连续**；可说“新增主分数为实值连续、无任务阈值分类”。

## 3. 对照（官方 env σ=2；source 与 target 分开，修正原混平均问题）

| 评分/对照 | wins/56 | mean gap | 二项双侧 p | 备注 |
|---|---:|---:|---:|---|
| **source（主）** | **40** | **+.0498** | **.00184** | 预注册主评分 |
| source_shuffle（平滑后整图置乱） | 28 | +.0003 | 1.0 | 原形/置乱破空间 |
| **source_support_preserving_shuffle** | 38 | **+.0089** | .0104 | 保留交换图支持形状与直方图，只扰支持内值 |
| source_shift（29/34px 非循环平移） | 38 | +.0221 | .0104 | 宽结构/软容忍使平移仍保留部分分差 |
| source_support | 0/56 | 0 | — | 源有效支持恒 1，全平局；不能靠 source support 排除“源支持形状”（源图密集） |
| target（仅目标向） | 32 | +.0123 | .350 | 不稳定 |
| sym（双向均值） | 36 | +.0311 | .044 | 不优于源向 |
| target_support | 29 | +.0007 | .894 | 目标支持图 |
| target_shuffle | 29 | +.0002 | .894 | |
| target_support_preserving_shuffle | 29 | -.0034 | .894 | |
| 原 mixed support/shuffle/shift | 29/32/35 | +.0003/+.0002/+.0134 | — | 实际混了 target；已由上式分开替代 |

源向 vs 对照的成对差异（官方 env，σ=2）：
- source − source_shuffle：mean Δ+.0496，Wilcoxon p=6.87e-5；胜率差 McNemar p=.0118。
- source − source_support_preserving_shuffle：mean Δ+.0409，Wilcoxon p=6.4e-5；胜率差 McNemar p=.754（source 40 vs 38，未显著）。
- source − source_shift：mean Δ+.0278，Wilcoxon p=1.9e-4；胜率差 McNemar p=.804。
- source − target：mean Δ+.0375，Wilcoxon p=.0020；McNemar p=.115。
- source − sym：mean Δ+.0188，Wilcoxon p=.0020；McNemar p=.344。

准确表述：**源向连续分差显著大于所有已测对照；但胜率只显著高于 shuffle，未显著高于支持保持置乱/平移；不能宣称全面优越，也不能用未显著证明对照等效/无信息。**

## 4. 与当前 D4 误差的关系（σ=2 source，官方 env）

| 分层/RR | n | wins | mean gap | median gap |
|---|---:|---:|---:|---:|
| ours RR=0 | 37 | **28 (75.7%)** | **+0.0758** | +0.0494 |
| ours RR=1 | 19 | 12 (63.2%) | -0.0007 | +0.0044 |

连续相关：Spearman gap vs RRE `.335` (p=.0115)、vs RTE `.535` (p=2.1e-5)、vs RMSE `.504` (p=7.6e-5)。信号在 D4 失败样本上差值大、成功样本上接近 0（已经接近解），与“失败 pair 失去锚点后由同视角结构一致性出现判别”方向一致，但不等于推理时可用排序/优化能力。

每 scene（σ=2 source）：fire 8/8 (gap +.108)、stairs 7/8 (+.129)、chess 7/8 (+.024)、office 6/8 (+.014)、pumpkin 5/8 (+.021)、redkitchen 4/8 (+.049)、heads 3/8 (+.003)；所有 scene mean gap 为正，但 heads/redkitchen 胜率不稳定。

## 5. 平面锚点探索性分析（非预注册新增，需撤回过度表述）

在 56 样本上对 source DA3 与 target 深度做 D1–D3 plane mixture 连续统计（stride4；官方 env；`anchor_plane_stats.py`、`anchor_plane_stats_raw.py`；cache 读取已有 tgt depth 含填洞，raw 由目标云 z-buffer 无填洞重渲染；**原始渲染有效支持约 36% 像素，而 cache 满图，二者不能混称**）：

| target 代理 | RR0 中位 | RR1 中位 | 低值/高值 predicts failure AUC | 与 source gap Spearman |
|---|---:|---:|---:|---:|
| cache `pi_max` | .402 | .501 | 低 pi_max 失败 AUC **.633** | -.030 (p=.83) |
| cache `resp_entropy_mean` | .171 | .128 | 高熵失败 AUC **.616** | -.059 (p=.66) |
| raw `pi_max` | .418 | .436 | 低值失败 AUC **.624** | -.139 (p=.31) |
| raw `resp_entropy_mean` | .212 | .094 | 高值失败 AUC **.663** | -.120 (p=.38) |
| source cache `pi_max` | .413 | .436 | ~.55 | -.126 (p=.35) |
| target K 中位 | 5 | 5 | ~.5 | — |

解读边界（按评审）：
- 方向与用户“缺少足够明显平面→锚点易丢”直觉一致：目标侧最大平面后验质量和责任熵在 D4 失败组呈现较弱锚点特征；但 `pi_max` 是最多 3500 拟合点上的混合权重，不是平面面积/连通性/可靠锚点面积；`pi_entropy` 受 K 影响；填洞 cache vs raw 渲染变化会改变 AUC（.633→.624；熵 .616→.663）；**只能作为探索性连续线索，不能当因果或机制证明**。
- 撤回“rho=.071,p=.60 说明信号不来自平面”说法；正确是“未检出该 proxy 与 gap 的单调关联”，不能以不显著证明独立。
- 先前 local roughness（target `tr_med` vs gap Spearman +.402）含 scene 混杂；去除 scene 后相关减弱（评审约 +.239），仅参考。

## 6. 评审修正清单与代码状态

- 结果评审 thread `01a28bf4-16f8-7683-b74d-530b046e4783`：
  1. 样本不是独立56观测，修正统计口径（47 source/53 target/7 shared target/6跨角色帧；excluded unique source 31）。
  2. 区分胜率二项检验 vs Wilcoxon 分差 vs scene-level permutation；σ=4 胜率 p=.081，不能同强度宣称。
  3. 对照分开 source/target，原 support/shuffle/shift 是双向平均且 source support 恒 1；新增 source-specific 与 support-preserving shuffle（多 seed），保留其不足：source 胜率未显著优于 shift/sps，只连续分差显著。
  4. 平面代理为探索性，AUC 写失败方向，不说过度；raw/cache 差异披露。
  5. 环境差异发现：官方 `return-freereg` vs base 结果不同（40 vs 41 胜，逐候选最大差 .0759），已分别保存并固定官方环境。
  6. 稀疏输入边界 bug 已由评审指出但未修（4 有效 coarse 点会触发 D3/plane_mixture 形状错误；56 对未触发），进入更广候选搜索前必须修复。
  7. D3 逐候选秩归一化，不能宣称整个流程位姿严格连续/无候选依赖归一化；只能说新增主分数实值连续、无阈值分类。
- 相机链 P0（7S K585 vs RGB525/外参）仍未闭合；12.5s 是缓存输入并行诊断耗时，不是端到端 FPS/训练。
- 源向信号用 GT 作为诊断位姿输入计算；不是方法用 GT 推理；方法应用需在无 GT 候选池上验证。

## 7. 下一步

1. **保留 source-only 连续分差信号**；不把 target/sym 纳入主评分；不调 σ/权重/阈值。预注册结论：固定样本/坐标约定下，源向交换有可复现连续分差，值得继续，但未达“独立泛化/全部对照优越/机制证明”。
2. 进入**无 GT 的真实候选排序验证**：在候选生成能覆盖正确盆地的样本/提案机制上（固定预算、保留原始 target ID、连续加权源向 2D–3D 关联），GT 仅离线评测；同时记录完整候选分差与 W/L。
3. 修复稀疏点 D3/plane_mixture 边界 bug；锁定环境；按 scene/source 聚类做不确定性（层次/二项混合），补固定多 seed 空间对照。
4. 平面锚点弱仅作为失败机制假设继续验证：需直接平面面积覆盖/连通/法向多样性与共同可见结构控制，跨 dataset/全量后再谈；不先跑全量也可以继续信号研究，但形成论文机制结论前需扩样。

**产物**：
- 样本：`output/freereg_swapview/independent_pairs.json`
- 主结果：`independent_scores_return_freereg.json`（官方 env）、`independent_scores.json`（base env 参考）
- 统计：`independent_validation_summary.json`、`independent_validation_summary.log`
- 平面：`anchor_plane_stats_return.json`、`anchor_plane_stats_raw.json`
- 代码：`experiments/freereg_swapview/validate_swapview_independent.py`、`analyze_swapview_validation.py`、`anchor_plane_stats.py`、`anchor_plane_stats_raw.py`
- 评审：设计 `01a289aa-e957-7233-90e0-d03b1d3f6ea6`；结果 `01a289bc-7211-7c63-852a-cde5b202920a`；本轮验证 `01a28bf4-16f8-7683-b74d-530b046e4783`（gpt-6-astra max 只读复核）
