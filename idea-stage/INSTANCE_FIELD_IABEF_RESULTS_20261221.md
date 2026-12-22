# 实例场 IABEF 最小 Pilot 结果与判定（2026-12-21，协议 PICF-IABEF-20261221）

## 0. 研究动机与结论摘要
- 用户目标：放弃上一版⑥ ICEF 的复杂协方差/缺失观测故事，改回“实例场补结构场”的简单可证伪方向，并实验验证。
- 研究动机（评审复述）：**结构评分按可见样本累积证据，区域面积与位姿判别力未必一致；检验源侧实例面积再权能否在冻结几何与选择流程下，提供超过对象性权及空间伪权重的稳定增量。**
- 新方向：**IABEF（Instance-Area-Balanced Evidence Field）**。冻结 SAM3 raw `forward_grounding` 软 mask/confidence → 源粗网格有效软面积 `A_k` → `r_k=c_k m_k/(A_k+ε)` → 上包络 `b=max_k r_k` → `b̃=(b+δ)/(mean_valid(b)+δ)` → `w_inst=0.5*b̃+0.5`；只改变冻结 `normal_dot` 的源侧权重 `w_t_new=q_t·B[M·w_inst]`，原 dot/除法稳定项/空支持返回值不变；`w_inst≡1` 精确复现冻结 `normal_dot` 分数与选择。
- **最终判定：NO-GO（按预注册 kill criteria）**。主终点 `combined_replace_normal_dot_area` 在 7S 相对均匀权 ΔRR=0（CI[−.0536,+.0536]，rep/reg 1/1），相对空间伪分区 ΔRR=0（rep/reg 1/1）；ScanNet 相对均匀权 ΔRR=+.125（CI[0,+.3125]，rep/reg 2/0）但相对空间伪分区 ΔRR=0（rep/reg 1/1），不满足“两数据集均胜全部对照且 CI 下界>0”。固定源分母、单通道与无面积 objectness 也无一致增量。**默认 `config/d1d_default.yaml` / StructBank-MEV 未改，不将本方向加入默认；不做调参抢救。**
- 本轮未使用 GT 作为推理/选择输入；GT 只进入离线 evaluator/observability；无硬阈值分类门控；默认未改。

## 1. 实现、代码评审与协议
### 1.1 代码与图
- 目录：`experiments/freereg_instancefield/`
  - `sam3_area_weight.py`（`return-unicorrn` GPU0，冻结 SAM3 raw）：20 fixed prompts×200 raw queries=4000 slots/frame；raw logits 先插值到全图 `(H,W)` 再 sigmoid，然后按结构粗网格精确索引 `ys0=arange(0,H,4), xs0=arange(0,W,4)`（避免半格偏移）；`A_k=Σ_valid m_k`，`r_k=c_k*m_k/(A_k+EPS_AREA)`，`b_area=max_k r_k`，`b_noarea=max_k c_k m_k`；`@torch.inference_mode()`；无 Processor 过滤/NMS/阈值；保存 `query_areas/query_scores`；缓存键 `(dataset, resolved source_rgb)`+sha1，meta 校验 formula_version/stride/eps/source_da3/checkpoint/prompts/inference_mode。
  - `iabef_probe.py`（CPU `return-freereg`）：固定 72 对（7S canonical dev56 + ScanNet RULE PICF-P1-20261220 16 distinct scenes×1）；冻结 14 槽 bank（anchor+D4+SP）；复用冻结 `FixedSourceViewObjective`/`build_representation_inputs`；`w_inst≡1` 分数与最终选择精确复现冻结 `normal_dot`（强断言）；所有归档 raw/z/combined 与支持有限性检查；`combined_uniform_reconstructed` maxabs=0；主终点 `combined_replace_normal_dot_area`；输出 main/channel/paired diffs/stress/GT observability/timing。
  - `test_iabef_units.py`（5/5 PASS）：归一化公式与零场、uniform 多候选精确复现与选择一致、空源域零质量有限、非有限场拒绝、grid pseudo 数量/非退化/缺失 query 报错。
  - `test_sam3_area_units.py`（2/2 PASS）：全图插值后精确网格采样（ramp 0/4 坐标误差0）、inference_mode/grad 关闭、A+EPS 公式（A=EPS 时为 0.5 非 1.0）、重复 query max 幂等与 query 置换不变。
  - `test_iabef_mask_stress_units.py`（PASS）：软 mask 缩放/平移/嵌套/近零响应贯通聚合→权重→评分→选择，记录权重差/分数差/选择翻转/原分差，输出 `output/freereg_instancefield/iabef_mask_stress_units.json`。
- 流程图：`idea-stage/figures/instance_measure_field_flow.png`（`draw_instance_measure_flow.py`，按修复后 IABEF 重画）。

### 1.2 Codex 代码评审记录（gpt-6-astra max，Codex CLI fallback due MCP 端点不可用；proxy）
- 第一轮（session `01a2966b-d8ee-7a41-aea6-06f4fbb7abf2`）：**REJECT**，发现 1 CRITICAL+6 MAJOR+MINOR：mask 网格坐标错位、uniform 最终选择/有限性、空支持崩溃/M_src=0、面积公式/推理状态、几何伪分区退化、删除诊断不足、主终点/CI不完整、缓存/计时；已全部实现修复并重跑提取。
- 第二轮（session `01a29677-5c1e-74f2-88ed-e61f86b1b4a5`）：**ACCEPT WITH FIXES**；上一轮 CRITICAL/主要项 resolved；仍要求：(1) 面积匹配伪分区保留 4000 query 配对/面积/置信度，按 valid 面积+A+EPS，不缺 query 静默退化；(2) 计票压力补缩放/平移/嵌套/近零贯通评分与选择；(3) 归档 z/combined 有限性与组合重建断言；(4) invalid pose 处理、读端缓存校验、field load 计时位置。
- 第二轮修复已落实并验证：所有 4000 raw query 槽位均参与 pseudo 分区（n_placed=4000/帧；valid 面积相对误差中位 ~1.5%、P90 ~5%，valid 覆盖中位 ~99.9%）；soft-mask stress 单测输出；归档有限/重建断言通过；`paired_diff_dataset` 与 `channel_eval_dataset` 处理 invalid pose（RR=0/bad=1、RRE/RTE 仅有效、披露有效计数）；读端校验 checkpoint/prompts/inference_mode/postprocess_filter/raw_forward_grounding；field_load 计时移至数组解压后。因评审规程最多两轮且全部修复已有对应单测/smoke 验证，未再开第三轮。

### 1.3 冻结资产与协议
- 固定 72 对，scene-macro per-dataset；within-pair AUC per scene（NA 披露）；所有 pose-valid pair 的 RRE/RTE；bad_pose 保留失败对；paired repairs/regressions + scene bootstrap 95% CI；GT only offline。默认 `config/d1d_default.yaml` mtime/内容未改。

## 2. 结果（72 对，per dataset separately, scene-macro）
### 2.1 主表（selected RR/RRE/RTE/bad/AUC/top1）
**7Scenes (56 pairs, 7 scenes)：**

| 臂 | selected RR | RRE mean/med ° | RTE mean/med m | bad rate/total | AUC | top1/oracle | rep/reg vs combined | ΔRR vs combined [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| existing_combined | .5000 | 5.232/4.694 | .1735/.1420 | .7143/40 | .8685 | .7160 | 0/0 | 0 |
| existing_normal_dot | .4286 | 14.972/7.621 | .3063/.2124 | .7321/41 | .7831 | .6122 | 0/4 | −.0714 [−.1429,−.0179] |
| uniform (=frozen normal_dot) | .4286 | 14.972/7.621 | .3063/.2124 | .7321/41 | .7831 | .6122 | 0/4 | −.0714 [−.1429,−.0179] |
| normal_dot_area (single) | .4643 | 13.728/5.519 | .2853/.1714 | .7143/40 | .7630 | .6692 | 2/4 | −.0357 [−.1071,+.0536] |
| normal_dot_noarea | .4464 | 13.492/5.444 | .2847/.1735 | .7143/40 | .7612 | .6327 | 1/4 | −.0536 [−.1250,0] |
| normal_dot_pure | .4464 | 11.593/5.341 | .2777/.1768 | .7500/42 | .7544 | .6760 | 2/5 | −.0536 [−.1786,+.0536] |
| normal_dot_spatial | .4107 | 13.671/5.687 | .2927/.1732 | .7500/42 | .7847 | .5918 | 0/5 | −.0893 [−.1786,−.0179] |
| normal_dot_shuffle | .4643 | 13.533/5.395 | .2822/.1631 | .7143/40 | .7849 | .6539 | 1/3 | −.0357 [−.0893,+.0357] |
| normal_dot_grid | .4286 | 15.075/7.729 | .3083/.2134 | .7321/41 | .7738 | .6122 | 0/4 | −.0714 [−.1429,−.0179] |
| normal_dot_area_fixed | .4464 | 12.223/5.657 | .2886/.1730 | .6964/39 | .7875 | .6182 | 1/4 | −.0536 [−.1429,+.0357] |
| normal_dot_uniform_fixed | .4464 | 10.669/5.583 | .2743/.1673 | .6964/39 | .7765 | .6182 | 1/4 | −.0536 [−.1429,+.0357] |
| **combined_replace_normal_dot_area (primary)** | **.5000** | **5.267/4.549** | **.1790/.1569** | **.7143/40** | **.8792** | **.7160** | **1/1** | **0 [−.0536,+.0536]** |
| combined_replace_normal_dot_uniform | .5000 | 5.232/4.694 | .1735/.1420 | .7143/40 | .8685 | .7160 | 0/0 | 0 |
| combined_replace_normal_dot_noarea | .4286 | 5.250/4.876 | .1783/.1587 | .7679/43 | .8601 | .6037 | 0/4 | −.0714 [−.1250,−.0179] |
| combined_replace_normal_dot_spatial | .5000 | 5.092/4.550 | .1681/.1371 | .6786/38 | .8761 | .7160 | 0/0 | 0 |
| combined_replace_normal_dot_grid | .4821 | 5.138/4.651 | .1729/.1464 | .7143/40 | .8609 | .6684 | 0/1 | −.0179 [−.0536,0] |
| combined_replace_normal_dot_pure | .5000 | 5.250/4.691 | .1820/.1527 | .7143/40 | .8759 | .7160 | 1/1 | 0 [−.0536,+.0536] |

**ScanNet (16 pairs, 16 distinct scenes)：**

| 臂 | selected RR | RRE mean/med ° | RTE mean/med m | bad rate/total | AUC | top1/oracle | rep/reg vs combined | ΔRR vs combined [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| existing_combined | .5625 | 10.591/10.591 | .2131/.2131 | .5000/8 | .8972 | .7500 | 0/0 | 0 |
| existing_normal_dot | .7500 | 2.916/2.916 | .1177/.1177 | .5000/8 | .9442 | 1.0000 | 3/0 | +.1875 [0,+.375] |
| uniform (=frozen normal_dot) | .7500 | 2.916/2.916 | .1177/.1177 | .5000/8 | .9442 | 1.0000 | 3/0 | +.1875 [0,+.375] |
| normal_dot_area (single) | .7500 | 3.019/3.019 | .1171/.1171 | .5000/8 | .8129 | 1.0000 | 3/0 | +.1875 [0,+.375] |
| normal_dot_noarea | .7500 | 3.013/3.013 | .1131/.1131 | .4375/7 | .9320 | 1.0000 | 3/0 | +.1875 [0,+.375] |
| normal_dot_pure | .6875 | 3.163/3.163 | .1114/.1114 | .5000/8 | .6605 | .9167 | 2/0 | +.1250 [0,+.3125] |
| normal_dot_spatial | .7500 | 2.798/2.798 | .1097/.1097 | .3750/6 | .9245 | 1.0000 | 3/0 | +.1875 [0,+.375] |
| normal_dot_shuffle | .6875 | 2.831/2.831 | .1021/.1021 | .4375/7 | .9399 | .9167 | 2/0 | +.1250 [0,+.3125] |
| normal_dot_grid | .7500 | 2.832/2.832 | .1110/.1110 | .4375/7 | .9329 | 1.0000 | 3/0 | +.1875 [0,+.375] |
| normal_dot_area_fixed | .3125 | 12.161/12.161 | .3143/.3143 | .7500/12 | .5083 | .4167 | 0/4 | −.2500 [−.5000,−.0625] |
| normal_dot_uniform_fixed | .3125 | 17.660/17.660 | .4326/.4326 | .6875/11 | .6185 | .4167 | 0/4 | −.2500 [−.5000,−.0625] |
| **combined_replace_normal_dot_area (primary)** | **.6875** | **3.012/3.012** | **.1083/.1083** | **.4375/7** | **.8568** | **.9167** | **2/0** | **+.1250 [0,+.3125]** |
| combined_replace_normal_dot_uniform | .5625 | 10.591/10.591 | .2131/.2131 | .5000/8 | .8972 | .7500 | 0/0 | 0 |
| combined_replace_normal_dot_noarea | .6250 | 10.462/10.462 | .2077/.2077 | .4375/7 | .9001 | .8333 | 1/0 | +.0625 [0,+.1875] |
| combined_replace_normal_dot_spatial | .6875 | 10.345/10.345 | .2034/.2034 | .3750/6 | .9308 | .9167 | 2/0 | +.1250 [0,+.3125] |
| combined_replace_normal_dot_grid | .6250 | 10.407/10.407 | .2041/.2041 | .3750/6 | .9098 | .8333 | 1/0 | +.0625 [0,+.1875] |
| combined_replace_normal_dot_pure | .6250 | 10.428/10.428 | .2035/.2035 | .4375/7 | .7902 | .8333 | 1/0 | +.0625 [0,+.1875] |

### 2.2 配对差异（scene bootstrap 95% CI；A−B：RR 正=好；RRE/RTE/bad 负=好）
**7Scenes：**
- primary vs uniform：RR 0.0000 [−.0536,+.0536]；RRE +.035 [−.056,+.132]（变差方向不显）；RTE +.0056 [−.0029,+.0154]；bad 0 [−.0536,+.0536]；直接 rep/reg 1/1。
- primary vs spatial：RR 0.0000 [−.0536,+.0536]；RRE +.175 [+.097,+.242]（面积版 RRE 显著更差）；RTE +.0109 [−.0007,+.0223]；bad +.0357 [−.0357,+.125]；直接 rep/reg 1/1。
- primary vs noarea：RR +.0714 [+.0179,+.1429]；RRE +.016 [−.103,+.128]；RTE +.0007 [−.0088,+.0125]；bad −.0536 [−.1071,−.0179]（注意 noarea 是更弱的组合臂，不是主对照胜出）。
- primary vs existing_combined：RR 0 [+/−.0536]；RRE +.035 [−.056,+.132]；bad 0。
- single area vs uniform：RR +.0357 [−.0357,+.0897]；RRE −1.244 [−4.044,+.422]；RTE −.021 [−.058,+.010]；bad −.0179 [−.0536,0]。
- area_fixed vs uniform_fixed：RR 0 [0,0]；RRE +1.554 [−.408,3.703]；RTE +.0142 [−.0113,+.0478]；bad 0。
**ScanNet：**
- primary vs uniform：RR +.1250 [0,+.3125]；RRE −7.579 [−22.47,0]；RTE −.1048 [−.305,+.0012]；bad −.0625 [−.1875,0]；直接 rep/reg 2/0。
- primary vs spatial：RR 0 [−.1875,+.1875]；RRE −7.333 [−22.21,+.211]；RTE −.0951 [−.297,+.0095]；bad +.0625 [0,+.1875]（空间对照反而更好）；直接 rep/reg 1/1。
- primary vs noarea：RR +.0625 [0,+.1875]；RRE −7.450 [−22.26,0]；bad 0；rep/reg 1/0。
- primary vs existing_combined：RR +.1250 [0,+.3125]；RRE −7.579 [−22.47,0]；bad −.0625 [−.1875,0]；rep/reg 2/0。
- single area vs uniform：RR 0 [0,0]；RRE +.103 [−.309,+.691]；bad 0。
- area_fixed vs uniform_fixed：RR 0 [−.1875,+.1875]；RRE −5.498 [−16.19,+.227]；bad +.0625 [−.125,+.25]。
- 所有数据集均 valid pose candidates = 56/56 与 16/16（无 invalid pose 影响当前结果）。

### 2.3 删点/空支持压力（72 对汇总；offline only）
- `rand` 25% 随机删点：area 动态分母选择翻转 10/72、固定分母翻转 5/72；uniform 10/72、4/72；support ratio mean .749/.748；combined 替换翻转 6/72。
- `lowdot` 删除 mean-dot 最低 25%：area 34/72（固定 34/72）；uniform 24/72（固定 30/72）；support ratio .769/.789；combined 翻转 20/72。**隐藏负响应确实可显著改变选择**（与评审 MAJOR-1 一致，不能声称删点不升分）。
- `block` 连续块 25% 删除：area 23/72（固定 30/72）；uniform 25/72（固定 23/72）；support ratio .696；combined 翻转 14/72。
- `empty` 全删：area 67/72（固定 68/72）；uniform 67/72（固定 66/72）；combined 翻转 45/72；所有分数归零/有限。
- soft-mask 合成压力（缩放/平移/嵌套/近零）记录在 `output/freereg_instancefield/iabef_mask_stress_units.json`：缩放半幅权重差 maxabs ~4.8e-8、无翻转；平移一格权 maxabs 2.48、分数 maxabs .0603、选择翻转 True（原 margin .00175）；嵌套小高置信 mask 权 maxabs 1.95、分数 maxabs .0948、无翻转；近零响应权 maxabs .365、分数 maxabs .0044、无翻转。
- 结论：面积权重与小噪声/嵌套/删点敏感，且 fixed-denom 没有显示面积再权一致增益；不能把动态分母收益当作面积平衡机制证据。

### 2.4 GT observability（GT 仅 offline；near/far 控制差均值；全部 frac=1.0）
- 7S near/far：uniform .1034/.2477；area .1130/.2555；noarea .1014/.2448；spatial .1087/.2596；grid .1059/.2533；area_fixed 4e-6/1.1e-5 vs uniform_fixed 3e-6/8e-6。
- ScanNet near/far：uniform .0965/.2825；area .1037/.2774；noarea .0946/.2794；spatial .1075/.2940；grid .0993/.2898。
- 面积版 GT−控制差未在两数据集一致优于 uniform/noarea/spatial（7S 略高、ScanNet 近高远低；frac 全 1.0 无区分）；不构成正面机制证据。

### 2.5 网格伪分区/计票压力与验证
- 每帧 4000 raw query 配对全部进入 pseudo 分区（n_placed=4000/帧）；valid 域面积相对误差中位 ~1.5%、P90 ~5%，valid 覆盖中位 ~99.9%；缺失 query 缓存显式报错，无静默 uniform fallback。
- 所有 pair：`uniform_z_diff max=0`、`uniform_selection_equal=True`、`comb_recon_maxabs=0`、归档 raw normal_dot/z/combined 有限性检查通过。失效候选当前 0。

## 3. 成本（pilot 工程记录，非优化端到端默认 FPS）
- SAM3 提取：63 唯一源帧，总 wall **52.4s**（模型加载 7.94s 一次，inference 均 0.68s/frame；每帧 4000 raw queries；GPU0 空闲时运行）。
- Probe：72 对总 **157.43s**；field_load 0.16s、build_rep 61.54s、eval 54.86s（含所有变体/压力）、controls 36.17s；非 controls 主流程 121.26s=1.684s/pair。
- 粗端到端估算（未优化，含 SAM3 提取按 63 帧均摊 + non-control probe）：(52.4+121.26)/72=2.41s/pair ≈ **0.41 pair/s**；若把 controls+stress 全算入 (52.4+157.43)/72=2.92s/pair ≈ **0.34 pair/s**。未含其它 proposal 生成时延，不谎称与默认 FPS 同口径；缓存/未缓存单列见 JSON meta。
- 默认 `config/d1d_default.yaml` 未改；无新默认配置。

## 4. 预注册判定（按修订文档 §4.2）
- GO 需求：两数据集 primary selected RR Δ>0 且胜均匀/无面积/空间/几何伪分区/固定源分母全部对照，各自 scene bootstrap 95% CI 下界>0。
- 实际：**7S ΔRR vs uniform=0、vs spatial=0；ScanNet ΔRR vs spatial=0（vs uniform +.125 CI下界=0，未>0）；fixed-denom RR差=0；单通道无一致增量；无面积 objectness 7S 更差；RRE/RTE/bad 无稳定改善**。
- **结论：NO-GO（机制不成立；不调参、不换样本、不改默认、不宣称 IABEF 有效/首创）。** 该负结果只否证本 IABEF 权重场/冻结 normal_dot 替换机制，不证明所有实例场机制不可能；但当前无正证据支持继续此方向默认化。

## 5. Artifacts
- 代码：`experiments/freereg_instancefield/{sam3_area_weight,iabef_probe,test_iabef_units,test_sam3_area_units,test_iabef_mask_stress_units}.py`
- 缓存/结果：`output/freereg_instancefield/area_fields/`（63 帧 v2）、`iabef_results.json`、`iabef_results.log`、`iabef_mask_stress_units.json`、`area_extract_v2.log`、`iabef_smoke3.*`
- 文档：`idea-stage/INSTANCE_FIELD_DIRECTION_REVISION_20261221.md`、`idea-stage/INSTANCE_FIELD_IABEF_RESULTS_20261221.md`、`idea-stage/docs/research_contract.md`、`idea-stage/figures/instance_measure_field_flow.png`、`refine-logs/{FINAL_PROPOSAL,EXPERIMENT_PLAN,EXPERIMENT_TRACKER,EXPERIMENT_RESULTS}.md`、`实验树.md`、`MANIFEST.md`
- 评审：`output/instance_field_rethink/iabef_code_review_codex.md`（round1 REJECT）、`iabef_code_review_round2_codex.md`（round2 ACCEPT WITH FIXES），以及对应 log/prompt。
