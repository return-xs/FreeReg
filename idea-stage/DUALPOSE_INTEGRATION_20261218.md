# DUALPOSE 当前流程全面审视、接入位置分析与 P4 集成 pilot（2026-12-18）

> 状态：调研/方案 + 诊断 pilot；不训练、无 GT/标注/ROI 推理、无硬阈值分类、不使用 FreeReg 分支/特征/缓存；GT 仅离线评测；默认方法未改。
> 前序：`DUALPOSE_RESEARCH_PLAN_20261218.md`、`DUALPOSE_P1P2_RESULTS_20261218.md`、`DUALPOSE_P3_EDGE_ROMA_20261218.md`。
> 本轮正式 Codex gpt-6-astra(max) 评审 thread `01a28916-7fe3-75b3-b1e8-314a59107951`：**整体方向 PROCEED WITH CAUTION；当前实验契约修复后再进 90 对；放弃“外部候选直接交给现有结构 refine 覆盖再由原 D5 单独裁决”的接法，但不能据此否定联合软对应目标或 Stage2 接入。**

## 0. 研究动机（本轮指令）

用户确认继续深入“边缘图跨侧对应”方向：**既可以增补候选位姿，也可以给额外对应**；要求全面审视当前推理流程，找到合理、合适的接入位置。已知：
- D4/D5 结构目标中两侧独立边缘权重相乘；同一重叠结构在源（DA3 depth）与 target（cloud 渲染 + fill-conf）的边缘权重不对称，真正对应会被低权重一侧压低。
- 两侧 D1–D3 边缘深度图可被冻结 RoMa 读出跨侧对应：P3 pilot 在固定 20 对上 RR 9/20=.45，与 RGB↔depth 分支 P2b 的 12/20=.60 互补（B/E 成功集交集 6、B-only 6、E-only 3；oracle union 15/20）。
- 增加候选后，**候选精修与最终选择**成为瓶颈；不能默认把新位姿塞进现有 D4/D5 排名或结构 refine 就有效。本轮全面审计流程、用 P4 实测关键接法，并给出修正后的接入方案。

## 1. 当前流程全面审计（代码实际行为）

### 1.1 结构缓存（推理输入准备）
- 源侧：`build_7scenes_structural_cache.py` → `continuous_global.build_structural_cloud(Ds,Ks,stride=4,maxpts=2500,seed=1)`：`D1 local_features`（法向/切平面残差/法向变化/log·inv depth/3D X）→ `D2 plane_mixture`（BIC 选 K，Student-t 平面似然+法向连续性）→ `D3 continuous_edge_field`（4 通道 tie-aware 秩×幅度、4 邻域平均）→ `edge_score`；`wP=edge/max`；产出 `P,NP,wP,tr`。
- 目标侧默认：`build_rendered_target_cache.py` → `target_rendered_field.build_rendered_target_field`：`visible_support` z-buffer 支持、`projected_spacing_px`、splat radius 2px + nearest-fill 得 `D_t`；对 `D_t` 做同一套 D1-D3；权重再乘连续 fill-confidence `conf_floor +(1-conf_floor) exp(-0.5(dist_pre_splat/(3.5*s_px))²)`；产出 `Q,NQ,wQ,tr`（`structural_cache/tgt_conf_adap_v2`）。
- **注意**：源/目标边缘权重不在同一物理标定尺度；但不应把整个 D4/D5 简单概括为 `wP² wQ²`：`obj_sel` 使用平方权重 `w_exp=2,w_floor=0`；默认 `obj_search`（以及 P4 使用的 `refine_icp` 的那份 `obj_search`）使用 `(0.3+0.7 wP)(0.3+0.7 wQ)`；D5 组合 `sel+0.05*search`。边缘权重不对称是合理机制假设，但尚不能直接作为所有阶段失败的已证因果解释。
- **注意**：P3 的 E 分支用同一套 D1-D3 **算子**，但从 DA3/渲染深度重新计算 stride=2 边缘图；它不是在直接读取 A 的 stride=4 最终结构场/`wQ` 图。

### 1.2 当前默认推理：`run_7scenes_thresholdfree.py` → `continuous_global.solve_continuous`
1. **Stage 1 全局搜索**：`seed_init=True` 构造 DE 初始种群（随机旋转/平移 + 近零样本）；`seeds=(0,1)`, `sigmas=(0.20,0.12)`；DE 目标为 `obj_search`（`n_eval=350,w_exp=1,w_floor=.3`）负分。每个 DE 解生成：
   - raw 候选（`T=R,t`，可选 7D scale，默认 `search_scale=False`）；
   - `obj_search.refine_icp(x, iters=25, allow_scale=False)` 候选（注意：该函数用各向异性残差/法向构建权再做各向同性加权 Umeyama，评分对抽样子集、refine 用全结构点，**不保证对当前 `score` 单调上升**）；
   - 恒等姿态候选。
   `cands` list 按 `obj_sel` 分数排序。
2. **Stage 2**：取 `obj_sel` top `stage2_top=4`，保留候选旋转，在**完整** `[-trans_bound,trans_bound]^3` 内重新做 translation DE（`stage2_maxiter=25,popsize=10`，初值不是输入平移；seed 依排名 `ci`）；结果加入 `final`。不是围绕输入平移的局部精修。当前 `solve_continuous` 没有 `extra_poses` 参数。
3. **D5 最终排序**：对 `final + cands` 用 `sel+0.05*search` 排序；`uniq = scored[:n_cand_top]` **没有去重，也不保证 20 个**（默认 2 seed×2 sigma 产生 13 个候选）；返回 `(score,T)` 无 provenance/父子关系；`run_7scenes_thresholdfree.py` 仅保存 `best_T`、`score`、`time_s`，丢弃 `uniq`，不输出对应。
4. **评测**：`eval_agreement_v2.py` 对保存的 `T_ours`（image→cloud）取逆得 cloud→image，在目标点云上算 RR/RRE/RTE/bad_pose。

### 1.3 关键瓶颈
- 候选来源单一（DE + 现有 refine + Stage2 translation），RoMa/edge 对应完全不进入默认流程。
- 前轮诊断：raw-only 中 696/712（97.8%）最终错姿 composite>精确 GT；结构评分常偏好错姿。
- 现有 `refine_icp` 对外部 RoMa 正确候选大量破坏（P4：B 12→3、E 9→3）；且机制可能是目标-更新不一致，非已证纯极值吸引。
- 候选增多后选择层缺失：D5 分数、分支自身 match loss、简单交叉/平均 evidence 均未在 20 对上超过 B（见 §3）。
- 结构目标无对应软证据接口：`ContinuousObjective` 没有接收 2D–3D 对应的似然项/初始化/验证接口。

## 2. 候选/对应接入位置评估（评审后修订）

| 接入点 | 能做什么 | 改造/接口 | 证据与风险 | 评审后评级 |
|---|---|---|---|---|
| **H0 结构缓存/D1-D3 场** | 权重跨侧对称化/product→max 等 | 改 `continuous_global.py` 或缓存 | 前轮 TF_MIX/TF_ANCHOR/目标场重设计失败；重复调结构核风险 | 非首选；仅作未来独立假设 |
| **H1 Stage1 DE 种子注入** | 外部位姿作 DE 初始种子/直接进 cands | 需加 `extra_poses`；现无 | 外部候选若再由旧 D4/D5 裁决会被压掉；改变 DE 种群/预算/随机轨迹需明确；仅加初始化优化旧目标优先级较低 | 可作候选来源之一，非核心收益路径 |
| **H2 现有结构 refine_icp/Stage2** | 从外部候选细化 | `refine_icp` 现成；Stage2 需另接 | P4 实测现有 `refine_icp` 大量丢失外部成功（A 3→2、B 12→3、E 9→3）；Stage2 未实测，不能与 refine_icp 混判；refine 本身非单调优化器 | **明确放弃“外部候选被现有 refine 直接覆盖再由原 D5 单独裁决”**；真正 Stage2 接入可作后续独立对照，但不要混称 |
| **H3 额外对应作并行提案分支** | B/C 对应 → 多假设鲁棒求解 → 新候选 | P2b/P3 已有；需 raw readout/契约 | 20 对 B/E 成功集互补（交集6/B-only6/E-only3）；各自 RRE/bad_pose 不足 | **保留且可执行**；但“互补”仅限这 20 对成功集，不能称三分支独立机制 |
| **H4 额外对应进入联合优化目标** | 固定 fit 对应加稳健重投影项，直接修正吸引域/身份约束 | 需新联合优化器/预算；`ContinuousObjective` 无接口；给 score 加项不会让 `refine_icp` 优化它 | 未实现；评审认为身份约束可能直接改错误吸引域，**应与 II 并列核心对照**；不能只做初始化|**提升为核心优先**（与 Interface II 并列）；不是已证失败 |
| **H5 共同验证/选择层（Interface II）** | 对候选池做固定证据/交叉验证/共识 | 新增 verifier；无阈值 | P4 仅排除了几个简单裁决规则（D5 选5/20；own match 总选自己；cross 9/20；统一平均 11/20），没有实现 held-out 验证，**不证明必须有特定独立模块** | **值得做的待验证机制**；逻辑独立于拟合比代码位置更重要 |
| **H6 Stage3 后置精修（Interface III）** | 校准源 DA3 深度 + 小 SE3 | 未实现；需定义深度如何进入额外 3D/ray 约束 | 纯 `π(KTX)-u` 重投影损失不依赖源 DA3 深度，校准深度不会自动改善该位姿目标；需与仅 SE3 精修对照；receiver fit/verification 分割；零校准对照 | 后置且须修复；不能承担全局救回 |

## 3. P4 集成 pilot（固定 20 对，诊断，评审修正后）

代码：`experiments/freereg_dualpose/p4_integration_pilot.py`；输出：`output/freereg_dualpose/p4_integration_pilot.json`。固定 20 对=6 点名失败+14 hash 对照。A=已存 TF_GLOBAL（`TF_GLOBAL_CONF_ADAP_V2.json`，P4 **未重跑 DE**，仅作固定候选诊断；保存与重算 composite 差异 <5e-10）；B=P2b fixed RGB↔depth RoMa；E=P3 edge-map RoMa。

### 3.1 结果表（评审复算修正）

| 检查项 | 结果 | 可支持的结论 |
|---|---:|---|
| A / B / E 原始 RR | 3 / 12 / 9（/20） | 该样本描述性成绩 |
| B/E 成功集 | 交集6，B-only6，E-only3 | B/E 双向成功差异；E 的 3 个专属中 2 个来自点名 pair（55d/698），hash14 只 1 个 |
| A 相对 B 的独有成功 | **0** | A 在这 20 对的成功集完全被 B 覆盖（不代表全量） |
| oracle union A/B/E | **15/20** | 候选选择若正确可到的本样本上限 |
| A 经 `refine_icp` | **2**（保留? lost1：630；A 从 3→2） | 当前 refine 对 A 也有损失 |
| B 经 `refine_icp` | **3**（保留3、丢9、新救0；12→3） | 当前 refine 对 B 候选明显有害 |
| E 经 `refine_icp` | **3**（保留1、丢8、新救2：c91d/a20d；9→3） | 不能写成“只破坏6对”；有救有丢净-6 |
| Fused B+E 对应重解 | **10/20** | 相对 B：新救2（698、cdb168）、丢4（3cb/a20/eb5/a68? 复算交集8）；无净收益；`cdb168` RMSE .09790m/RRE7.27°/RTE .245m 仍 bad_pose，不能区分额外对应信息 vs 三元组/优化轨迹变化 → 仅待验证假设 |
| D4/D5 `sel`/`comp` 选 A/B/E | **5/20** | 在这三候选上裁决失败 |
| 自身 match loss 选 B/E | B 20/20→12；E 20/20→9 | 自洽偏置，总选自己 |
| cross evidence 规则 | 9/20 | 不同候选使用不同证据，仅独立诊断，不是共同验证 |
| 统一 `(L_B+L_E)/2` 共同拟合损失 | **11/20** | 简单共同拟合证据平均也未超过 B（复算，非 held-out） |

- 评审确认：P4 的 `match_loss` 负深度使用截断、solver 用未截断 softplus，二者不一致但本批候选未触发截断上限，**不是当前失败已证原因**；Fused 5000 上限只在 7/20 对触发，不能解释全部退化；B/E 后端预算一致（256/768/top8/250/sigma16），输入差异是设计变量；B 第5列权重当前全为1，单位权重无丢失；但**原始 target ID、各候选/抽样索引/seed/config hash 未保存**，无法精确复评。
- P4 没有保存 Fused/refined 位姿与实际 target ID/query/子集/seed，这是 P1 方法学缺口；未处理 B/E 空/无效预测直接 `inv` 的问题，下一轮必须保留完整失败记录。

## 4. 评审后推荐的接入架构（实际 vs 拟议分开）

### 4.1 实际 P4 与拟议流程在流程图分离
图：`idea-stage/figures/dualpose_integration_flow.png`（上：ACTUAL P4 DIAGNOSTIC；下：PROPOSED RUNTIME，明确标注未实现与待定契约）。Interface II 已接入主数据流（提案池 → 共同验证 → 输出/可选 Stage3）；未实现的 raw `gm_cls` 等只作为待定契约注记，不画成已有事实。

### 4.2 Interface I：并行提案池（可执行）
- Branch A 保持默认输出不变；新运行脚本导出 A 的**全部**既有候选（当前最多 13 个且未去重），并为每个候选保存 provenance、父候选、score、时间、配置/文件 hash；不要宣称已有既有去重/多样性接口。
- Branch B (RGB↔render-depth RoMa) / Branch C (edge-map RoMa) / Fused 对应：保存父候选、固定预算子候选、原始 target ID、query ID、抽样索引、seed、对应 fit/verification 组；固定预算生成多假设。
- **不将 B/C 喂现有 `refine_icp` 覆盖**；保留未精修父候选；不把旧 D5 当唯一裁决。

### 4.3 H4：联合软对应目标（与 Interface II 并列核心）
- 统一契约（评审建议，T: cloud→image）：
  `E_fit(T) = λ_g E_struct(T^{-1}) + λ_c L_corr(T; C_fit)`
  其中对应项优先保持 **source pixel—原始 target 3D 的重投影形式**，不要立即反投影为受 DA3 深度误差影响的 source 3D；**不要再次乘原双侧边缘权重**，否则新增身份约束又被压低；两项尺度/λ 必须预注册固定，不能在这 20 对上搜最优组合。
- 实现注意：只给 `score` 加项**不会**让 `refine_icp` 优化它；当前 NumPy/KD-tree 结构评分不能直接交给 Adam 求完整梯度，必须明确联合优化器及其固定预算，并保留父候选。H4 与 Interface II 分开做亚战争议：H4 是“额外对应能否直接改进位姿”，II 是“在所有候选里能否选对”；两者均须在 90 对前通过共同验证契约评价。

### 4.4 Interface II：共同验证/选择层（六条硬契约）
1. **先分割，后生成任何位姿**：P3P triplet、768 排序子集、top8、Adam、联合目标、深度校准都只能用 fit；不能把已用全部对应生成的 B/E 位姿事后分一部分叫 held-out。
2. **跨分支统一分组**：同 source query、同 target ID、插值/splat 重复观测不得跨 fit/verification；可在 B/E 合并观测图上按共享 query/ID 构连通组再固定分 fold；若连通组过大应报告有效验证支持不足，不能悄悄退回逐行随机分割。
3. **所有候选同一验证函数**：同 query/anchor 集合、核、尺度、权重、分母；候选不得因投影出界、负深度、残差大删除观测；空 anchor 的质量进入预定义 null 项，不能随候选重新归一化。
4. **观测数不能自动变成可信度**：按 query/分支预先分配质量；B/E 使用同一冻结网络，不能把两份高度相关观测当独立证据相乘；候选 consensus 要避免 A 的多近重复候选“投票压过”B/E。
5. **验证集不回流拟合**：verification 可用于最终选候选，但不是独立测试集；Stage3 深度校准只能用 fit 或另建封存 calibration 划分，否则不能再把 verification 叫未参与拟合证据。
6. **命名与证据强度一致**：未说明归一化/null 模型时称连续 robust score/energy，不直接称校准 likelihood/posterior；“可信 top 候选”只能落实为固定排名预算，不能隐含置信度阈值。

### 4.5 Interface III：后置精修（未实现，需先修复）
- 除 fit/verification 泄漏外，还欠缺作用路径：纯 `π(KTX)-u` 重投影项不依赖源 DA3 深度，校准深度不会自动改善该位姿目标；必须明确深度如何进入额外的 3D/ray 约束，并与“仅 SE3 精修”及零校准对照。
- 不承担全局救回；不回到自由 Sim(3) 搜索。

## 5. 90 对前最小验证与契约修复（评审补充）

### 5.1 P0/P1 先修
- **无阈值契约**：P3P triplet 的 `z≤1e-4` 额外正深度 margin 筛选移除，让有限候选接受统一连续惩罚；明确 raw readout（raw gm_cls/matchability vs attenuation/sigmoid/越界）、域有效性与 null 规则；固定 top-K 预算/数值有效性检查与置信度分类区分。
- **坐标/绑定检查**：坐标往返、原始 ID 绑定、空证据、无效候选、负深度、重复/重排观测；确认移除 GT/评测字段不改变推理输出；Ks/Kt 相机链需审（7Scenes 7 场景内参文件均为585/320/240，仍需核像素中心、resize、ScanNet 源/目标链）。
- **保存/复现**：保存完整候选 T、父候选、原始 ID、query ID、抽样索引、seed、配置与文件 hash；不中断失败 pair；统一 match loss/求解器的负深度处理；记录 refine 每一步结构分/对应分/位姿变化。
- **Stage3 划分**：Stage3 只用 fit 或独立 calibration；verification 封存。

### 5.2 原 20 对机制复验与核心对照（固定 seed，不改权重）
- 在 6 点名 / 14 hash 上分开报告；另测真实 Stage2，避免把 refine_icp 与 Stage2 混判；Fused 加入等总预算 B-only、固定分支质量、打乱 E 锚点关联对照，检查 `cdb168` 是否稳定恢复；不据结果调尺度/权重。
- 核心对照（评审精简）：
| 对照 | 候选生成/更新 | 最终裁决 | 解决的问题 |
|---|---|---|---|
| 等总预算 B-only | B 多提案/多 seed | 同一验证契约 | 收益是否只是更多计算 |
| A+B+E 父候选池 | 不额外精修 | 旧 composite / 共同 verification | 单独测选择器 |
| 父候选池＋对应精修子候选 | 仅 fit 重投影项 | 相同 verification | 额外对应能否改进位姿 |
| 父候选池＋联合目标子候选 | fit 结构项＋对应项 | 相同 verification | H4 是否优于纯对应精修 |

后两行同初始化/同优化预算，保留父候选；这样才能回答接入位置而非同时变候选/评分/校准无法归因。

### 5.3 90 对协议
- 预注册 90 对（7S28+SN62，B0/B1 各45）；已暴露 14 个 pilot pair 单列；B0/B1 共享 source/target 需按组件审计（3 7S source/1 target/7 SN source），不称完全独立确认。
- 两库分开报告 scene 宏平均 RR、对全部有效姿态的 RRE/RTE（含错误姿态）、bad_pose、无效数、逐对 gain/loss、IR/FMR（如有统一对应）、完整端到端耗时（DA3/结构构建/A DE/matcher/验证均入账，不只报 matcher forward FPS）。
- 不按 20 对调阈值/权重；不测 RGBDv2/TUM/12Scenes；默认未改。

## 6. 评审最终取舍（thread `01a28916-7fe3-75b3-b1e8-314a59107951`）

- **保留边缘对应方向；推进 Interface I、Interface II 与 H4 的受控对照。**
- **ABANDON 的具体接法**：外部候选被现有 `refine_icp` 直接覆盖，再由原 D5 单独裁决。
- 撤回“P4 已证明联合目标不宜优先”的含义；“Fused 有增量信息”仅待验证假设；互补限定为 B/E 在这 20 对成功集；refine 破坏改为有边界定量描述（不涵盖未跑的 Stage2）；“必须有独立验证层”是设计判断、不是 P4 已证结论；H4 需与 II 并列核心。
- Interface III 按原文字实施前必须先修复深度作用路径与 fit/verification 划分。
