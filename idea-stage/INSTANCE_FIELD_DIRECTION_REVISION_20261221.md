# 实例场方向修订（2026-12-21）：从“误差协方差/边界深度”转向“实例面积平衡证据场”

## 0. 用户指令与本轮结论摘要
- 用户否决上一版候选 ⑥ ICEF：**太麻烦、动机很奇怪**；要求继续重新思考动机、修改实例场研究方向。
- 本轮不改冻结默认、不实现新方法、不运行候选实验；只修订方向、计划与流程图，并提交 Codex 评审。
- 新方向（主候选）：**实例面积平衡证据场（Instance-Area-Balanced Evidence Field, IABEF）**。
  - 一句话动机：**结构评分按可见样本累积证据，区域面积与位姿判别力未必一致：大物体/大平面可能凭更多像素主导分数，小物体贡献被稀释；实例场提供源侧物体软掩码，检验“按物体软面积再分配结构证据权重”能否补上这个面积支配盲点。**（不声称等票、不声称处理误差独立性/纹理相关性。）
  - 最小机制：源图冻结 SAM3 raw soft mask + confidence → 每 query 除以自己的软面积 → 取 max 上包络得到连续源侧权重场 `b(x)` → 稳定归一化并与均匀权固定 50/50 混合 → 只乘到现有最强通道 `normal_dot` 的源侧插值权重上；不新建几何/似然/协方差/缺失观测模型，不用目标实例语义。先看更简单的**无面积对象性权**，面积平衡版只有进一步胜出才支持面积动机。
  - 可证伪点：在同一样本、同一核、同一分母、同一冻结组合权重下，`w_inst` 能否胜过 **均匀权（=原 normal_dot 精确复现）**、不除面积的对象性权、空间移位/面积匹配伪 mask、几何分区权与空支持压力测试。

## 1. 为什么之前两版动机不对/不必要
### 1.1 Pilot 1 ② 有向遮挡所有权（已 NO-GO / ABANDON）
- 把实例边界当 ±2px 源/目标深度顺序线索；7S dev56 selected RR .2857/AUC .5669 vs combined .5000/.8685；ScanNet fixed16 .3750/.4063 vs .5625/.8972；所有对照（undir/signflip/shuffled/spatial/DA3-only/cross）不优，判 NO-GO。
- 教训：**实例信息不应该被硬塞成新的局部深度差算子**；结构场已擅长局部几何，缺的是证据组织方式。

### 1.2 上一版 ⑥ ICEF（用户否决，不实现）
- “实例相关深度误差 + 协方差/边际似然 + 缺失观测概率模型”统计链太长、动机与用户“实例场补结构场”直觉脱节，且需要逐 query soft membership、缺失观测数学等一串硬前置。本轮明确放弃 ⑥，不再作为待选主路线，仅保留历史记录。

## 2. 研究动机（重写，避免把未证实前提当结论）
- **可观察的结构场性质（不是已证瓶颈）**：D1-D3 与验证头（D5、`normal_dot`、`edge_cd`）是局部几何证据场；给定候选位姿，它们对可见源/目标结构样本加权平均或求和。证据权重主要取决于可见性与几何核，而不是物体单元；没有显式“同一物体”的预算控制。因此：
  1. 大平面/大物体在可见样本中占更多面积/点数，可能凭更多证据主导分数；小物体即便几何判别也可能被稀释；
  2. 这里**不声称**样本独立、不声称纹理相关误差、不声称边界法向混合已被解决；只检验“源侧实例面积再权”能否改变候选排序并带来受控增量。
- **实例场补什么（可证伪假设）**：源图实例分割给“哪些像素大致属于同一个物体”的软 mask；把每像素结构证据权重按所属物体软面积归一，使大物体像素权重低、小物体像素权重高，**目标**是让物体对总证据预算的贡献更接近而不是完全相等（置信度、重叠 max、嵌套/碎片、有效域截断、目标采样密度都会破坏“等票”，不宣称“一物体一票”）。
- **先导顺序（听从评审）**：先验证更简单的**无面积对象性权重** `b_noarea(x)=max_k c_k m_k(x)`（只问实例位置/objectness 本身是否提供增量）；只有面积平衡版进一步胜过无面积权、均匀权与空间伪分区，才支持“面积平衡”动机。固定 50% 均匀底板只是预注册的稳定底板/工程折中，没有最优性依据；**不声称它能阻止小/噪声/碎片 mask 主导**（均值归一化后单个网格点权重仍可接近 `(N+1)/2`，详见 §4.2 压力测试）。
- **诚实前提修正**：上一轮全量诊断（7S 2629 / SN 551）未支持“纹理越多→结构场/本方法越差”的 within-scene 因果（控制 scene+overlap 标准偏 Spearman 7S −.008、SN +.045；熵 −.043/−.040；实例数无有效度量）。因此不再把“纹理多导致结构场失效”当已证前提；纹理丰富只作为未验证的压力场景，真正可证伪命题是**源侧实例加权的受控增量是否超出像素均匀权/对象性权/空间伪分区**。

## 3. 新研究方向：实例面积平衡证据场（IABEF）
### 3.1 源侧实例场：连续面积平衡权重场
- 输入：源 RGB，冻结本地 SAM3 `model.forward_grounding()` raw 输出（`model.eval()` + `torch.inference_mode()`；沿用 20 个固定通用 indoor prompts × 200 raw queries；绕过 `Sam3Processor` 的 score/0.5 过滤；raw mask logits 先 interpolate 再 sigmoid；无 NMS/top-k/面积阈值；不读 GT/标注；prompt 表与查询数预先冻结）。
- 对每个 raw query `k`：软 mask `m_k(x)∈[0,1]`、连续置信度 `c_k∈(0,1)`；在源结构粗网格上（与现有 source field 同 stride=4 网格）计算软面积
  `A_k = Σ_x m_k(x)`（在有效源网格像素上求和；固定分母，不按候选变）。
- 每 query 的“单位面积置信权重”密度：
  `r_k(x) = c_k * m_k(x) / (A_k + ε)`（ε 固定极小常数如 1e-6，防除零；不是阈值）。
- 多 query 聚合用上包络（避免重复 query 相加）：

  `b(x) = max_k r_k(x)`

  精确重复 query 不会增加票数（max 幂等）；prompt/query 置换不变；近重复/碎片/嵌套 mask 的影响须做压力测试，不能宣称严格“一实例一票”。
- 归一化并混合均匀底板（固定比例 1/2，不按数据集/结果调；ε=δ 固定数值稳定常数，如 1e-6，不开阈值分支）：
  `b̃(x) = (b(x) + δ) / (mean_valid_x(b(x)) + δ)`
  在非空有效源域上 `b=0` 自然得到 `b̃=1`（均匀权）；空源域沿用冻结 `normal_dot` 的约定。则
  `w_inst(x) = 0.5 * b̃(x) + 0.5`
  因为同一有效网格上 `A_k ≥ m_k(x)`，单项 `r_k(x) ≤ c_k`，极小面积不会直接造成数值无穷；但**均值归一化后响应集中于单个网格点时权重可接近 `(N+1)/2`**，所以 50% 均匀底板只给下限，不保证小/噪声 mask 不能主导，也不能保证两部分各占一半。`w_inst≡1` 是严格均匀权对照；纯权重 `w_pure=b̃`（去掉 uniform floor）只作预注册敏感性报告，不作主变体/不择优。

### 3.2 复用现有结构证据：只乘源侧权重
- 主通道选现有最强单通道 `normal_dot`（full 7S/SN 单通道 RR .4605/.7031、AUC .838/.884；`D5`/`edge_cd` 后续再扩）。
- 现有 `FixedSourceViewObjective.normal_dot` 计算（冻结代码）：候选 T 的 target structural samples `t` 通过 `T_c2i=inv(T_s2t)` 投影到源粗网格 `x_t`，采样源归一化法向 `N_s_unit(x_t)`，逐点响应 `dot_t=clip(<N_t_proj,N_s_unit(x_t)>,-1,1)`，支持权重 `w_t = w_eff_norm(t) * den_n(x_t)`（front/facing/双线性源支持）；`normal_mean = Σ_t w_t dot_t / Σ_t w_t`。
- 新通道**只改变源侧总权重，不改变原 dot 值/核/最终除法稳定项/空支持返回值**（评审 CRITICAL-2 契约）：
  记冻结 masked bilinear 插值算子为 `B`，源法向支持为 `M=vn_s`，`d_t=B[M](x_t)`，原投影有效权 `q_t=w_eff_norm(t)`，原权重 `q_t * d_t`；原方向点积仍按原 `N_s_unit` 采样 `dot_t` 计算（不重算/不改成加权法向均值）。
  新总权明确写为：
  `w_t_new = q_t * B[M * w_inst](x_t)`
  新通道：
  `normal_dot_area(T) = Σ_t w_t_new dot_t / Σ_t w_t_new`
  其中分母沿用原 `normal_dot` 的同一归一化规则/除法稳定项（非均匀权下分母数值必然变化，不再称“同分母”；另设固定源分母对照，见下）。
  **等价硬契约**：当 `w_inst≡1` 时 `B[M*1]=d_t`，`w_t_new=q_t*d_t`，`normal_dot_area` 逐项精确等于冻结 `normal_dot`（分数容差内，且最终 argmax/选择必须一致）；必须覆盖分数支持、图像边界、空支持、不同候选支持。若先采样权重却漏除 `d_t` 会引入额外 `d_t`，若用 `d_t+eps` 作采样分母会改变边界支持权——两者都禁止。
- 为隔离“支持/可见性归一化变化”而不是权重场：另设 **固定源分母对照臂**：`normal_dot_area_fixed = Σ_t w_t_new dot_t / M_src`，其中 `M_src` 是仅由源场固定的质量（预注册 `M_src=Σ_{valid x} vn_s(x)`，不从 GT/结果调），均匀权 `w_inst≡1` 版同分母；若面积权只在固定源分母下胜均匀权才支持机制增量，否则披露收益来自支持归一化。
- 主候选选择规则：冻结组合权重不变（`d5=3, normal_dot=4, edge_cd=2, rot=2, nn=1`，同 z-score），仅把 `normal_dot` 替换为 `normal_dot_area`，在冻结 14 槽候选 bank 上做 argmax 选择；同时单独报告 `normal_dot_area` vs `normal_dot` 的 AUC/RR。不按结果改权重、不说话“新评分器”；若 pass 再考虑同法扩到 D5/edge_cd。

### 3.3 为什么这是“实例场补结构场”，不是重复已有工作
- 不新增几何算子（法向/边/深度/平面/密度全部沿用冻结结构场）；唯一新信息是源侧物体软面积对证据权重进行再平衡。目标点云保持无色几何，不跑目标 SAM3、不恢复目标实例 ID、不做目标语义投影。
- 不重复 ②：没有边界方向、±2px 深度对比、遮挡顺序或边界对齐项；mask 只用于面积归一权重场。
- 不重复 ⑥：没有误差协方差、GP/边际似然、缺失观测概率模型或逐 query 归属聚类/协方差链；不支持“实例相关误差”主张。
- 与文献边界（按评审收窄）：mask/instance-aware verification、G2IA/PROSE/Rotter 2022/Calib-Anything/EdgeCalib/PHOSA/P2ORM/SAM-6D/FoundationPose/FreeZe 等已有实例/mask 引导配准或重排；仅凭所列文献无法排除直接先例。因此本方向定位为**源侧实例加权验证的增量工程假设**，贡献依赖受控收益与失效分析；不宣称首创、不包装成新“实例测度”、不宣称解决纹理相关或边界法向混合。

## 4. 最小可证伪 pilot（待 Codex 评审通过后才实现）
### 4.1 样本与冻结资产
- 固定 72 对：7S canonical dev56（7 scenes×8）+ ScanNet `RULE=PICF-P1-20261220` 16 distinct scenes×1；固定分母，不按结果选样。
- 冻结 14 槽候选 bank 从 anchor/D4/SP 文件重建；不修改默认配置/权重/阈值；GT 只进入离线 evaluator（RR/RRE/RTE/bad_pose、GT observability、负对照）。
- SAM3 raw 场：在 `return-unicorrn` 低占用 GPU 上运行（`nvidia-smi` 先选卡），每源帧计算 `w_inst` 场（与源粗网格对齐）；缓存键 `(dataset, resolved source_rgb)` + sha1 目录，读取校验。计时分开记 SAM3 load/infer、weight build、candidate scoring；不谎称端到端 FPS。

### 4.2 必须对照与硬单测
**开跑前 lock（预注册表，不按结果改）**：有效源域 `vn_s`/`vc_s`、面积单位与求和网格、`B` 插值算子、置信度计算 `c_k`、`ε=δ`、归一化公式、0.5 mix、prompt/query 表（20×200）、扰动种子、z-score 轴/零方差/并列规则、空支持返回值；全部记录到 pilot JSON/文档。

1. **均匀权精确复现（硬契约）**：`w_inst≡1` 时 `normal_dot_area` 与冻结 `normal_dot` 分数容差一致且最终 argmax/选择一致；覆盖分数支持、图像边界、空支持、不同候选支持。证明只换 `B[M*w]` 权重，不改原 dot/除法稳定项/空支持返回。
2. **先验更简单机制：无面积对象性权** `b_noarea(x)=max_k c_k m_k(x)`（同归一化/same 50% mix）；**先看它 vs 均匀权**是否已有增量（判断实例位置/objectness 本身是否提供信息）；面积平衡版必须进一步胜过它才支持面积动机。
3. **空间伪 mask / 移位 mask**：同 mask 面积/置信度分布但打乱空间位置（固定 roll/shift 或按源网格置换）→ 同 `w_inst` 公式/同混合比；必须胜过。
4. **面积匹配伪分区**：非实例几何/网格区域（按源深度/网格连续区域构造、匹配 mask 数量/面积分布）→ 同公式；必须胜过。
5. **纯权重/混合比敏感性**：报告 `w_pure`（无 uniform floor）与 0.5 mix；仅报告，不择优/不改主设定。
6. **SAM3 计票压力**：query permutation、精确复制同一 `(m,c)`（max 幂等）、同义 prompt 重复（不等于复制输出，不承诺不变）、预定义软 mask 缩放/平移/嵌套/近零响应；报告权重差异、分数变化与选择翻转，并记录原候选分差；近零分差翻转不直接判机制失败。撤回“一物体一票”：置信度、max 重叠竞争、嵌套小 mask、有效域截断、目标采样密度均破坏等票。
7. **空支持/删点压力（撤回“隐藏支持不获益”保证）**：`normal_dot` 有符号，等权 `+1/-1` 均值 0，隐藏负项可升到 +1；全负变空支持 0 也可能升分；非负权重不阻止。固定原源场，预先指定删除方式（零支持点/部分支持/整块删/空集），报告每候选支持量、分数变化、选择翻转；区分新权重放大风险与旧核已有风险；**不要求任意删点都不升分**；若增量只在删点/空支持/分母变化时出现则 kill。
8. **固定源分母对照**（见 §3.2）：`normal_dot_area_fixed=Σ_t w_t_new dot_t / M_src`，均匀权同分母；必须同时胜过均匀权 fixed 版，否则披露收益来自支持归一化。
9. **协议指标/决策口径（预注册）**：
   - 主终点：per-dataset separate **scene-macro selected RR**（固定 14 槽 argmax，替换 normal_dot 后的冻结 combined；同时保留单通道结果防融合掩盖无效）。
   - 次终点：paired repairs/regressions（同 scene 宏平均口径）+ scene bootstrap 95% CI；within-pair AUC per scene（NA 数量披露）；全部 pose-valid pair 的 RRE/RTE（mean/median，场景宏平均）；bad_pose 保留失败对；top1 RR；offline conditional residual（控制现有 combined+五通道+supports，仅解释）。
   - **GO 到全量复核**：两数据集 selected RR 相对均匀权 Δ>0，且**在均匀权/无面积权/空间伪 mask/面积匹配伪分区/固定源分母对照全部胜出**；各自 scene bootstrap 95% CI 下界>0（若点估计>0 但 CI 宽含 0：判 INCONCLUSIVE/证据不足，不称有效也不称无效，不改默认、不宣称机制失败）。
   - **KILL/NO-GO**：任一数据集 ΔRR≤0（方向不一致）；或任一关键对照未胜；或收益只在空支持/删点/分母变化/单数据集；或任一数据集 RRE/RTE/bad_pose 配对场景宏差值的 95% CI 下界>0（明确恶化）；或需要改 mix/权重/提示词/删 pair 才成立。区间宽本身只说明证据不足，不自动判机制无效。
   - 72 对仅先导淘汰，不足以确认稳定收益；全量确认必须另预注册固定 7S 2629 / SN 551。
10. **成本/FPS**：报告包含 SAM3 的完整流程 FPS（SAM3 load 单列 + 每帧 raw infer + weight field build + 现有结构场/候选评分的端到端每 pair 推理时间），并单列缓存命中/未命中时间；不把缓存结果当端到端 FPS，不谎称 72 对机制 pilot 的计时代替全量 FPS。

## 5. 与上一版 ⑥ 的差异（防止退回复杂故事）
| 项目 | ⑥ ICEF（已否决） | 本次 IABEF（待审） |
|---|---|---|
| 研究问题 | 实例相关深度误差协方差 | 像素计票 vs 物体面积票数支配 |
| 数学 | GP/协方差/边际似然/缺失模型 | 一个连续面积归一权重场 + 固定 50% uniform mix |
| 新表示 | 逐 query soft membership + 协方差 | 源粗网格 `w_inst(x)` 单通道权重场 |
| 目标语义 | 不要求 | 不要求（目标仍无色几何） |
| 主通道 | 新似然分数 | 只乘现有 `normal_dot` 源权，冻结组合权重不变 |
| 缺失观测 | 专门概率模型 | 非负权重；均匀权基线 + 空支持/删点/同分母压力对照 |
| 风险 | 复杂、动机奇怪、前置多 | 小 mask 放大/伪 mask 通过/重复 mask；用对照与 kill 限制 |

## 6. 下一步
1. 已完成 Codex `gpt-6-astra(max)` 方向评审（session `01a29659-f4ad-78a3-afaa-34075c2180d0`；verdict **ACCEPT WITH FIXES**；研究动机复述见 §8）；本文件已按 2 CRITICAL + 3 MAJOR 修订。
2. 修订后写独立最小 pilot 计划、更新 `research_contract.md` 与流程图（`idea-stage/figures/instance_measure_field_flow.png` 已按 IABEF 重画，公式/契约修正后已核对；若再改公式需重画）。
3. 实现前先只读单位测试（`w_inst≡1` 分数/选择精确复现、重复 query max 幂等、软 mask 缩放/平移/嵌套、空支持/删点/固定源分母、源网格采样边界）；不先跑 GPU。
4. 通过后才在固定 72 对上运行最小 pilot；不改默认 `config/d1d_default.yaml` 与 StructBank-MEV。当前未实现 IABEF 代码、未运行实验。

## 7. 未做与诚实边界
- 本文件只是方向修订草案（已按评审修订）；没有实现 IABEF 代码、没有运行新实验、没有改动默认；不把 ⑥ 计划当已验证结果。
- 不把纹理前提当因果；不声称实例多已有效测量；不承诺 RR 增益；不宣称首创或新“实例测度”。

## 8. Codex 方向评审记录（2026-12-21，fresh context，gpt-6-astra max，CLI fallback due MCP unavailable）
- Session: `01a29659-f4ad-78a3-afaa-34075c2180d0`；prompt/output: `output/instance_field_rethink/direction_review_prompt.txt`, `direction_review_codex.md`；verdict **ACCEPT WITH FIXES**（接受作为先导实验方向，不代表贡献成立）。
- 研究动机（评审复述）：“结构评分按可见样本累积证据，区域面积与位姿判别力未必一致；检验源侧实例面积再权能否在冻结几何与选择流程下，提供超过对象性权及空间伪权重的稳定增量。”
- **CRITICAL-1（已修）**：删除 `mean<=eps` 阈值分支，改为 `b̃=(b+δ)/(mean_valid(b)+δ)`；撤回“小 mask 安全性/均匀底板防无限放大”保证，保留其稳定底板含义；明确 `A_k≥m_k(x)⇒r_k≤c_k`，危险在均值归一化后单点权重近 `(N+1)/2`；0.5 为预注册工程折中，无最优性依据。
- **CRITICAL-2（已修）**：重写均匀权数学契约 `w_t_new=q_t·B[M·w_inst](x_t)`，原 dot/除法稳定项/空支持返回值不变；`w_inst=1` 必须分数与最终选择一致；区分“同一归一化规则”与非均匀权分母数值变化；加固定源分母对照。
- **MAJOR-1（已修）**：撤回“隐藏支持不会获益”保证；明确 `+1/-1` 均值 0 隐藏负项→+1、全负→空支持0升分；固定原源场、预注册删点方式、报告支持量/分数变化/选择翻转，区分新权重风险与旧核偏差；不要求任意删点都不升分。
- **MAJOR-2（已修）**：加开跑前 lock 表；精确复制 `(m,c)` max 幂等，同义 prompt 重复不等于复制；软 mask 缩放/平移/嵌套/近零响应压力；近零分差翻转不直接判失败；撤回“一物体一票”。
- **MAJOR-3（已修）**：保留单通道、selected RR 主终点、scene 宏 repairs/regressions、AUC NA 披露、RRE/RTE 全有效、bad_pose 保留失败对；加入明确 GO/INCONCLUSIVE/KILL 决策口径与 95% CI 语义；补充包含 SAM3 的完整流程 FPS 与缓存单列。
- 新颖性边界（已修）：仅能定位为**源侧实例加权验证的增量工程假设**；不宣称解决纹理相关/边界法向混合，不宣称首创。
- 备选建议：先看更简单的**无面积对象性权重**（判断实例位置本身是否提供增量），面积版只有进一步胜出才支持面积平衡动机（已写入 §2/§4.2）。


---

## 9. 执行与结果后更新（2026-12-21）
- 本轮 `/experiment-bridge` 已按本方向实现并跑完 72 对 pilot；Codex code review round1 REJECT → round2 ACCEPT WITH FIXES 后全部修复；**预注册判定 IABEF NO-GO**（7S primary ΔRR=0 vs uniform/spatial；ScanNet vs uniform +.125 CI[0,+.3125] 但 vs spatial Δ0；fixed-denom RR差0）。默认未改、不调参。详见 `INSTANCE_FIELD_IABEF_RESULTS_20261221.md`。
