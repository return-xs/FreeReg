# Research Contract: SSCOF — Support-Surface Constellation Observation Flow（承载面—物体星座观察流程；提案/未验证）

## Selected Idea
- **状态**：2026-12-21 `instance-observation-20261221` run 主候选；**架构级提案，模块/公式留空，未实现、未跑新 pilot**。IABEF 面积再权机制已停止（NO-GO；不是性能问题，是观察/对应架构缺口）。
- **Description**：面向纹理多/实例多室内场景，先立人类自然观察流程而非再给 dense 证据加权：**A 房间骨架/承载面 → B 承载面上可见物体/占位卡（源 RGB+DA3+SAM3 mask；目标无色几何高度/占据峰，无目标语义/ID）→ C 承载星座对应生成固定数量位姿假设（含 split/merge 与重复/对称置换）→ D 解释账本（observed/inferred/unknown、固定证据归属/分母、无目标自由空间断言、必须改变决策）→ E 固定一轮同区公平局部复看（读首轮未处理细节、可拆卸、等成本随机对照）**。
- **Source**：`idea-stage/IDEA_REPORT.md` 2026-12-21 节；`output/instance_observation_rethink/architecture_draft.md`；`refine-logs/FINAL_PROPOSAL.md` 2026-12-21 节；流程图 `idea-stage/figures/observation_arch_flow_20261221.png`。
- **Selection rationale**：IABEF 在固定 72 对上 primary RR 7S 与 uniform/spatial 均 Δ0、SN vs spatial Δ0、fixed-denom 0 → 不是优化问题；用户要求从人类自然观察先立架构。SSCOF 是 Codex brainstorm ①（先认摆放关系）与承载面/占位观察的具体化；相对 IABEF 新增观察单元、显式对应生成、解释式检验与复看，不是权重重排。

## Core Claims（全部待验证，当前不声称成立）
1. 在纹理多/实例多场景，源/目标的承载面与可见占位观察可稳定提取，并在正确 vs 错误候选下呈现可区分的支撑/占位/可见性解释信号（M0 观察审计，不是 oracle 上界）。
2. 承载星座 C 在独立等槽预算下能生成/排序候选，相对普通几何图与结构基线有稳定增量（M1 等预算对照）。
3. 解释账本 D 与固定一轮复看 E 若保留，必须实际改变决策/提供新细节；相对等成本随机/均匀复看有增量；否则删除可拆卸部分。

## Hard Prerequisites / Stop Rules（来自 novelty/external review，先于模块公式）
- **观察契约先冻结**：坐标/尺度来源（源 DA3 预测米制+不确定性；目标原生云坐标）、法向符号、重力来源、字段 provenance（observed/inferred/unknown）；target 仅 (N,3) 无采集视点 → **无目标自由空间断言**；禁止候选缩分母；固定证据归属/分母；重复/重叠 mask 不重复计票；连续支持/固定预算，无隐藏阈值；SAM3 raw/固定 prompt，不逐例人工挑/阈值筛选；冻结默认 StructBank-MEV 不改。
- **架构先于公式**：M0 观察审计通过后才填 C/D/E 模块与公式；不引入训练/GT/标注/硬阈值或复杂概率模型。
- **评审记录**：novelty-check `gpt-6-astra(max)` session `01a296ed-b04c-75f3-acad-2ed7ece3acfb`：**PROCEED WITH CAUTION**；external review session `01a296f1-39bf-7ab0-8756-e9fbad2ea166`：**PROCEED WITH CAUTION**；2 CRITICAL（观察契约、硬约束/隐藏阈值）+ MAJOR（默认冻结、C 等槽生成贡献、D/E 同 bank、无承载面统一流程）已修入架构稿/提案/计划。
- **等预算验证**：固定 72 对设计筛查 + 另设未参与设计确认集；不挑易样/不删无承载面/重复/遮挡难例；GT 仅输出封存后离线评测；不算 oracle 上界。
- **对照**：结构基线（冻结 D1-D3/StructBank-MEV）、普通几何图（同节点输入属性，不按承载面组织）、承载星座 C、C+D、C+D+E、等成本随机/均匀复看、承载归属打乱、等规模伪分组、latency-matched 结构基线；控制节点/点数/候选槽/复看次数/计算预算；D/E 同一 bank；C 独立等槽预算，不能只重排旧候选宣称新对应机制。
- **指标/预注册 KILL**：AGENTS v2 协议 scene-macro RR 主终点、全部 pose-valid RRE/RTE、bad_pose、有效输出率；真实对应才 IR/FMR；端到端 FPS/P95 含基础模型，缓存单列。最小有意义收益预注册两数据集 RR 均 ≥ +0.01 且净修复>0；首轮 FPS ≥ 基线80% 并公布绝对值；确认集承载星座相对普通图收益置信上界未达要求且无稳定性/速度补偿 → 停止承载星座主张；账本不改变决策 → 删除；复看不优于等成本随机/均匀复看 → 删除；CI 过宽只判证据不足；不把几何自洽当配准成功。
- **任务完整性**：保留无承载面/墙面物体/地面杂物/开放空间/重复家具/低纹理难例；不缩窄为桌面配准；不按场景标签切换；不弃权清洗分母；复用冻结预训练模型允许，但不宣称无学习先验或首创。

## Next Step
1. 等用户确认架构方向后，先实现 **M0 观察审计**（只读 observation cards、稳定性/覆盖/失败类型；不写评分头/公式/默认）。
2. M0 通过后再定 C/D/E 最小模块与 M1 等预算架构对照；任一步失败按 KILL 停/删；默认保持冻结。
3. **M0 已执行（2026-12-21，朴素源 SAM3 owner 大卡 + 目标几何 kmeans/voxel + 对称最近质心）→ NO-GO**：7S RR 0.143–0.250 vs 基线 .500；SN 0.250–0.500 vs 基线 .5625；GT vs near 控制不可分；默认未改。结果 `idea-stage/SSCOF_M0_LAYOUT_AUDIT_RESULTS_20261221.md`。仅否证该实现，不否证 SSCOF 架构；下一步回到 A/B 观察层（承载参照/重力/占据峰对象级卡），不进入 C/D/E 或 M1，且先补稳定性审计（深度扰动/mask split-merge/重复节点计票）。


---

## 2026-12-21 后续（StructBank-MEV-MR 对照/迁移）：M_raw5_geomx2 + ScanNet full 551
- 研究动机：7S full 2629 达标公式 M_dual（预注册次要加权变体，FixedSourceView geom 总权重 12，raw/fill 各 6）需与几何总权重相同的纯 raw 对照 M_raw5_geomx2 区分，并评测 ScanNet full 551；training-free、无 GT 进选择、无硬阈值、不改默认。
- 结果（探索性/迁移诊断，非独立确认）：7S pool_unique M_raw5_geomx2 .528249/7.660692/.188736/bad1679（screen=False），M_dual .542424/6.298839/.169255/1639；同 geom12 M_dual vs geomx2 RR +.014174（paired 91/49）、RRE −1.3619°、RTE −.0195m、bad −40。ScanNet primary pool_unique×M_dual RR .732451/RRE 4.605133(med2.456057)/RTE .129975(med.097330)/bad .399161/224/valid551；vs default ΔRR +.024512/ΔRRE −.072996/ΔRTE −.012258/Δbad −29；checks/screen/nonworse=True；但 ScanNet M_raw5/.744575 与 geomx2/.740977 RR 更高而 RRE mean 5.0672/5.0481>default → screen=False；geomx2→dual RR −.008525 但 RRE/RTE/bad 更优。所有 7公式×3集合与三参考完整差值在 `output/freereg_d1d/multirep_diagnosis_summary_{7s_control,scannet}.json`，表/限制/评审见 `idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`。默认 `config/d1d_default.yaml` 未改（sha256 52a362175df175cf0d173d20b7a13fb30e7e694a60a74b7b39c804ddf2b16145）。
