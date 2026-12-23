# EXPERIMENT PLAN（2026-12-18）：MP-RoMa-Pose 多峰关联保留与等预算因果 pilot

> 对应提案：`refine-logs/FINAL_PROPOSAL.md`；状态：计划，**尚未实现新方法/尚未运行新 pilot**。必须人工确认后进入 `/experiment-bridge`；禁止在 RGBDv2/TUM/12Scenes 上测试。

## 0. 研究动机与主张

- **动机**：TF_GLOBAL 默认 V2 全量 7S RR `.3286` / SN `.6191`，低于 FreeReg DA3+prune B 的 `.5166/.6218`；结构似然 D4/D5/TF_MIX/TF_ANCHOR 均未通过双数据集退出条件。旧严格测试显示冻结 MatchAnything-RoMa 在深度条件化目标图上是强前端（旧 60 对单源 59/60），但 RoMa 把 `gm_cls` 主峰压缩后才输出 flow；本计划验证保留原生多峰分布、推迟对应决策到共同 SE(3) 连续似然的假设。
- **Claim（待 pilot 证实/证伪）**：在严格 source RGB + target uncolored cloud、training-free、无阈值设置下，MP-RoMa-Pose 在 7Scenes/ScanNet 的同一 90 对固定样本上相对主峰压缩与均值对应等预算基线提升 RR/RRE/RTE/bad_pose，且空间置乱对照不保留收益。
- **非 Claim**：不说首次多峰匹配、首次 RoMa/MatchAnything I2P、通用基础模型零样本无污染；不把 DRS-VPT 当我们的方法。

## 1. Run order & milestones

### M0（sanity / 接口审计，≤20 分钟，不计机制结论）
- 读取本地 `MatchAnything` 的 RoMa 原始 forward，确认 `gm_cls` 形状、source/target 坐标归一化、resize/padding 逆映射、certainty；确认可绕过 `match/sample` 阈值、`cert_clamp`、MNN、ROI 后处理；核验源/目标内参分别读取，不假设相同。
- 单 pair 保存原始 `gm_cls` 的统计（行和、熵、主峰 vs 次峰质量、最大/均值）；检查显存与推理时间；验证空/出界 anchor 的显式表达。
- 通过后再做 M1；接口未通过只记工程阻塞，不写机制阴性。

### M1（核心因果 pilot：等预算 90 对，两预登记块）
- 样本：`pair_id` hash 分层固定：7Scenes 每 scene 4 对（28，场景内 hash 交替 2/2 分 B0/B1），ScanNet 每 scene 2 对（62，每 scene 1/1 分 B0/B1），共 90；两互斥块各 45 对、各覆盖全部 38 scene。
- F 因子臂（同源前向/同 certainty/null/温度/query/anchor/提案/种子/优化步数/fine 调用预算/连续求解器）：
  - F00 = 主峰邻域提案 + 主峰对应证据（现有主峰压缩基线）；
  - F10 = 完整分布提案 + 主峰对应证据；
  - F01 = 主峰邻域提案 + 完整分布证据；
  - F11 = 完整分布提案 + 完整分布证据（本方法 MP-RoMa-Pose）；
  - F-shuffle = 保留主峰邻域/certainty/每行概率质量与熵，打乱非主峰空间位置后走 F11。
  所有臂不用 confidence/MNN/ROI/inlier 阈值；合法固定预算采样/优化选择允许；每候选/每 induced flow fine refiner 分别重跑，不得搬用主峰残差；源内参 Ks、目标内参 Kt 分别读取或全臂用同一冻结内参预测，不能假设相等。
- 指标：统一 v2 `eval_ours_pair`（两库逐 scene 宏平均 RR/RRE/RTE/bad_pose、无效数、净 lost/gain、IR/FMR 若输出对应、完整端到端耗时/显存）；B0/B1 分别报告，不能只看合计或删难 pair。
- 成功判据（实验资源决策，不是方法内部阈值）：F11 相对 F00/F10/F01 在 B0/B1 方向一致，7Scenes 与 ScanNet macro RR 提升且 bad_pose 不增，F-shuffle 不保留收益，等预算成立。任一 kill（等预算无收益、仅单库、置乱相近、需调温度/null、只靠增加提案/精修）停止并记录负结果，不扫参追分。

### M1b（P 备选 pilot，按 Codex 修正；只作条件备选）
- 臂：P0 one-shot 合法初姿直接输出；P-fixed 固定 T0 渲染但同匹配调用/求解预算重复匹配；P-update 固定两轮 更新渲染→重匹配→连续求解；P-last 直接输出 P-update 最后一轮不经父子选择器；另做恒等投影对应审计（u_i=π(Ks T_k q_i)，仅诊断自证风险）。
- 父子候选必须用共同固定证据（固定原生目标视角一次匹配分布、固定原目标点集/归一化/null 规则）比较；不得用各轮自身残差横比或宣称不退化保证。若坚持自身残差可比/父候选保留保证不退化版本则 ABANDON。
- 继续：P-update 完整 90 对同时优于 P0 与 P-fixed，收益体现在 v2 pose 而非内部残差；kill：更新视角不优于固定视角重复调用、内部残差降而 RR/bad 恶化、收益依赖变化支持集/fresh certainty/孔洞填充点、只有按 GT 挑初姿好子集才成立。
- 已知归属：ReFineR training-free 且已比较连续两次 MatchAnything（Table 3 VI）；本项只作工程迁移 pilot，不宣称首次免训练重渲染匹配；若与既有基线等价则合并。

### M2（条件通过后：机制消融）
- 仅当 M1 过：分离 (a) 完整分布似然 vs 仅多峰提案；(b) 多峰 anchor 数/query 预算固定阶梯；(c) null/certainty/温度固定敏感性（只作稳健性报告，不调参选优）；(d) 是否输出对应及 IR/FMR 定义；(e) source/target resize/归一化、深度条件图像素映射、内参独立读取。
- 每项在固定子集与另一留出块上做，避免用全量调参。

### M3（条件通过后：全量 7Scenes/ScanNet 评测）
- 7Scenes test2629、ScanNet test551 统一 v2（`eval_agreement_v2.py`），与 base TGT_CONF_ADAP_V2、FreeReg DA3+prune B/raw 参照；报告 RR/RRE/RTE/bad/耗时/失败分布；不测试 RGBDv2/TUM/12Scenes。
- 若 M3 未过双数据集退出条件：保持默认 base，不替换；记录负结果。

## 2. Hyperparameter/budget 预注册（pilot 前冻结）
- MatchAnything 模型权重/版本、img_resize、输入图像分辨率/深度归一化方式固定（对应旧严格设置；不读目标 RGB）。
- `gm_cls` 完整/采样预算: query 数、每 query anchor 数/质量分位采样固定预算（非阈值）；空/出界处理、certainty 滤波器（不使用阈值）冻结。
- null `U`、温度、K 几何核尺度、提案数、fine refiner 轮数、EM/求解轮数、种子全部记录；不在测试集上调参；若因接口必需改动则预注册后重跑全部臂。
- 计时口径：含匹配器前向、fine refiner、提案、求解与后处理；单对延迟与并行吞吐分开；显存峰值记录。

## 3. Code / 产物约定
- 新实验代码目录：`experiments/freereg_mproma/`（开始实现时从 `FreeReg/pipeline` 复制一份再修改，先提交 Codex 代码评审；不修改 `FreeReg/pipeline` 原文件）。
- 模型结构图：`idea-stage/figures/mproma_flow.png`。
- 运行记录：JSON/JSONL 保存原张量摘要、配置、耗时；离线评测统一 `eval_agreement_v2.py`；结果写入 `refine-logs/EXPERIMENT_TRACKER.md` / `实验树.md` / `idea-stage/IDEA_REPORT.md`。
- 依赖新增权重/源码需在实施前记录下载来源/哈希/许可/与评测集重叠；当前无新增下载依赖（MatchAnything-RoMa 本地已有）。

---

# EXPERIMENT PLAN 追加（2026-12-20，实例场分支）

> 对应提案：`refine-logs/FINAL_PROPOSAL.md`（2026-12-20 节）；当前已执行 Pilot 1 ②（NO-GO，结果见 `idea-stage/INSTANCE_FIELD_PILOT_RESULTS_20261220.md`）；本计划主要为下一候选 ⑥ ICEF 的最小可证伪 pilot，执行前需独立流程图与 Codex 评审。

## M0（已完成）② 有向遮挡所有权 pilot
- 固定样本 7S dev56 + SN RULE PICF-P1-20261220 16 distinct scenes；raw SAM3 forward_grounding 无项目阈值、same-query signed boundary、固定 source 分母；GT 仅 offline；unit tests 5/5；结果 7S occ_dir RR .2857/AUC .5669 vs combined .5000/.8685，SN .3750/.4063 vs .5625/.8972；GT observability 不优于 undirected/DA3-only/shuffled；kill 成立。
- 输出：`output/freereg_instancefield/pilot_results.json`；`texture_premise_diag.json`；`experiments/freereg_instancefield/`。

## M1（下一最小 pilot，待执行）⑥ 实例相关深度误差场 ICEF
- 前提诊断（GT offline only）：在固定 pilot 源帧上比较 DA3 log-depth error 在 raw SAM3 软实例组 vs 面积/边界复杂度匹配空间伪分组 vs SLIC 伪分组的组内相关/方差解释率；不通过则停止。
- 候选评价：冻结 14-slot bank；臂 = 独立噪声 Σ0 / 真实实例相关 Σreal / 空间分区 Σspatial / 实例匹配伪分组 Σpseudo / 现有 combined+D5+normal_dot+edge_cd+rot+nn / 固定融合规则；统一固定源支持分母/共同观测集；per dataset scene-macro RR/RRE/RTE/bad_pose、within-pair AUC（NA披露）、paired repairs/regressions + scene bootstrap CI、控制旧通道+supports 的 offline conditional residual。
- 预注册冻结：软分组构造/rank、τ/Σ0、残差/缺失/支持定义、固定种子、prompt 表；不按 pilot 调参；不写默认。
- Kill：真实分组不胜伪分组/空间分区；收益仅来自全局降权/方差膨胀/放宽位姿；需按数据集调 τ/Σ0；控制旧通道无增量；RRE/RTE/bad_pose 恶化。
- 成本上限：先 72 对机制 pilot；若批准再全量 7S2629/SN551 固定协议确认（预算与 FPS 单独披露）。

## M2（备选未启动）④ 对象布局复合势 proposal
- 仅 ⑥ 或 ① 有正信号后或另评审后启动；14 槽 budget 保留 anchor+原 bank 前9、末4新 proposal；臂=整场密度/真实对象复合势/伪分区复合势/等时间结构 proposal；须证明不可分对象间项、真实>伪分组、同预算/同时间。



### 2026-12-20 追加修订（research-review `01a293e5-0c34-74b0-b789-9d1e176002c6`）
- Pilot 1 ② 判 ABANDON；控制变换 bug 已修+单测+重跑；候选级负结果不变，observability/GT-depth 以 `output/freereg_instancefield/pilot_results.json` 新版为准。
- M1 ⑥ 进入候选实验前必须依次完成：逐 query 低分辨率 soft membership 存储/置换复制重复计票测试；离线 DA3-vs-GT log-depth error 组内相关性前提（scene/frame 聚合，失败停止）；固定 `diag(C)=1`, `Σ_ρ=σ²[(1−ρ)I+ρC]`, ρ∈{0,1/2}（主1/2），`Δℓ_corr`；完整对照（对角/全局偏置/空间平滑/DA3几何/行置换 PCP^T）；**统一缺失观测数学处理与空支持/删点压力测试（未完成前 ⑥ 候选选择仍 NO-GO）**；预注册常数不按 GT/数据集调；全任务指标/固定分母。


---

## 2026-12-21 方向修订：⑥ ICEF 被用户否决，新 IABEF 最小 pilot 计划（待实现前单测/代码评审；尚未运行）

### M0 已否决/保留历史
- ② 有向遮挡所有权：Pilot 1 NO-GO/ABANDON（固定 72 对；7S .2857/AUC .5669 vs combined .5000/.8685；SN .3750/.4063 vs .5625/.8972；默认未改）。
- ⑥ 实例相关深度误差场：用户否决（“太麻烦、动机很奇怪”）；不实现、不作为待跑 M1；仅保留旧草案 `INSTANCE_FIELD_NEXT_PROPOSAL_20261220.md` 记录。

### M1 新方向：IABEF（实例面积平衡证据场）最小 pilot（待单测+评审后运行）
- **样本/冻结**：固定 72 对（7S canonical dev56 + ScanNet RULE PICF-P1-20261220 16 distinct scenes）；冻结 14 槽 bank；默认不改；GT 仅 offline evaluator/controls。
- **源场**：冻结 SAM3 raw forward_grounding（20×200，无过滤/无阈值）；源粗网格 `A_k=Σ m_k`；`r_k=c_k m_k/(A_k+ε)`；`b=max_k r_k`；`b̃=(b+δ)/(mean_valid(b)+δ)`；`w_inst=0.5*b̃+0.5`；δ/ε 固定；开跑前 lock 表（有效源域/面积单位/插值/置信度/z轴/并列/种子）。
- **新通道契约**：`w_t_new=q_t·B[M·w_inst](x_t)`；原 `dot_t`/除法稳定项/空支持返回值不变；`normal_dot_area=Σ w_t_new dot_t/Σ w_t_new`；**`w_inst≡1` 必须分数+选择精确复现冻结 normal_dot**；固定源分母对照 `Σ w_t_new dot_t/M_src` 同均匀权版。
- **臂**：均匀权（精确冻结 normal_dot）；先验无面积 objectness `max_k c_k m_k`；面积权重 α=0.5 mix；固定源分母面积/均匀；空间移位/置换伪 mask；面积匹配几何伪分区；纯权重（仅报告）；SAM3 query/prompt 重复/嵌套/软缩放压力；空支持/删点压力（同规则比较，不要求任意删点不升分）；候选=冻结组合仅替换 normal_dot（d5=3,n=4,e=2,r=2,nn=1），同时单通道。
- **指标/决策**：per-dataset scene-macro selected RR 主终点；scene 宏 repairs/regressions + bootstrap 95% CI；per-scene AUC（NA 披露）；全 pose-valid RRE/RTE；bad_pose 保留失败对；top1 RR；offline conditional residual；含 SAM3 完整流程 FPS + 缓存单列。GO 需两数据集 ΔRR>0 且胜全部对照、各自 95% CI 下界>0；点估计>0但CI含0判 INCONCLUSIVE；任一 ΔRR≤0/对照不胜/只在空支持或单数据集/RRE-RTE-bad 明确恶化/需调参→NO-GO。
- **评审**：Codex session `01a29659-f4ad-78a3-afaa-34075c2180d0` ACCEPT WITH FIXES；2 CRITICAL+3 MAJOR 已修入 `INSTANCE_FIELD_DIRECTION_REVISION_20261221.md` §8；流程图 `idea-stage/figures/instance_measure_field_flow.png`；不先跑 GPU，待只读单测与代码评审。


### 2026-12-21 IABEF M1 执行结果（已运行；NO-GO）
- 固定 72 对 frozen 14-slot bank；uniform=冻结 normal_dot 精确复现（maxabs=0，最终选择一致），grid pseudo 用全部4000 query面积/置信度配对（n_placed=4000/帧，valid面积误差中位1.5%）；soft-mask 缩放/平移/嵌套/近零压力单测通过；删点 rand/lowdot/block/empty 动态/固定分母 pressure 均输出。
- 主终点 `combined_replace_normal_dot_area`：7S RR .5000 vs uniform .5000（Δ0 CI[−.0536,+.0536]）vs spatial .5000（Δ0）；SN RR .6875 vs uniform .5625（Δ+.125 CI[0,+.3125]）vs spatial .6875（Δ0）。fixed-denom area vs uniform-fixed RR差0（7S .4464/=，SN .3125/=）。无面积 objectness/单通道亦无一致增量。
- 预注册 GO 条件不满足且 KILL 触发（任一数据集 ΔRR≤0/未胜关键对照）→ **NO-GO**；默认未改，不再调参；详细结果 `idea-stage/INSTANCE_FIELD_IABEF_RESULTS_20261221.md`。


---

## 2026-12-21 方案计划：SSCOF 人类观察架构（run `instance-observation-20261221`；未执行）
> 对应 `refine-logs/FINAL_PROPOSAL.md` 2026-12-21 节；IABEF 已 NO-GO 停止；本轮只立架构流程与可证伪计划，不实现模块/公式/不运行新实验；默认冻结。

### M0 观察审计（先做，只读/不写评分头/不发新损失）
- 样本：固定 72 对（7S dev56 + SN16 distinct scenes）作设计筛查；另设未参与设计确认集/全量 7S2629/SN551 后续复核；不挑易样、不删无承载面/重复/遮挡难例；GT 仅离线在输出封存后。
- 源侧观察卡：RGB+DA3（+固定prompt raw SAM3 mask，无阈值）→ 重力/承载面卡（observed vs inferred，scale/uncertainty/failure type）、承载面上可见物体占位卡（visible footprint/height/centroid/axis/关系；不称完整物体）。
- 目标侧观察卡：无色点云 → 几何支撑面、承载面上高度/占据峰（无目标语义/ID；split/merge 证据；空洞/未观测 unknown；无自由空间断言）。
- 审计内容：重采样/不同 seed/深度扰动/mask split-merge 下卡片与最终选姿稳定性；覆盖率/失败类型（无承载面、重复家具、遮挡、低纹理/DA3偏差）；同一像素/点证据归属固定不重复计票；只检查实际生成/选中的结果，不算 oracle 上界。记录每个观察/节点/点数/预算/延迟。
- 通过条件（预注册）：观察卡可重复提取、能区分正确/错误候选的支撑/占位/可见性解释信号；否则回设计层改观察流程，不进入 M1。

### M1 等预算/等槽架构对照（固定原72对设计；确认集/全量按预注册）
- 臂：① 结构基线（冻结 D1-D3/StructBank-MEV）；② 普通几何图（同节点属性/输入，不按承载面关系组织）；③ 承载星座 C；④ C+解释账本 D；⑤ C+D+固定一轮复看 E；⑥ 等成本随机/均匀复看；另加承载归属打乱对照、等规模伪分组；latency-matched 结构基线。
- 控制：节点数/点数/观察预算/候选槽数/复看次数/计算时间固定；D/E 使用同一 bank；C 的生成贡献用独立等槽预算验证，不能在只重排旧候选时宣称新对应机制；无承载面场景同一流程保留结构路径，不按场景标签切换/删样。
- 预注册指标：AGENTS v2 协议 per-dataset scene-macro RR（主终点）、全部 pose-valid pair RRE/RTE、bad_pose、有效输出率；有真实对应才报告 IR/FMR；端到端 FPS/P95 含基础模型，缓存单列；不做 oracle 上界。
- 预注册 KILL/GO：最小有意义收益=两数据集 scene-macro RR 均 ≥ +0.01 且净修复>0（确认集同规则）；首轮 FPS ≥ 基线80% 并公布绝对值。确认集承载星座相对普通图收益置信上界未达到最小要求且无稳定性/速度补偿→停止承载星座主张；账本不改变决策→删除；复看不优于等成本随机/均匀复看→删除；区间过宽仅判证据不足；不把几何自洽当配准成功。
- 顺序：先观察审计再进入 C/D/E；重复/对称置换作为 C 基础能力优先；遮挡关系只保留可见表面支撑版本，后置不同时扩两套完整架构；模块/公式在 M0/M1 通过后填写。
- **M0 执行结果（2026-12-21；朴素布局卡 NO-GO）**：`experiments/freereg_objlayout/{source_owner_cards.py,objlayout_probe.py,test_objlayout_units.py}` 实现完成；Codex round1/2 REJECT→修复→round3 **ACCEPT WITH FIXES**（2 MINOR 已修并加回归）；单测 10/10 PASS；冻结 SAM3 63 帧 owner 缓存 97.6s（仅推理）；smoke 2 对 0.77s；全量固定 72 对 8.83s（无跳过/无空云）；默认未改。
  - 主终点：7S selected RR 0.1429–0.2500（基线 .500，rep-reg 0–2/14–21），SN 0.2500–0.5000（基线 .5625，rep-reg 0–2/2–5）；GT vs near control 距离差 ~0.0005–0.0013（winNear .588/.635），AUC 7S ~.49–.54；seed argmin 一致率 .580/.594；SAM3 vs 几何源对照无一致收益。**判定：该“原始 SAM3 top-mass 卡 + 几何聚类卡 + 对称最近质心”构建 NO-GO，不进入 M1**；只否证实现，不否证 SSCOF 架构。
  - 诊断：源 top-mass 多为大片背景/非物体，目标 kmeans/voxel 无承载/重力/占据结构，跨侧尺度/拓扑不匹配；对称最近质心对 ±3°/±5cm 近位姿不敏感；缺一对一部分可见对应/解释账本。详细结果 `idea-stage/SSCOF_M0_LAYOUT_AUDIT_RESULTS_20261221.md`。
  - **输出封存及其余稳定性检查（深度扰动/mask split-merge、重复节点不重复计票的端到端压力）仍未执行（标记待完成）**；本轮因主观察信号不成立不扩展机制；下一步需先做承载参照/重力/占据峰对象级观察并验证近位姿敏感性；默认冻结未改。


## 2026-12-21 后续对照：M_raw5_geomx2 归因 + ScanNet full 551（已执行）
- 研究动机：7S full 中预注册主等权跨表示对照 M_dual_avg (.4872) 未达标，达标的是次要加权变体 M_dual（几何总权重 12，raw/fill 各半）；需检验收益是否只是几何权重×2，并固定评测 ScanNet full 551。
- 预注册四格（pool_unique 主比较）：geom 总权重 6 = M_raw5(仅 raw)/M_dual_avg(raw+fill 各半)；geom 总权重 12 = M_raw5_geomx2(仅 raw, 3zD5+8zraw.nd+4zraw.edge+2zrot+1znn)/M_dual(raw+fill 各半)。全部 7 公式×3 集合、相对 default/DA3/raw 完整差值、四格 paired 差值；不对称显著/不把辅助比较当门槛；不调参/不删样本/不改默认。
- 实现/隔离：`experiments/freereg_multirep/`；`build_inference_manifests.py` 生成无 GT pose 的白名单推理 manifest（Phase1/reuse 只读）；`build_allrep_metrics.py` 重建两份 GT-only 缓存；`--dataset {7scenes,scannet}`、`--reuse-evidence`（默认输出 `_control.json`，拒绝覆盖输入；旧 6×3 完整断言不变）；`allow_nan=False`、严格 join/provenance。
- 计划/图/结果：`idea-stage/MULTIREP_CONTROL_SCANNET_PLAN_20261221.md`、`idea-stage/figures/multirep_control_scannet_flow.png`、`idea-stage/D1E_CONTROL_SCANNET_RESULTS_20261221.md`。评审：设计 `01a298a2-...` ACCEPT WITH FIXES；代码 round1 `01a298aa-...` REJECT→全修；round2 `01a298b5-...` ACCEPT WITH FIXES（仅 1 MINOR 文档候选数已修）。
- 结果摘要：7S pool_unique M_dual .542424 vs M_raw5_geomx2 .528249（RR +.014174，RRE mean −1.3619°，RTE mean −.0195m，bad −40；paired 91/49）；ScanNet pool_unique M_dual .732451 vs default .707939 / DA3 .621788 / raw .524640（RRE mean 4.6051 vs default 4.6781；RTE .1300 vs .1422；bad 224 vs 253；checks 全 True），但 ScanNet M_raw5_geomx2 RR .740977 略高且误差更差（RRE mean 5.0481）。完整表见结果文档。



---

## 2026-12-22 计划：D4-PriorFusion（run `d4-prior-fusion-20261222`，评审修订）
- 代码目录（待实现）：`experiments/freereg_d4prior/`（复制 `pipeline/`）；图 `idea-stage/figures/d4_prior_fusion_flow.png`；计划 `idea-stage/D4_PRIOR_FUSION_PLAN_20261222.md`。
- M0：单测（仅双场加载、无额外场/M_dual、D5 单选择、prior 仅 DE 初始化、法向/FFT 符号合成、SE3、无截断/去重、确定性）+ 固定 6 对 smoke（BASE/EXP/MAIN）+ 计时/RSS/FFT 栅格；`D4_DEV28`（val322 每 scene按 sha256(pair_id) 最小 4 对共 28，预注册文件 sha；仅工程/明显无效止损）。
- M1：`7scenes_val_subset300_overlap50`（322 对）六臂：
  - `D4_BASE`（seeds=(0,1) 随机 init，D5）
  - `D4_EXP`（seeds=(0,1,2,3) 随机 init，D5）
  - `D4_INIT_RAND`（EXP + 同 30 槽位随机位姿初始化，同预算对照）
  - `D4_PRIOR_NOROT`（随机旋转 + 相同 FFT 平移峰初始化，同槽位；rotation_opt=False）
  - `D4_PRIOR_NOFFT`（正常法向先验旋转 + 固定随机平移初始化，同槽位；不依赖 corr 排序）
  - `D4_MAIN`（完整 SP 先验初始化 + D4 搜索/精修/Stage2 + D5 唯一最终选择）
  统一 evaluator、固定 322 分母、不删 pair。GO/KILL（严格合取，详计划 §5.2）：完整性通过；MAIN vs INIT_RAND RR 严格↑且 RRE/RTE mean+median、bad_total 不劣；MAIN vs BASE RR 严格↑且指标不劣；MAIN vs EXP RR 不低且至少一误差指标严格改善；成本门 MAIN 中位端到端 wall ≤2.0× EXP。失败不调参/不改默认/只报负结果。
- M2（仅 M1 GO 后冻结常数）：固定 test 7Scenes2629 / ScanNet551 / RGBD-v2 231 统一 AGENTS v2 pose-only evaluator、固定分母、GT 离线；门：RR > DA3（7S .5165937284327083；SN .6217875911477679；RGBD > max .6330456201928211/.6261609993765522）、RRE/RTE mean/median、bad rate/total 不劣 default、valid 不减、0 失败；未过如实报告，不调参/不删样本/不改默认。
