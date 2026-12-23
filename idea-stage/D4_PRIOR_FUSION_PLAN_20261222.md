# D4-PriorFusion 研究计划（2026-12-22，Codex 评审后修订版）：把 SP 先验内化为 D4 初始化，保留统一 D4/D5 与原始双结构场

## 0. 研究动机（用户要求）

当前 `E2E-DensePool-Mdual` 架构被历史实验叠成四路候选（anchor/d4/sp_raw/sp_filled）、两套额外稠密结构场（`dense_source_grid`、`raw_target_field`）、7 个证据通道与 M_dual 固定权重，复杂而难以解释。用户要求：
- **把 SP 的优势融入到 D4 里面**；独立拆出一条 SP 分支做候选提供没有必要；
- 删除只为生成少量候选的两个额外稠密结构场；
- 删除额外评分/证据通道和多权重分配；
- **扩大 D4 的搜索范围，仍然由 D5 做评分选择器**。

核心假设（H-D4Prior）：
> SP 的有效部分是结构先验假设生成（法向分布旋转假设 + 法向条件化 3D 结构密度相关平移峰），而不是独立候选分支、私有表示或独立最终评分。若这些先验**只作为 D4 Stage-1 差分进化的初始化姿态**注入 D4，所有候选都由同一 `ContinuousObjective` 的 D4 搜索/ICP 提案精修/Stage-2 搜索产生、只由冻结 D5 复合连续似然做最终 argmax，则可在保持原本两个结构场和训练无关约束的前提下，简化架构并可能扩大有效搜索覆盖。

**称谓边界**：D5 是唯一**最终**选择器；D4 搜索内部仍使用 Objective 评分与相关峰/初始化排序，这是搜索机制而不是另一个最终选择器。D4_BASE 是 TF-Global v2 原默认 D4/D5 参考，不等于当前项目默认 `config/d1d_default.yaml`（当前默认是五通道 StructBank-MEV），三者必须分别命名、分别报告。

## 1. 统一表示契约：只剩原本的两个结构场

所有步骤只读取 TF-Global v2 原本两个结构缓存：

| 符号 | 缓存路径 | 内容 |
|---|---|---|
| 源结构场 `S_s` | `base/structural_cache/src/<image>.npz`（`point_cache_2500` 约定） | D1-D3 后 `P_s, NP_s, wP_s`（2500 点缓存） |
| 目标结构场 `S_t` | `base/structural_cache/tgt_conf_adap_v2/<cloud>.npz`（`filled_target_field` 约定） | 目标渲染填洞深度 → D1-D3 → 2500 点 `P_t, NP_t, wP_t` |

明确删除/不加载：`dense_source_grid`、`raw_target_field`、`FixedSourceViewObjective` 的 raw/fill 通道、独立 `sp_raw/sp_filled` 候选流、`rot/nn` 证据通道、M_dual zscore/权重、独立 anchor 流（identity 仍作为 D4/D5 候选）。SP 先验的 FFT 体素栅格只是**在两个缓存上用临时计算栅格做互相关**，不是第三套结构场/不在输出或选择中保留。

**数值契约（必须先验证）**：
- 所有结构点/法向/权重来自上述两缓存；坐标采用原 D4/D5 方向约定（`T_i2c` 源相机→目标云系），evaluator 内部逆变换不变；M0 用已知刚体合成/smoke 校验 FFT 平移符号与旋转方向。
- 法向：有限、单位化；零/非有限法向从先验采样中排除；先验模块使用**确定性的朝相机法向朝向规范化**（若点坐标在各自相机系，则翻转使 `n·p <= 0`，避免法向正负极性使旋转平方核与 FFT 有符号核/ D5 有符号项不一致；M0 先验证缓存坐标系与朝向，如坐标系不同再按同一几何规则定义并记录），但**不修改冻结 D4/D5 使用的缓存权重/法向语义**。
- 权重：FFT 先验使用本地非负权重 `clip(w,0)` 并按其总和归一化（零质量退化显式报错/记录）；冻结 D5 的数值约定/负权重语义保持不变，不做隐式替换。
- dtype/随机流/更新模式显式冻结：主实现采用 float64 缓存输入（与 D4 默认调用一致）并记录 Python/NumPy/SciPy；`seeds`、`sigmas`、`popsize`、`maxiter`、`stage2_top` 与初始化 RNG 全部固定记录；D4 搜索内部相关峰/初始化顺序与 ND 数值用单元测试锁定。

## 2. D4-PriorFusion 推理流程

### 2.1 先验假设生成（只作为 D4 初始化输入）

沿用现有 SP 冻结常量，不按数据集调整：
1. `normal_prior_rotations`：从 `S_s/S_t` 有效单位法向均匀抽 `NORMAL_SAMPLES=200`（固定 `seed=0`、独立流）；`N_ROT_STARTS=64` 个固定随机 SO(3) 起点；连续核 `K(R)=Σ exp(κ·((R n_s)·n_t)^2 − 1)`，`κ=10.0`，`NORMAL_MAXITER=60` 步梯度上升 → 64 个旋转 `R`。
2. `correlation_peaks`：对每个 `R`，用 `S_s/S_t` 缓存点、法向与该本地归一化权重做 `CORR_VOXEL=0.10 m` 三线性 splat + `CORR_SMOOTH=0.8` 体素零延拓高斯平滑；似然 `C(t)=corr(ρ_s,ρ_t)+CORR_NORMAL_W(2.0)·Σ_k corr(ρ_s n_s,k, ρ_t n_t,k)`；平移盒 `±CORR_TRANS_BOUND=2.0 m`；每旋转用连续软多样性 `CORR_DIVERSITY_SCALE=0.10 m` 取 `CORR_PEAKS=8` 个平移峰 → 最多 512 个 `(R,t)` 先验位姿。
3. 先验位姿转换为 D4 的 `x=[rotvec(R), t]`；**不做独立先验候选池、不做先验专属 ICP 精修、不设 5/4/4 配额、不把 prior 直接送入 D5**。

### 2.2 D4 统一搜索（先验只作初始种群；扩大 restart 预算）

主配置：
- 全局 DE：`seeds=(0,1,2,3)`（由默认 2 个增加为 4 个；每个 seed×2 sigma 共 8 个 DE 运行；搜索域仍为 SO(3)×[-2,2]^3，扩大的是 restart/尝试预算而非物理域），`sigmas=(0.20,0.12)`，`maxiter=35, popsize=10, trans_bound=2.0`，rigid SE(3)，不开 scale。
- **初始化注入**：现有 `solve_continuous` 每个 DE run 初始种群有 `popsize_eff=popsize*6=60` 个个体（第 0 个 identity，其余均匀随机 + 少量近零扰动）。新实现按固定规则把大部分（预注册 `INIT_PRIOR_SLOTS=30`/run，剩余仍随机）初始化槽位替换为结构先验 `x`：
  - 把最多 512 个先验按 `rot_idx→peak_idx` 确定性顺序展开；
  - 跨 8 个 DE 运行按访问顺序 round-robin 分配（不按 GT/不按数据集；相关峰选择已在每旋转软多样性内完成，不再额外按 corr 排名截断）；
  - 平移按现有 DE bounds 裁剪后放入 `init`，保留 identity/随机个体比例；
  - `D4_INIT_RAND` 对照用同数量槽位、同随机流填入从同一参数盒均匀抽样的随机位姿；
  - `D4_PRIOR_NOROT` 用 `rotation_opt=False` 的随机旋转 + 相同 FFT 平移峰，同槽位/预算；
  - `D4_PRIOR_NOFFT` 用正常法向先验旋转 + 固定随机平移（每旋转同数量、固定 seed；不依赖 corr 分数排序/并列）同槽位/预算。
- 每个 DE 运行输出：DE 最优 raw 解 + 加权 ICP/Umeyama proposal 精修解（`refine_iters=25`；说明这是加权提案精修，不保证 ContinuousObjective 单调提升）。
- Stage 2：对 unified 候选池（identity + 各 DE raw/refined）按 D4 sel 分取 top `stage2_top=4`，固定旋转做 3D 平移 DE（`stage2_maxiter=25, stage2_popsize=10`）；所有候选在池内按数值去重（`rtol=0, atol=1e-9`, 首次保留）；候选总数默认/主配置去重前最多 `13 / 21`（BASE/EXP 与 MAIN 同为 21；先验不新增候选槽数，只改变 DE 初始化与搜索结果），不再用 `n_cand_top=20` 截断候选池，D5 在所有唯一候选上选择。
- 所有候选均由 D4 的统一流程产生；没有独立 SP 分支/来源流/配额/专属精修。

### 2.3 D5 唯一最终选择器

冻结 D5 复合连续似然（与 TF-Global v2 同参数，不改）：

```text
s_sel(T)    = ContinuousObjective(n_eval=400,w_exp=2.0,w_floor=0.0).score(T; sg=0.15, st=0.40)
s_search(T) = ContinuousObjective(n_eval=350,w_exp=1.0,w_floor=0.3).score(T; sg=0.15, st=0.40)
D5(T)       = s_sel(T) + 0.05 * s_search(T)
```

对 D4 完整唯一候选集逐候选计算 D5；`argmax` 取第一个最大（候选顺序 identity → DE(raw/refined 按 seed/sigma) → Stage2），输出该候选**原始 `T_i2c`**，不做选中后精修；无 M_dual、无 7 通道 zscore、无固定权重。

## 3. 代号映射（同时登记到 IDEA_REPORT）

| 代号 | 含义 |
|---|---|
| `D4_BASE` | TF-Global v2 原默认 D4/D5（两原始结构场，`seeds=(0,1)` 随机 DE 初始化，无 prior，D5） |
| `D4_EXP` | 仅扩大 restart 预算：`seeds=(0,1,2,3)` 随机 DE 初始化，无 prior，D5 |
| `D4_INIT_RAND` | `D4_EXP` + 相同 `INIT_PRIOR_SLOTS` 槽位填入均匀随机初始化位姿（同预算/同随机流规则），D5 |
| `D4_PRIOR_NOROT` | `D4_EXP` + 同槽位先验初始化，旋转先验关闭（`rotation_opt=False` 随机旋转替代），FFT 平移峰保留，D5 |
| `D4_PRIOR_NOFFT` | `D4_EXP` + 同槽位先验初始化，法向先验旋转保留，FFT 平移替换为固定随机盒内平移（同 seed/同槽位，不依赖 corr 排序），D5 |
| `D4_MAIN` | `D4_EXP` + 同槽位完整 SP 先验初始化（法向先验旋转 + FFT 相关平移峰）+ 统一 D4 搜索/精修/Stage2 + D5 唯一最终选择 |
| `D4_DEV28` | 从 val322 按固定 hash 规则预注册的 28 对工程检查子集（仅工程/Pilot sanity，不作统计确认） |
| `DENSE_MDUAL_REF` | 历史 `E2E-DensePool-Mdual` 四流+7通道对照（只读历史文档，不进入新架构/不加载额外场） |

## 4. 实现、图与约束

- 新实验目录：`experiments/freereg_d4prior/`（从 `pipeline/` 复制；所有实现仅在此目录）
- 计划文件：`d4prior_common.py`（输入解析、双缓存读取/指纹、先验初始化注入、D4 搜索/ICP/Stage2、D5 唯一选择）、`run_pose_d4prior.py`（单 pair 端到端写出单个 T；原子 per-pair 文件；续跑/complete/subset/error 契约）、`eval_d4prior.py`（独立 GT evaluator，固定分母/统一 AGENTS v2）、`test_d4prior_units.py`（双场加载禁止额外场、D5 单选择、prior 仅初始化、法向/FFT 符号合成测试、SE3/去重/失败/续跑/确定性）
- 流程图：`idea-stage/figures/d4_prior_fusion_flow.png`（脚本 `draw_d4_prior_fusion_flow.py`），箭头按**实际执行顺序**：prior → DE 初始化（不是 direct D5）→ DE 搜索 → ICP 提案精修 → 候选池+Stage2 → D5 → 输出 → 外部 evaluator。
- 不修改默认 `config/d1d_default.yaml`；不修改旧 experiments 产物；不训练、不读 GT、不使用任务专用权重/RoMa/FreeReg 分支、无硬阈值分类、无数据集特判。

## 5. 预注册实验与 GO/KILL

### 5.1 M0：正确性/接口审计 + 小工程 pilot
1. 单元测试：接口适配（D4 `score_batch/to_x` vs old SP `score_x_batch/x_to_T`；`refine_icp` 返回 4×4 需 `to_x` 转换）；法向单位/零法向/朝向；权重本地归一化不改变 D5；FFT 平移符号与旋转方向用已知刚体合成检查；候选数/去重/无 `n_cand_top` 截断；确定性复跑。
2. 固定 6 对 smoke（同 `E2E` 固定 pair_id）：BASE/EXP/MAIN 运行；记录单 pair 端到端延迟、各阶段耗时、FFT 栅格尺寸/RSS、候选数、先验初始化槽位/入选/最终选中统计；检查 0 错误、0 NaN、输出合法 SE(3)。
3. 预注册 `D4_DEV28`：从 val322 每 scene 取 `sha256(pair_id)` 最小的 4 对（共 28 对，生成独立文件并记录 sha256），只跑 BASE/EXP/MAIN 作**工程与明显无效止损**：若 MAIN 没有任何候选覆盖/输出改善迹象且耗时明显增加，可提前止步不跑完整 322；DEV28 不用于调参/不作统计结论。

### 5.2 M1：开发集 val322 全臂（预注册；不调参）
固定 `output/freereg_coarsepose/manifests/7scenes_val_subset300_overlap50.json`（322 对，7 scene）与 `output/freereg_swapview/d1a_val_confirm/base` caches；运行 `D4_BASE`、`D4_EXP`、`D4_INIT_RAND`、`D4_PRIOR_NOROT`、`D4_PRIOR_NOFFT`、`D4_MAIN`（六臂）统一 evaluator、固定 322 分母、0 删对。

主指标：scene-macro RR；RRE mean/median；RTE mean/median；bad_pose_rate/total；valid pairs；另报告候选覆盖、选中分布、逐 scene/逐 pair 净胜负、配对不确定性（bootstrap/McNemar 仅作说明）。

**预注册 GO/KILL（严格合取，不事后改判）：**
1. 完整性/契约任意失败（缺 pair/错误/非法位姿/读额外场/GT 进选择/改默认）→ NO-GO。
2. **主比较**：`D4_MAIN` 相对 `D4_INIT_RAND`（同搜索预算/同初始化槽位，随机 vs 结构先验）需 `RR` 严格更高，且 RRE mean/median、RTE mean/median、bad_pose_total 均不劣；否则说明结构先验无独立作用 → NO-GO（不靠其他指标置换逃过）。
3. `D4_MAIN` 相对 `D4_BASE` 需 `RR` 严格更高且 RRE/RTE/bad 均不劣；同时相对 `D4_EXP` 需 `RR` 不低且至少一项误差指标严格改善（证明扩大搜索+先验联合有利；否则回到只保留 D4_EXP 的负结果/简化候选）。
4. `D4_PRIOR_NOROT` 与 `D4_PRIOR_NOFFT` 用于归因 FFT 平移峰与法向旋转各自贡献；如主方法通过但子臂显示某组件无作用，记录并在论文/后续设计中去掉该组件（不反过来改主结果）。
5. **可执行成本门**：同机同并发/同 worker 条件下，`D4_MAIN` 单 pair 中位端到端 wall ≤ 2.0× `D4_EXP` 单 pair 中位 wall；若超过先暂停优化计算，不进入 M2（除非后续评审批准预算）。报告含缓存读取输入的文件入口/耗时，不冒充完整 RGB→pose FPS。
6. 所有 `D4_MAIN` 指标须与 `D4_BASE`/`D4_EXP` 一并报告；不把“先验选中比例”“最大 D5 分上升”当作配准收益。

### 5.3 M2：冻结后三数据集全量（仅 M1 GO 后）
冻结 `D4_MAIN` 常数与代码；固定本机 `return-freereg` 环境；统一 evaluator（AGENTS v2 pose-only、固定分母、GT 离线、default/DA3 冻结参考绑定）：
- 7Scenes test `7scenes_test_matchable_overlap50`（2629）
- ScanNet test `scannet_test_matchable_overlap50`（551）
- RGBDScenesV2 test（231）
严格门（保留原目标，不因 pilot 成功而放宽）：
- RR > FreeReg DA3：7S > `.5165937284327083`；SN > `.6217875911477679`；RGBD-v2 > max(l246 `.6261609993765522`, l046 `.6330456201928211`)；
- RRE/RTE mean/median、bad_pose_rate/total 不劣于各数据集冻结默认引用；valid 不减、无零 valid scene；
- 报告 paired 差、per-scene、端到端计时/吞吐。若未过全部，如实报告失败、不调参/不删分母/不改默认。

## 6. 风险、证据与诚实披露

- **最大风险在冻结 D5 本身**：历史记录（`SWAPVIEW_STRUCTURAL_PRIOR_RESULTS_20261219.md`）中旧 SP 联合池相对 D4 的 D5 实际输出胜负约 0/0；且历史 TF-Global v2 D4/D5 7S RR ~`.3286`（非本轮同环境重算）与 DA3 `.5166` 差约 18.8pp。因此“扩大搜索+D4 先验”未必能改善冻结 D5 的实际输出，更不能承诺达标；M0/M1 设计用于尽早证伪。
- **语义边界**：D4_BASE ≠ 当前默认 `StructBank-MEV`（五通道）≠ 历史七通道 `E2E-DensePool-Mdual`。最终对比必须分别列出，不能把 D4_BASE 冒充当前默认；当前默认指标仅从冻结参考读取。
- **稀疏缓存先验有效性**：2500 点来自栅格抽样，非均匀表面采样；filled target 含填洞法向/置信度未入均匀法向采样；两场稀疏性可能使 FFT 峰弱于历史 dense grid。先验有效性是待测假设，不是已证事实。
- **单调性/搜索域**：ICP 是加权提案更新不保证单调；`seeds` 增加只是在相同物理域内增加 restart；Stage2 与候选竞争可能替换旧候选，不能声称候选集合严格扩张或覆盖必不降；报告候选覆盖/损失而非保证。
- **环境/范围**：统一 `return-freereg`（Python 3.8.5 / NumPy 1.23.1 / SciPy 1.9.1）；不混 base Python 3.13 归档；M1 val322 为开发验证（非盲测），历史测试集已反复查看，M2 是冻结后复评，不称独立无偏盲确认。
