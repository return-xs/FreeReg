# SwapView-3L 实现、两轮评审修复与 pilot 结果（2026-12-22，探索性；未达成目标）

## 0. 结论先行

**研究动机**：按用户澄清，互换相机视角观察两侧数据得到 3 个连续似然，而不是泛化 multi-view：`L_native`（原 RGB/pcd 原生结构场）、`L_srcview`（目标点云按 `K_s,T^{-1}` 重渲染到 RGB 视角 vs RGB 原生场）、`L_tgtview`（源 DA3 点云按 `K_t,T` 重渲染到 pcd 视角 vs 目标原生场）。三视图共享连续 Welsch 核、固定查询集合/分母、log 域；D4 真实优化 `J3_search`，D5 用 `J3_sel+J3_search`，无旧 0.05、无 zscore、无 7 通道权重。仍有冻结核参数、权重机制和 `sel/search` 参数，不宣称“无参数/已标定可比”。

**当前结论（v3，第二轮代码评审修复后）**：
1. 19/19 单测 PASS（round3 后新增失败路径回归）；三轮 Codex 评审问题已修复/披露。
2. **所有已评分且 D5 有效的试探（含 D4 拒绝者）已进入 D5 候选池**。修复后 4 对 `SWAP3L_FULL` RR 从 1/4 升至 **2/4**（评审预测一致），仍低于 native D5 top1 **3/4**；7 scene 为 **1/7 vs native 1/7**；56 对首池诊断 native `.3214` vs `D5_3L_INITIAL .2857`。没有显示净 RR 增益。
3. **场景宏平均中位数已按协议重算**：7 scene（每 scene 1 对）macro RRE/RTE median 与 mean 相同：native `6.970° / .1772 m`，`Swap3L_full 5.080° / .1766 m`；56 对 native macro median `5.435° / .1756 m`，`D5_3L_initial 5.516° / .1748 m`（RR 仍低）。4 对只有 chess 一个 scene，旧表 median 口径正确。
4. **失败归因仍不成立**：新 raw/no-fill 原生观测本身已从 native `.75` 降至 `.25`（4对）/.321→.286（56对）；`NEW_NATIVE_LOG_INITIAL` 加交换项之前已退化。因此只能表述为：在这些已见诊断样本与固定预算下，当前实现没有显示相对旧 native D5 的净 RR 增益；失败原因尚未识别，不能否定互换视角机制。
5. **样本披露**：4/7/56 均取自 dev56 已见开发集；4 与 7 共享 `pair_b7c7484b96878b623c9ad1a8`，合计 10 唯一 pair 均历史出现过；非独立/非确认/非全量。
6. **用户“相似区域位置信息”猜想已做诊断**：保留每题查询像素、最近邻、winner point ID 和逐查询响应后，交换视角匹配能给出相似区域位置、连续权重及 soft correspondence；7 对诊断中 GT 的 soft pose 加权残差均小于固定错姿（srcview 7/7: 0.103 vs 0.179 m；tgtview 7/7: 0.095 vs 0.154 m）。但把三视图区域提案作为预算内 D4 候选的 4 对 pilot 仍 RR `.50`（response/shuffle 都 `.50`，uniform `.25`），未超过 native `.75`；仅作为机制/诊断证据，未作为方法成功。

## 1. 两轮评审与修复

### 设计评审（Codex gpt-6-astra max thread `01a29e09-0eea-74e0-9bb6-3c5df1c11669`）
4C/5M/2m：闭合三似然公式、固定分母、不填洞、真实 D4、D5 去 0.05、相机契约、历史负结果、成本与样本披露。已修订方案与实现。

### 代码/结果评审 round1（`review_code_20261222.jsonl`）及修复
- 固定查询分母**不是普适抗隐藏保证**：已加最近邻删除反例单测并更正声明；仅防止分母缩小。
- 单测不足：新增 J3 三视图耦合、交换视图 K_s/K_t、evaluator 逆变换、多尺度历史、全非有限选择器、固定分母反例等；指定错误注入现可被拒绝。
- D4 原 12 次只执行首档：v2 起按尺度分配预算，默认 24 次=两档各 12 个 ±6 轴试探；记录全部接受/拒绝试探、单次耗时与 accepted 检查点。
- 样本独立性表述错误：已全面改标 dev56 已见开发集固定诊断；披露 4/7 共享 pair 与 10 唯一 pair。
- 失败归因混淆：新增 `NEW_NATIVE_LOG_INITIAL` 对照并更正结论。
- 无填洞措辞：仍保留既有 radius=2 splat，准确为“渲染后不做 hole filling”；记录 winner ID 唯一数/哈希、支持域与 splat 半径。
- 全 `-inf` 选择器：不再静默选第一个，返回无有效选择。

### 代码/结果评审 round2（`review_code_round2_20261222.jsonl`）及修复
- **D5 丢弃已评分候选**：已修复。`run_pilot.py` 从每个 refined 的完整 `history` 收集所有探测，所有 `sel/search` J3 有限者进入 D5 候选池；接受/拒绝都保留，并按 T 去重；`D4_3L_REFINED_L3` 也覆盖精修 probing 池。4 对 v3 RR 由 1/4 升至 2/4。
- **场景宏平均中位数**：已用 `summarize_pilot.py` 按协议逐 scene 求 mean/median 后等权宏平均；修正 7 scene 与 56 对表格。
- **无效选择评测**：None 选择统一记为 `RR=0, pose_valid=False, bad_pose=True`，不漏 fail pair。
- **数学措辞**：明确 D5 是等权对称复合、未实现自适应可靠性分配，[0,1] 不证明三似然标定可比；空观测返回 `-inf`，但全零结构权重在 search floor=.3 下为有限低分（sel floor=0 可为 -inf）。
- **成本/版本**：`n_d1d3_total` 与 `n_render_total` 显式记录；v3 实际每对 `n_eval_full=37`（13 initial+24 probe）、baseline `n_render=75`/`n_d1d3=76`（含原生初始化）；v3 并发运行时：4对 `eval_seconds` 57.3–65.2s（wall 69.5–78.3s），7对 51.5–70.4s（wall 67.2–82.0s），region 56.8–63.4s（非 FPS，受并行负载影响）。VERSION=`swapview_3l_v3_20261222`。
- **区域位置提案**：按用户猜想与评审建议实现 `view_soft_proposal` / `region_diag.py` 及控制实验（见 §4）。

### 代码/结果评审 round3（`review_code_round3_20261222.jsonl`）及修复
- round2 两项 MAJOR 经复审确认闭合（552 次 probe 无遗漏有效候选，362 条已选位姿指标独立重算一致）。
- **失败路径 MAJOR**：`summarize_pilot.py` 曾过滤 error 行导致缩小分母——已改为按预期 pair 集合/固定分母保留出错/缺失行为失败，报告 `n_errors`；新增 `summarize_rows` 反例测试。
- **空交换视图 MAJOR**：`view_soft_proposal` 与 `region_diag` 在空观测/无效最近邻索引下曾可能 IndexError——已加 guard，返回 `valid=False/reason=empty_swap_observation`，继续其余搜索；新增 180° 空视图回归测试。
- **区域对照叙事纠正**：`shuffle` 16 个提案全部被 D4 拒绝；相对各自起点，response/uniform/shuffle 的 J3 改善提案 7/16、3/16、0/16，D5 改善 8/16、4/16、0/16，接受 4/16、2/16、0/16。位置配对在提案评分上有信号，但被拒绝机制挡住而未转为净 RR 增益；0.103 vs 0.179m 是条件于候选位姿的 soft-pose 拟合残差，不是 GT 对应误差或定位准确率。
- **成本范围更正**：v3 baseline 4 对 eval_seconds 57.3–65.2s（wall 69.5–78.3s），7 对 51.5–70.4s（wall 67.2–82.0s）；region 4 对 eval 56.8–63.4s。渲染/D1–D3：baseline 75/76，region 77/78；不含 DA3/缓存生产，不是端到端 FPS。
- **拒绝 probe 抽取测试**：新增 `_probes_from_refined` 实际抽取路径回归：D4 拒绝且 J3_search 更低、但 D5 更高的 probe 必须进入池并被 D5 选中。
- **版本/图**：VERSION=`swapview_3l_v3_20261222`；README/流程图更新区域提案与全部已评分 probe 入池；D5 表述为等权复合、无旧手工 0.05。


## 2. 实现与测试

- 目录：`experiments/freereg_swapview_3l/`
  - `swap3l_common.py`：结构观测（保留 `UV`、winner `pid`；UV/pid 不影响评分）、逐查询 `kernel_nearest_details`（c_i/响应/最近邻可导出）、三视图核、`view_soft_proposal`、`pattern_search_l3(seed_proposals=...)`、D5 log sum；
  - `run_pilot.py`：初始原生提案→三似然评估→真实 J3 多尺度模式搜索→全部已评分 probe 进入 D5 池→选择→离线统一 `eval_ours_pair`；
  - `region_diag.py`：相似区域位置/soft correspondence/位置提案诊断；
  - `summarize_pilot.py`：协议场景宏平均（含中位数）与 paired W/L/T；
  - `test_swap3l_units.py`：**19/19 PASS**（16 项 + round3 固定分母/空视图/拒绝 probe 实际抽取回归）；
  - `README.md`、`pipeline/`。
- 计划/图：`idea-stage/SWAPVIEW_3L_PLAN_20261222.md`、`idea-stage/figures/swap3l_flow.png`、`idea-stage/SWAPVIEW_3L_REGION_IDEA_20261222.md`。
- 运行命令：`python experiments/freereg_swapview_3l/test_swap3l_units.py`；`run_pilot.py --dataset 7scenes ...`；`summarize_pilot.py ...`。

## 3. 协议一致的 pilot 结果（dev56 已见诊断，非确认；GT 仅离线评测）

### 3.1 4 对 chess（v3，fixed D5 pool，24 probes 两尺度）
| 方法 | RR | RRE mean/med (°) | RTE mean/med (m) | bad_pose | vs native W/L/T |
|---|---:|---:|---:|---:|---|
| `native_D5_top1` | .7500 | 3.140 / 2.650 | .1108 / .0961 | 2/4 | 0/0/4 |
| `NEW_NATIVE_LOG_INITIAL` | .2500 | 4.205 / 3.548 | .1268 / .1182 | 3/4 | 0/2/2 |
| `L3_initial` | .2500 | 3.756 / 2.650 | .1221 / .1182 | 3/4 | 0/2/2 |
| `D5_3L_initial` | .2500 | 4.312 / 3.527 | .1178 / .1037 | 2/4 | 0/2/2 |
| `D4_3L_refined_L3` | .5000 | 3.707 / 3.527 | .1042 / .1064 | 3/4 | 0/1/3 |
| `SWAP3L_FULL` | .5000 | 3.655 / 3.527 | .1037 / .1054 | 3/4 | 0/1/3 |

### 3.2 7 scene 各 1 对（v3，每 scene 一个 -> macro median = macro mean）
| 方法 | RR | RRE mean/med (°) | RTE mean/med (m) | bad_pose | vs native W/L/T |
|---|---:|---:|---:|---:|---|
| `native_D5_top1` | .1429 | 6.970 / 6.970 | .1772 / .1772 | 6/7 | 0/0/7 |
| `NEW_NATIVE_LOG_INITIAL` | .1429 | 6.682 / 6.682 | .1872 / .1872 | 7/7 | 1/1/5 |
| `L3_initial` | .1429 | 4.611 / 4.611 | .1676 / .1676 | 7/7 | 1/1/5 |
| `D5_3L_initial` | 0 | 6.132 / 6.132 | .1869 / .1869 | 7/7 | 0/1/6 |
| `D4_3L_refined_L3` | .1429 | 4.978 / 4.978 | .1676 / .1676 | 7/7 | 1/1/5 |
| `SWAP3L_FULL` | .1429 | 5.080 / 5.080 | .1766 / .1766 | 7/7 | 1/1/5 |

### 3.3 56 对 dev56 首池（无精修；macro mean/median 按协议）
| 方法 | RR | RRE macro mean/med (°) | RTE macro mean/med (m) | bad_pose | vs native |
|---|---:|---:|---:|---:|---|
| `native_D5_top1` | .3214 | 5.770 / 5.435 | .2157 / .1756 | 46/56 | 0/0/56 |
| `L3_initial` | .3036 | 5.597 / 5.380 | .2069 / .1836 | 46/56 | 2/3/51 |
| `D5_3L_initial` | .2857 | 5.853 / 5.516 | .1991 / .1748 | 46/56 | 1/3/52 |
| `NEW_NATIVE_LOG_INITIAL` (离线派生初池重排) | .2857 | 5.783 / 5.517 | .2122 / .1951 | 48/56 | — |

注：56 对未单独全量重跑评分；其 `NEW_NATIVE_LOG` 数字由初池离线重排派生，原 JSON 不含该 selection；该 56 对为 dev56 已见诊断，并非独立复现。

## 4. 用户猜想：相似区域位置信息（诊断与区域提案控制）

### 4.1 位置/局部证据
`kernel_nearest_details` 返回每条查询的最近邻、残差/核 log 值、权重项与连续响应 `c_i`；观测保留粗栅格 UV 和原始 winner point ID。`region_diag.py` 计算响应加权位置质心/协方差、连续局部极大值（无阈值）、soft correspondence 配对及加权刚体 proposal。

7 对诊断（GT vs 固定错姿 15°+0.15m；GT 仅诊断比较）：
- `srcview`：GT 相对错姿 `logL` 更高；soft-pose 加权残差 GT 均值 0.103m vs 错姿 0.179m，7/7 GT<错姿（如 chess 0.079 vs 0.188；fire 0.112 vs 0.177）。
- `tgtview`：GT 均值 0.095m vs 错姿 0.154m，7/7 GT<错姿。
- 说明：匹配响应确实携带可用区域位置/对应点信息；但全局标量打分没有直接利用它，且位置信息仍受观测/核参数影响。

### 4.2 4 对区域提案 pilot（固定 24 次完整 J3 预算；三视图提案先占预算）
| 方案 | `SWAP3L_FULL` RR | RRE mean/med (°) | RTE mean/med (m) | bad_pose |
|---|---:|---:|---:|---:|
| `region_weight=off` 基线 v3 | .5000 | 3.655 / 3.527 | .1037 / .1054 | 3/4 |
| `region_weight=response` | .5000 | 4.004 / 4.313 | .0958 / .1013 | 2/4 |
| `region_weight=uniform` | .2500 | 5.023 / 4.405 | .1243 / .1025 | 2/4 |
| `region_weight=shuffle`（点集/权重分布保持、配对置乱负对照） | .5000 | 4.094 / 4.405 | .0939 / .1017 | 2/4 |

提案相对各自起点的改善（4对×4视图=16提案/配置）：`response` J3 改善 7/16、D5 改善 8/16、被 D4 接受 4/16；`uniform` 3/16、4/16、2/16；`shuffle` **0/16、0/16、0/16**。置乱确实破坏了提案质量，但 D4 拒绝机制挡住了坏提案，最终 `response` 与 `shuffle` 的 RR 都为 .50、RRE/RTE 接近；`uniform` 更差。因此位置配对在**提案评分层面有信号**，但没有转化为超过基线（.50）或 native（.75）的净 RR 增益。0.103 vs 0.179m 是条件于候选位姿的 soft-pose 拟合残差，不是 GT 对应误差或定位准确率。仅作机制线索，未接入默认。

## 5. 成本、限制与未完成

- v3 baseline 每对 `n_eval_full=37`（13 初评+24 probe；24 probe 分配到 4°/0.10m 与 2°/0.05m 两档各 12），`n_render_total=75`、`n_d1d3_total=76`（含原生观测初始化）；region 模式额外生成 srcview/tgtview 提案，每对 `n_render=77`、`n_d1d3=78`。v3 并发运行：4对 eval_seconds 57.3–65.2s（wall 69.5–78.3s）；7对 51.5–70.4s（wall 67.2–82.0s）；region 4对 56.8–63.4s；不是 FPS，也未计 DA3/缓存生产；同为24次完整评分不等于总计算成本相同。
- 固定分母仅防分母缩小；最近邻删除可升分已作为反例记录。
- 未完成：保支持空间置乱、仅支持图、能量缩放、密度、尺度扰动专项对照；区域提案只在 4 对 chess、单个 region seed 上测；未做未见独立确认、未全量 2629/551。
- 默认 `config/d1d_default.yaml` 未改；目标 `.5424/.7324` 未由 SwapView-3L 达成或验证。
- 下一步仍需区分正常化 raw 观测、采样/权重与交换视角各自影响；若继续区域提案，需要独立样本、更多随机种子、与 shuffle/uniform 的配对统计，以及明确预注册接入规则。

## 6. 代号映射
| 代号 | 含义 |
|---|---|
| `L_NATIVE/L_SRCVIEW/L_TGTVIEW` | 三个连续结构准似然 |
| `J3_SEARCH` | `(1/3)Σ_v log L_v^search`，D4 真实优化目标 |
| `D5_3L` | `J3_sel + J3_search`（无 0.05/zscore/7 通道；仍有核/机制参数） |
| `NATIVE_D5_TOP1` | 旧连续 D5 composite 最高分原生候选（基线） |
| `NEW_NATIVE_LOG_INITIAL` | 新 raw/no-fill 原生观测 `log_native_sel+log_native_search` top1（混淆对照） |
| `L3_INITIAL` | 原生候选池按 `J3_search` top1 |
| `D5_3L_INITIAL` | 原生候选池按 `D5_3L` top1 |
| `D4_3L_REFINED_L3` | 精修终点+checkpoints+全部已评分 probes 按 `J3_search` top1 |
| `SWAP3L_FULL` | 原生+精修终点+checkpoints+全部已评分 probes 按 `D5_3L` top1（v3 输出） |
| `REGION_RESPONSE/UNIFORM/SHUFFLE` | 区域提案权重模式（连续响应/均匀/配对置乱负对照） |

**2026-12-23 补充更正（Codex 方向评审）**：`region_proposals` 先占用 4/24 预算后，每尺度只剩前 10 个轴向 probe，两个尺度均未执行 ±`t_z`；因此 region 与 baseline 的轴向覆盖也不同，不能把差异完全归因于区域提案。该 pilot 只作诊断，不再作效果估计。
