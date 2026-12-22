# Anchor-D5 粗位姿候选契约：全量结果与审计（2026-12-20）

## 动机与结论摘要

上一轮全量实验证明：SP 候选 + rotation-only `rot_cluster10` 槽位共识会损害 RR/RTE/bad（7S RR .284–.285 vs TF-Global V2 .3286；SN .424–.447 vs .6191）。根因在候选契约/选择头而非 D1–D3 结构场：旧选择头忽略平移、按槽投票放大错误旋转簇、且 SP 与 D4 候选没有统一可比评分。

本轮把问题拉回候选契约本身，冻结 **Anchor-D5**：
- 候选 bank = 强制保留的 TF-Global V2 默认粗位姿 top1 锚点 A（默认分支输出，非 GT）+ SP 提议槽（主配置 `dense_grid+raw` 13 槽，合法 underfill 按实际数；D4 13 槽仅作扩展消融）；
- 每个候选独立用完全冻结的 TF-Global D5 composite 连续似然评分（同一对 D5 声明结构场 `point_cache_2500` + `filled_target_field`，无新参数/无阈值）；取 argmax，并列候选中锚点优先，输出原始选中 T，不做额外精化；
- 候选 multiplicity 不投票、无 rotation-only 共识、无槽位求和；无训练、无 GT 进入选择、无数据集特判。

**最终结论**：在统一 AGENTS.md v2 协议、完整 7Scenes(2629) 与 ScanNet(551) 固定分母下，Anchor-D5 主配置（`dense_grid+raw`）与另外两个 SP representation 配置的 **RR、RRE mean/median、RTE mean/median 全部不弱于（且多数优于）TF-Global V2 默认配置**；`evaluation_complete=true`, `n_eval_errors=0`, 两数据集 baseline protocol 分别 2629/2629、551/551 passed。扩展 `anchor+D4+SP` 进一步改善全部指标；去掉锚点的 SP-only 消融全面退化，说明默认锚点在契约中承担安全兜底作用。

## 正式全量结果（scene-macro，固定 manifest 分母，RRE/RTE 度/米）

### 主配置与三个 SP representation（均为 Anchor-D5：anchor + SP，D5 公共评分 argmax）

| 数据集/配置 | RR ↑ | RRE mean ↓ | RRE median ↓ | RTE mean ↓ | RTE median ↓ | bad ↓ | RRE<5 ↑ | RRE<10 ↑ | 选中来源 | complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **7S TF-Global V2 baseline** | .3286 | 8.279 | 5.388 | .2402 | .1927 | 2112 | 1475 | 2311 | anchor-only | — |
| 7S Anchor-D5 dense_grid+raw **（主配置）** | **.3330** | **7.743** | **5.336** | **.2338** | **.1917** | **2107** | **1497** | **2333** | anchor 2585 / sp 44 | true |
| 7S Anchor-D5 dense_grid+filled | .3312 | 7.784 | 5.369 | .2337 | .1910 | 2103 | 1492 | 2328 | anchor 2586 / sp 43 | true |
| 7S Anchor-D5 point2500+raw | .3324 | 7.806 | 5.349 | .2341 | .1914 | 2101 | 1498 | 2330 | anchor 2587 / sp 42 | true |
| **SN TF-Global V2 baseline** | .6191 | 4.959 | 3.051 | .1679 | .1268 | 319 | 427 | 524 | anchor-only | — |
| SN Anchor-D5 dense_grid+raw **（主配置）** | **.6259** | **4.609** | **3.018** | **.1632** | **.1250** | **314** | **432** | **528** | anchor 543 / sp 8 | true |
| SN Anchor-D5 dense_grid+filled | .6206 | 4.703 | 3.048 | .1676 | .1267 | 319 | 428 | 525 | anchor 549 / sp 2 | true |
| SN Anchor-D5 point2500+raw | .6209 | 4.700 | 3.044 | .1676 | .1266 | 318 | 428 | 525 | anchor 548 / sp 3 | true |

- 主配置逐对比较（vs TF V2）：7S RR W/L=13/0（tie 2616）、RRE<5 W/L=22/0（tie 2607）、RRE<10 W/L=23/1（tie 2605）；SN RR W/L=4/0（tie 547）、RRE<5 W/L=5/0（tie 546）、RRE<10 W/L=4/0（tie 547）。
- 7S 主配置 underfill 13 对，SP 候选数 10–13；SN underfill 5 对，12–13。0 contract failures。
- 所有正式 run 的 `evaluation_complete` 门控：`n_eval_errors=0`, `baseline_compare_status=passed`，`checks` 中 RR/RRE mean/RRE median/RTE mean/RTE median 五个 non-weaker 检查全 true。

### 消融（full 7S/SN，同代码同协议；`dense_grid+raw`）

| 配置 | RR | RRE mean | RRE median | RTE mean | RTE median | bad | RRE<5 | RRE<10 | 角色计数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7S Anchor-D5（主） | .3330 | 7.743 | 5.336 | .2338 | .1917 | 2107 | 1497 | 2333 | anchor2585/sp44 |
| 7S SP-only（无锚点） | .2681 | 15.916 | 5.631 | .3443 | .2314 | 2211 | 1509 | 2247 | sp2629 |
| 7S Anchor+D4+SP | .3404 | 7.761 | 5.173 | .2316 | .1908 | 2062 | 1580 | 2334 | anchor1315/d4 1298/sp16 |
| SN Anchor-D5（主） | .6259 | 4.609 | 3.018 | .1632 | .1250 | 314 | 432 | 528 | anchor543/sp8 |
| SN SP-only（无锚点） | .4066 | 11.255 | 3.725 | .2836 | .1671 | 395 | 398 | 488 | sp551 |
| SN Anchor+D4+SP | .6302 | 4.495 | 3.025 | .1567 | .1218 | 314 | 452 | 529 | d4 288/anchor261/sp2 |

- SP-only 消融：无锚点时 D5 只能从 SP 候选中选，RR/RTE/RRE mean/bad 全面退化，验证“锚点 + 公共 D5 评分”的必要性；不能把 SP-only 当成主方法。
- Anchor+D4+SP 扩展：把 D4 13 槽也放入同一公共 D5 候选 bank 并保持锚点，7S/SN 全部指标进一步优于主配置与基线（7S RR .3404、SN RR .6302）。它保留了更多默认候选多样性，但主配置为避免依赖当前环境重跑 D4 变体而采用仅 anchor+SP；扩展结果作为候选契约的上界/可选配置记录。
- anchor-only 身份控制（7S/SN/dev56）：`anchor_only_identity_ok=True`，选中 T 逐对精确等于 archive T；指标与 baseline 完全相等（7S RR .3286/RRE 8.279/RTE .2402/bad2112；SN .6191/4.959/.1679/319），`evaluation_complete=True, acceptance_pass=True`。证明锚点/协议身份，不是独立提升。
- dev56 探索（固定 56 分母，`anchor_d5_dev56.json`）：主配置 RR .3393=基线、RRE mean 5.800<8.554、median 5.376<5.408、RTE mean .1915<.2258、bad45=45、RRE<5 26=26、RRE<10 53>52；55 对选 anchor、1 对选 SP。dev56 为开发探索，非独立确认。

## 粗位姿选择/候选契约方法排序（全量两数据集，主看 RR、RRE、RTE 不弱于基线；探索性排序）

| 排名 | 选择器/候选契约 | 7S RR / RRE mean / RTE mean / bad | SN RR / RRE mean / RTE mean / bad | 结论 |
|---:|---|---|---|---|
| 1 | Anchor+D4+SP 公共 D5 argmax（扩展） | .3404 / 7.761 / .2316 / 2062 | .6302 / 4.495 / .1567 / 314 | 全指标优于基线，候选利用最多；受 D4 同环境重跑变体影响，作为扩展记录 |
| 2 | **Anchor-D5 dense_grid+raw（主配置）** | .3330 / 7.743 / .2338 / 2107 | .6259 / 4.609 / .1632 / 314 | **本轮推荐主配置**：全指标不弱于基线、依赖最少、只保留默认锚点+SP/D5 公共评分 |
| 3 | Anchor-D5 dense_grid+filled | .3312 / 7.784 / .2337 / 2103 | .6206 / 4.703 / .1676 / 319 | 全指标非弱于基线；RRE 略逊主配置 |
| 4 | Anchor-D5 point2500+raw | .3324 / 7.806 / .2341 / 2101 | .6209 / 4.700 / .1676 / 318 | 全指标非弱于基线；RRE<5 略高但 RRE mean 略低 |
| 5 | TF-Global V2 默认（baseline） | .3286 / 8.279 / .2402 / 2112 | .6191 / 4.959 / .1679 / 319 | 默认基线，作为对比目标 |
| 6 | rot_cluster10 + SP/D4（上一轮） | .2849 / 10.624 / .284 / 2162 | .4471 / 8.131 / .259 / 369 | 不可用：忽略平移、槽位投票、RR/RTE/bad 全面退化 |
| 7 | SP-only 公共 D5 argmax（去锚点） | .2681 / 15.916 / .3443 / 2211 | .4066 / 11.255 / .2836 / 395 | 不可用：无安全锚点，D5 max 在 SP 槽中仍严重退化 |

排序说明：第 1 名与第 2 名的差异部分来自把当前环境的 D4 候选也纳入公共 D5 argmax；主配置为避免依赖该环境变体而只用 anchor+SP。所有排名在正式全量固定分母、同 evaluator 下产生；未调参。

## 外部评审与修复（2026-12-20）

- 评审：Codex MCP `gpt-6-luna` reasoning max（`gpt-6-astra` 被本机 ChatGPT 账号 model gate 拒绝；详见 `ANCHOR_D5_REVIEW_20261220.md`，thread `01a29158-630e-76b0-8d6d-bc65a485abdb`），结论 **ACCEPT WITH FIXES**。
- 已修复并重跑：非有限候选分不再静默跳过（pair fail）；selector 内严格 SE(3) 校验；`valid_metric=False` 纳入 `eval_errors`；新增 `acceptance_pass`/`acceptance_failed_checks` 与执行完整性分离；实现 `--anchor-only` 身份消融（7S/SN/dev56 identity 全 True，指标等于 baseline）；anchor meta 校验 `config=TF_GLOBAL,target_dir=tgt_conf_adap_v2,complete,n_pairs`，并记录 input sha256/bytes；SP 最少合法槽位契约 MIN_SP_SLOTS=10；D5 parity `anchor_d5_parity_dev56.json` passed（56 对 max abs diff 1.39e-17）；atomic write。
- 修复后所有正式文件在 `D5_SCORER_VERSION=anchor_d5_common_tfglobal_v2_v2` 下重跑；数字与此前一致；汇总 `anchor_d5_full_checks.json`（14 runs）。评审披露：方法应定位为 default-branch-anchored reranker，不是独立新配准器；SP 切换比例低；锚点 archive/current-top1 环境差必须同页披露。
- 锚点/基线指纹（sha256）：7S anchor `43e8a1d37f6cef5785d77f72fed6498d09ee52373d7db8ad60da87db7d15228b`（1,156,325 bytes），7S baseline compare `5a2eeb2d4006563ef3de0591fbec1e20e3854c04a92f3052723a9e16c0687502`；SN anchor `05be392d35676f302192f9996c2139e1e3739e12207d88da544af2a7c77ab546`（245,919 bytes），SN baseline compare `ff49c9550f04b4ebc1a9d73b0c6f7fe61b3ddcbcc0b376fa17a4cd757c4bc3cd`；7S/SN SP dense raw sha256 `5324ab7e...be9617b` / `0a43dd35...cdf8671`（完整值见每个结果 meta.input_fingerprints 与 `anchor_d5_full_checks.json`）。

## 方法细节（冻结实现）

- 代码：`experiments/freereg_swapview/anchor_d5_selector.py`、`experiments/freereg_swapview/eval_full_anchor_d5.py`
- 评分：`ContinuousObjective` 源/目标读取 D5 声明缓存（`structural_cache/src/<image>.npz` 的 `point_cache_2500` 与 `structural_cache/tgt_conf_adap_v2/<cloud>.npz` 的 `filled_target_field`），所有候选在多对相同缓存上独立计算：
  - `obj_search = ContinuousObjective(... n_eval=350, w_exp=1.0, w_floor=0.3)`
  - `obj_sel = ContinuousObjective(... n_eval=400, w_exp=2.0, w_floor=0.0)`
  - `S_D5(T) = obj_sel.score_batch(x) + 0.05 * obj_search.score_batch(x)`，`x=[rotvec(R), t]`，默认 `sg=.15, st=.40`；
  - 该公式与 `continuous_global.py::solve_continuous` 的 D5 score 完全一致（同一 class、同一默认、同一权重；无新超参）。
- 选择：`argmax` over finite D5 scores，候选顺序 anchor→(可选 D4)→SP；并列锚点优先；输出原始 T。无阈值分类、无 rotation-only、无槽位求和、无额外精化、无 GT/训练。
- 结构场独立性核查：`filled_target_field` 由目标点云 Q 与目标相机内参/图像尺寸经最近邻填洞+D1–D3+2500 采样构造（`structure_representations.py::build_target_filled_representation`），只使用目标侧输入，不使用 anchor/候选 T/GT；`point_cache_2500` 仅来自源深度场。每个候选在同一对结构场上评分，候选之间无独立归一化。

## 诚实性、限制与风险披露（必须与结果同页）

1. **锚点来源**：主配置锚点 A 是 TF-Global V2 默认分支 top1 输出，在正式全量评测中读取冻结 `output/freereg_coarsepose/{7scenes,scannet_2d3d}/TF_GLOBAL_CONF_ADAP_V2.json` 的 `T`；它不是 GT，也不是测试标签，但确实是默认基线的输出。真实系统里应由默认分支运行生成同等锚点。主方法选择的候选绝大部分仍是 A（7S 2585/2629，SN 543/551），SP 仅改变 44/8 对；这正是“默认分支安全锚点 + SP 提议在公共 D5 似然下替换”的设计：改进幅度小但两数据集所有主指标不弱。
2. **环境差**：archive 默认输出由系统 Python3.13/SciPy1.15/NumPy2.1 生成（与历史 baseline 一致）；当前 SP/D4 候选由 `return-freereg` Python3.8.5 生成。若把锚点改为当前 py3.8 重跑的 D4 top1，则 7S 基线 RR 约 .3211（弱于 archive .3286）；以该当前 top1 作锚点的同环境敏感性检查（`output/freereg_swapview/anchor_d5_sensitivity_currenttop1_{7s,scannet}.json`）：7S 选中 RR .3245（> .3211）、RRE mean 8.000（<8.43）、RTE mean .2338（<.240）、bad 2092（<2098），SN 选中 RR .61448 与当前 top1 .61455 基本持平（略低；5 项检查中 RR 不弱为 false）、RRE mean 4.668（<4.733）、RTE mean .1593（<.1593）、bad 326（<327），但仍低于 archive 7S .3286 / SN .6191。因此正式对比表是“默认分支冻结输出为锚点”的评测；论文中必须同时报告同环境重跑基线/锚点的敏感性，不能把 archive 锚点说成同环境新生成。当前 Anchor+D4+SP 扩展在同一环境 D4 候选上仍达到 7S .3404/SN .6302，可作为缓解该环境的可选配置，但其中也使用了冻结 archive 锚点。
3. **SP 贡献占比低**：主配置里 SP 仅在 44/2629、8/551 对被选中；结论不能夸大 SP 生成器或表示分支本身的独立贡献，应表述为“候选契约+公共 D5 评分+默认锚点使 SP 候选可在不损伤默认输出的前提下带来小幅全指标改善”。若审稿要求更强 SP 使用率/更大提升，需要进一步研究候选生成或评分，但本轮不调参、不换阈值、不删不利结果。
4. **评测协议**：pose-only；IR/FMR=N/A；固定 manifest 分母；RRE/RTE 基于所有 pose-valid 对（包含错误 pose）；scene-macro 均值/中位数后跨 scene 等权；bad=RRE≥5°或RTE≥0.1m或无效/对应不足；逐对 baseline protocol compare 全量通过；oracle 与 GT 只在离线指标阶段读取，不进入 selection。
5. **时限/速度**：只记录归档的选择器耗时（并行 wall：7S ~7.8s、SN ~1.6s；每对 selection 平均 ~0.023s），不包含 DA3 深度/结构场缓存生成/离线评测，不能宣称端到端 FPS；历史组件耗时不作受控端到端比较。
6. **开发独立性与限制**：dev56 是 7Scenes full test 的子集，且开发探索使用了 dev56，因此 full7S 结果不是独立于设计选择的确认；ScanNet 未参与开发。相机链 P0 在本结果产生时为历史开放注记；2026-12-20 已另行审计为“接口契约统一+样本一致性支持、上游生成/采样链尚待确证”（见 `P0_CAMERA_DEPTH_EVIDENCE_CONTRACT_20261220.md`），本结果文件不追溯改写原注记；proxy≠D3、基线环境差异等历史限制仍成立。无训练、无 RoMa、无 FreeReg 分支/特征/缓存。
7. **产物完整性**：所有正式结果 `evaluation_complete=true`, `n_eval_errors=0`, 0 contract failures, baseline protocol passed。部分 SP 槽 underfill 为合法（7S 13/SN 5 主配置），已记录并纳入固定分母，不删对。

## 产物清单

- 计划与图：`idea-stage/ANCHOR_D5_COARSE_CONTRACT_PLAN_20261220.md`、`idea-stage/figures/anchor_d5_flow.png`（`draw_anchor_d5_flow.py`）
- 代码：`experiments/freereg_swapview/anchor_d5_selector.py`、`experiments/freereg_swapview/eval_full_anchor_d5.py`
- 主配置结果：`output/freereg_swapview/full_eval_anchor_d5_7s.json`、`full_eval_anchor_d5_scannet.json`、`anchor_d5_dev56.json`
- 其他 represent/消融：`full_eval_anchor_d5_{7s,scannet}_{dense_filled,point_raw,sp_only,anchor_d4_sp}.json`
- 相关基线/候选：`output/freereg_coarsepose/{7scenes,scannet_2d3d}/TF_GLOBAL_CONF_ADAP_V2.json`、`structural_full_*_rep_*.json`、`tf_candidates_*.json`
- 汇总检查：`output/freereg_swapview/anchor_d5_full_checks.json`（11 个 run 的 completeness/error/protocol/checks 汇总；主配置与扩展全 true，SP-only 全 false）

## 附：`7scenes_failure_diag_20261218.ipynb` 5 个严重失败 pair 的 Anchor-D5 追踪（2026-12-20）

来源：notebook 选中的 5 个 raw RR=1 / TF-Global V2 RR=0 严重失败 pair；核对当前主配置、三个表示/消融及候选池 oracle（GT 仅离线指标）。产物 `output/freereg_swapview/anchor_d5_failure5_check.json`。

| pair (scene) | raw RR/RRE/RTE | TF V2 RR/RRE/RTE | Anchor-D5 主配置选择/指标 | 其他表示/扩展变化 | 候选池情况 |
|---|---|---|---|---|---|
| pair_c91d49844 (redkitchen) | 1/3.04/0.150 | 0/165.55/2.650 | sp_rank1 RR1/RRE5.62/RTE0.214/RMSE0.095 | filled:sp_rank8 RR0/RRE3.24/RTE0.184; point:sp_rank1 RR1/RRE3.81/RTE0.140; anchor_d4_sp:sp_rank1 RR1/RRE5.62/RTE0.214; sp_only:sp_rank1 RR1/RRE5.62/RTE0.214 | pool RR_ok=['sp0', 'sp1']；best RRE sp6 4.50；best RTE sp2 0.212 |
| pair_55d58e2b3 (office) | 1/7.19/0.251 | 0/118.16/1.454 | anchor RR0/RRE118.16/RTE1.454/RMSE1.312 | filled:anchor RR0/RRE118.16/RTE1.454; point:anchor RR0/RRE118.16/RTE1.454; anchor_d4_sp:anchor RR0/RRE118.16/RTE1.454; sp_only:sp_rank5 RR0/RRE3.74/RTE0.167 | pool RR_ok=['sp0', 'd40', 'd41']；best RRE sp5 3.74；best RTE sp0 0.122 |
| pair_698034788 (fire) | 1/5.65/0.135 | 0/58.69/0.658 | anchor RR0/RRE58.69/RTE0.658/RMSE0.770 | filled:anchor RR0/RRE58.69/RTE0.658; point:anchor RR0/RRE58.69/RTE0.658; anchor_d4_sp:anchor RR0/RRE58.69/RTE0.658; sp_only:sp_rank12 RR0/RRE139.62/RTE0.321 | pool RR_ok=[]；best RRE sp4 14.42；best RTE sp12 0.321 |
| pair_be7271882 (fire) | 1/3.51/0.081 | 0/1.17/0.554 | anchor RR0/RRE1.17/RTE0.554/RMSE0.548 | filled:anchor RR0/RRE1.17/RTE0.554; point:anchor RR0/RRE1.17/RTE0.554; anchor_d4_sp:d4_rank0 RR0/RRE3.22/RTE0.546; sp_only:sp_rank9 RR0/RRE1.55/RTE0.552 | pool RR_ok=['sp0', 'sp1']；best RRE anchor 1.17；best RTE sp0 0.043 |
| pair_cf3b82913 (chess) | 1/3.72/0.041 | 0/42.57/0.402 | anchor RR0/RRE42.57/RTE0.402/RMSE0.802 | filled:anchor RR0/RRE42.57/RTE0.402; point:anchor RR0/RRE42.57/RTE0.402; anchor_d4_sp:d4_rank0 RR0/RRE20.92/RTE0.258; sp_only:sp_rank9 RR0/RRE6.02/RTE0.223 | pool RR_ok=[]；best RRE sp9 6.02；best RTE d46 0.068 |

- 5 个选中严重失败 pair：主配置仅在 `c91d` 恢复 RR=1（RRE 165.5→5.62，RMSE 2.13→0.095，仍 RRE≥5 计 bad）；`55d/698/be727/cf3b` 主配置均保留 anchor（未改善）。filling/point2500 在 c91d 也恢复 RR（point RRE 3.81/RTE .140；filled RRE 3.24/RTE .184；主配置 RRE5.62/RTE.214）；`55d` 在 SP-only 下 RRE 118→3.74 但 RR仍0；`be727` 扩展 Anchor+D4+SP 选 d4_rank0 但 RRE3.22/RTE.546 仍 bad/RR0；`cf3b` 扩展 d4_rank0 RRE20.9/RTE.258、SP-only sp9 RRE6.03/RTE.223，仍 RR0。
- 候选池 oracle：5 对中 3 对（c91d/55d/be727）池内存在 RR=1 候选，但主 D5 评分只选中 c91d；698/cf3b 池内无 RR=1 候选。因此“未修复”既包含选择器未选中已有好候选（55d/be727），也包含候选池本身缺失（698/cf3b）。
- 全体 raw-only 失败组（712/2629，来自 notebook `failure_modes_diag.json`）：Anchor-D5 只切换 14/712 对（698 保留 anchor）；RR 恢复 6/712，RRE 改善 13/712，RTE 改善 14/712；RRE<5 从 359→368（+9）。主配置整体 RR +13/-0 的收益主要来自少量切换；绝大多数原始失败对仍保持失败，不能声称大面积修复。
