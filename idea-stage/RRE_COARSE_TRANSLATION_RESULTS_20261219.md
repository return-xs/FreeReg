# RRE-first 粗位姿 + 平移-only 精化：dev56 探索结果（2026-12-19）

## 研究动机

当前架构中 TF-Global 是**粗位姿阶段**：输出应让源/目标两侧结构尽量对应，尤其把旋转误差 RRE 压到小角度盆地；剩余平移偏差 RTE 交给后续精位姿优化。已有结构先验 v2 的候选池在 dev56 有 38/56 对含 RRE<5° 候选，但 F1 选中结果有 12/56 为 RRE<5° 且 RR=0（RTE 中位约 .19m）。本轮直接在冻结的 dev56 候选池上验证两件事：

1. 用固定、连续、无训练、无 GT、无阈值分类的结构分量选择器，能否比 D5/F1 选出更多低 RRE 粗位姿；
2. 给定低 RRE 粗位姿，用固定预算、旋转固定的**平移-only** pattern search（冻结固定源视角 proxy 评分）能否在不改 RRE 的前提下消化 RTE、把 RR=0 转成 RR=1。

本实验为开发集探索；所有 p 值未经多重比较校正，不从 9 个新配置中挑最优宣布成功。无训练、无 RoMa、无 FreeReg 分支/缓存、无 GT 进入选择/精化；GT 只在离线 `eval_ours_pair` 中使用；固定 56 对（7 scene×8）分母、不删样本。

## 计划/代码/评审

- 计划：`idea-stage/RRE_COARSE_TRANSLATION_PLAN_20261219.md`；流程图：`idea-stage/figures/rre_coarse_translation_flow.png`。
- 代码：`experiments/freereg_swapview/eval_rre_coarse_fine.py`；输出：`output/freereg_swapview/rre_coarse_fine_ind56_v2.json`（v1 为评审修订前试跑，不作为结论）。
- 评审线程：`01a28d71-ea75-74a2-b715-ebc08305e125`。已按要求修订：per-variant coarse/fine 异常隔离、补齐同池 `d4/struct/plus` D5/F1 基线（单池基线只 coarse）、输入/候选槽位/索引/group/src_rank/平移盒断言、固定低 RRE 子集统计（含 `RRE<5&RR=0` 的转化与配对 RTE/RMSE）、RR/bad scene 宏平均、连续误差只在 pose_valid 上统计、fine 预算写为固定上限 49（实际可少）、计划与图成功判据统一（严格 `>` 同池 F1&D5；RRE<10 不低于；RRE mean 与 median 均不退化）、p 值标探索性未校正。

## 方法（冻结）

候选池：冻结 `d4` 13、`struct` 13、`plus`=D4+Structural 26。选择器（top-1，连续分数）：

- `rot_normal_term`：max `FixedSourceViewObjective.normal_term`（法向对齐分量；仍通过投影/facing/support 依赖平移，非纯旋转分数）。
- `rot_edge_normal`：max `edge_term + normal_term`（去掉 depth Pearson；同样依赖平移）。
- `rot_dist_J`：max 纯旋转核 `J(R)=Σ exp(κ((R n_s·n_t)^2−1))`，200/侧均匀采样 seed0、κ=10（不依赖平移）。

同池基线：`d4_d5/d4_f1`、`struct_d5/struct_f1`、`plus_d5/plus_f1`（从冻结 `eval_structural_ind56_v2.json` 重建并按 index/group/src_rank 验证；指标重算一致）。

平移-only fine refine：起始 T 的旋转固定，只优化 T_s2t 目标坐标系平移；步长 `[0.10,0.05,0.025,0.0125] m`，每级≤2 moves，clip `[-2,2]³`（全部冻结候选已在盒内，断言初始 clip 不改变起点）；目标为冻结 `FixedSourceViewObjective` full score；预算固定上限 49 eval/start（实际 fewer），无阈值。所有冻结候选与精化轨迹在 GT 下离线评测；RRE 不变作为正确性不变量校验（实测 max abs diff 9.36e-13）。

## 正确性/完整性

- meta：n=56、unique ids=56、0 infra error、0 coarse variant error、0 fine refine error、0 fine metric error。
- 6 条基线×56=336 次重建的 RR/RRE/RTE/RMSE 与旧 evaluator selection 完全一致；每池 13/26 槽断言通过。
- 所有冻结候选平移在 `[-2,2]³` 内；fine 前后旋转不变（RRE 最大差 9.36e-13）。

## 结果 1：粗位姿选择（dev56，scene 宏平均，固定 56 分母）

| 池/选择器 | RR | bad | RRE mean° | RRE med° | RRE<5 率(计数) | RRE<10 率(计数) | RTE mean m | RTE med m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d4_d5 (基线) | .3214 | 46 | 5.77 | 5.43 | .500(28) | .929(52) | .216 | .176 |
| d4_f1 (基线) | .3571 | 45 | 5.78 | 5.37 | .500(28) | .929(52) | .204 | .188 |
| d4:rot_normal_term | .3571 | 44 | 9.12 | 5.34 | .536(30) | .857(48) | .252 | .172 |
| d4:rot_edge_normal | .3571 | 43 | 6.53 | 5.90 | .500(28) | .875(49) | .219 | .205 |
| d4:rot_dist_J | .3571 | 46 | 5.31 | 4.94 | **.607(34)** | .911(51) | .198 | .191 |
| struct_d5 (基线) | .3214 | 48 | 7.77 | 4.93 | .536(30) | .857(48) | .264 | .212 |
| struct_f1 (基线) | .3393 | 47 | 10.24 | 5.29 | .518(29) | .839(47) | .284 | .195 |
| struct:rot_normal_term | .4286 | 47 | 18.72 | 11.38 | .482(27) | .768(43) | .389 | .248 |
| struct:rot_edge_normal | .3929 | 48 | 16.24 | 7.03 | .500(28) | .786(44) | .348 | .182 |
| struct:rot_dist_J | .2679 | 48 | 12.23 | 5.26 | .536(30) | .839(47) | .348 | .220 |
| plus_d5 (基线) | .3214 | 45 | 5.72 | 5.26 | .518(29) | .929(52) | .213 | .172 |
| plus_f1 (基线) | .3929 | 43 | 5.68 | 5.20 | .518(29) | .929(52) | .198 | .173 |
| plus:rot_normal_term | .5000 | 43 | 10.23 | 5.35 | .518(29) | .857(48) | .246 | .152 |
| plus:rot_edge_normal | .4821 | 42 | 11.41 | 4.97 | **.571(32)** | .875(49) | .249 | .147 |
| plus:rot_dist_J | .2679 | 48 | 12.23 | 5.26 | .536(30) | .839(47) | .348 | .220 |

同池配对（RRE<5 / RRE<10 / RR；W/L, 探索性 McNemar p）：

- `d4:rot_dist_J` vs `d4_f1`：RRE<5 W11/L5 p=.210（.607 vs .500）；RRE<10 W2/L3 p=1.0（.911 vs .929）；RR W3/L3 p=1.0。vs `d4_d5`：RRE<5 W12/L6 p=.238；RRE<10 W2/L3；RR W3/L1。
- `d4:rot_normal_term` vs `d4_f1`：RRE<5 W9/L7 p=.804；RRE<10 W1/L5 p=.219（下降）；RR W4/L4。
- `d4:rot_edge_normal` vs `d4_f1`：RRE<5 W7/L7；RRE<10 W1/L4；RR W4/L4。
- `struct:rot_normal_term` vs `struct_f1`：RRE<5 W3/L5；RRE<10 W0/L4；RR W8/L3 p=.227（RR .429 vs .339，但 RRE mean 18.72）。
- `struct:rot_edge_normal` vs `struct_f1`：RRE<5 W3/L4；RRE<10 W0/L3；RR W6/L3 p=.508。
- `plus:rot_edge_normal` vs `plus_f1`：RRE<5 W13/L10 p=.678（.571 vs .518）；RRE<10 W2/L5 p=.453（下降）；RR W10/L5 p=.302（.482 vs .393）。
- `plus:rot_normal_term` vs `plus_f1`：RRE<5 W12/L12；RRE<10 W2/L6 p=.289；RR W12/L6 p=.238（.500 vs .393），但 RRE mean 10.23。

**粗选择结论**：按预注册的严格成功判据（RRE<5 严格高于同池 F1 与 D5；RRE<10 不低于两者；RRE mean 与 median 均不退化），**没有新选择器全部通过**。最有希望的 `d4:rot_dist_J` 把 RRE<5 覆盖率从 .500 提到 .607（34/56）且连续 RRE mean/median 均改善（5.31/4.94 vs 5.78/5.37），但 RRE<10 率略低 1 对（W2/L3，不显著），配对检验未显著；`plus:rot_edge_normal` 提高 RRE<5 至 .571 且 median RRE 略改善，但 mean RRE 与 RRE<10 变差；`plus:rot_normal_term` 提高 coarse RR 到 .50 但 RRE mean 明显变差。结论：粗阶段有局部信号，但没有达到预注册的全面 RRE-first 成功。

## 结果 2：平移-only 精化（固定旋转，上限 49 eval/start）

所有 fine 结果旋转不变（RRE 与 coarse 相同至 1e-12）；下表为全 56 对：

| 选择器 | coarse RR | fine RR | bad 前→后 | RTE mean 前→后 | RTE med 前→后 | RR W/L | p（探索） | mean eval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plus_d5 | .3214 | .4821 | 45→42 | .213→.197 | .172→.160 | 13/4 | .049 | 43.6 |
| plus_f1 | .3929 | .5000 | 43→41 | .198→.182 | .173→.150 | 10/4 | .180 | 42.5 |
| plus:rot_normal_term | .5000 | .5179 | 43→43 | .246→.250 | .152→.157 | 3/2 | 1.000 | 34.2 |
| plus:rot_edge_normal | .4821 | .5714 | 42→40 | .249→.254 | .147→.157 | 5/0 | .0625 | 33.5 |
| plus:rot_dist_J | .2679 | .3393 | 48→46 | .348→.342 | .220→.197 | 8/4 | .388 | 43.0 |
| d4:rot_dist_J | .3571 | .3929 | 46→45 | .198→.194 | .191→.168 | 8/6 | .791 | 43.5 |
| d4:rot_normal_term | .3571 | .4643 | 44→41 | .252→.248 | .172→.169 | 10/4 | .180 | 42.7 |
| d4:rot_edge_normal | .3571 | .4821 | 43→40 | .219→.219 | .205→.209 | 10/3 | .092 | 41.7 |
| struct:rot_normal_term | .4286 | .4821 | 47→46 | .389→.390 | .248→.251 | 4/1 | .375 | 30.7 |
| struct:rot_edge_normal | .3929 | .4821 | 48→45 | .348→.347 | .182→.184 | 5/0 | .0625 | 31.1 |
| struct:rot_dist_J | .2679 | .3393 | 48→46 | .348→.342 | .220→.197 | 8/4 | .388 | 43.0 |

固定子集分析（按 coarse 结果一次性固定；分母见 n）：

- **plus_d5**：coarse `RRE<5 & RR=0` n=14 → fine 后 9/14 转 RR1（loss 0）；RTE .191→.144，RMSE .162→.101，bad 13→10。`RRE<5` n=29：RR 17→22，conv 8/loss 3，RMSE .104→.082。
- **plus_f1**：coarse `RRE<5 & RR=0` n=12 → fine 后 8/12 转 RR1（loss 0）；RTE .180→.122，RMSE .163→.090，bad 11→7。`RRE<5` n=29：RR 17→22，conv 8/loss 3，RMSE .104→.082。
- **plus:rot_edge_normal**：`RRE<5 & RR=0` n=8 → 3/8 转 RR1（loss 0），RTE .163→.153，bad 8→4；`RRE<5` n=32：RR 24→27，conv 3/loss 0。
- **plus:rot_dist_J**：`RRE<5 & RR=0` n=18 → 8/18 转 RR1（loss 0），RTE .262→.231，RMSE .257→.213；但 coarse RR 本身较低。
- **struct:rot_edge_normal**：`RRE<5 & RR=0` n=9 → 5/9 转 RR1（loss 0），RTE .161→.126，RMSE .149→.120，bad 9→5。
- **d4:rot_dist_J**：`RRE<5 & RR=0` n=17 → 7/17 转 RR1（loss 0），RTE .207→.154，RMSE .195→.129，bad 16→14。

Fine 与 `plus_d5/plus_f1` fine 的配对比较：`plus:rot_edge_normal` fine RR .5714 vs plus_f1 fine .5000：W10/L6 p=.454（vs plus_d5 fine .4821：W12/L7 p=.359）；RRE<10 仍低于 plus_f1（.875 vs .929，W2/L5 p=.453）。`plus:rot_normal_term` fine .5179 vs plus_f1 .5000 W11/L10 p=1.0。均不显著且未改善 RRE<10。

## named6 sanity（6 对，0 error）

- plus_d5 coarse/fine RR .125/.125（RRE mean 40.0°，RRE<5 2/6）；plus_f1 .125/.125（40.08°）。
- plus:rot_normal_term coarse/fine RR **.500**（RRE mean 10.57°，RRE<5 2/6，bad fine 5）；plus:rot_edge_normal .375（RRE mean 6.57°，RRE<5 1/6，bad fine5）；plus:rot_dist_J coarse RR 0→fine .375（RRE mean 43.09°，RRE<5 2/6）。
- 仅 6 对 sanity，不作为调参/结论依据，但显示低 RRE 选择/平移精化对这些极端 pair 有可观察变化。

## 结论（探索性，按预注册判据）

1. **粗阶段**：没有新选择器同时满足严格 RRE-first 成功判据。`d4:rot_dist_J` 是最接近的局部信号（RRE<5 率 .500→.607、连续 mean/median 改善），但 RRE<10 率略降 1 对、配对不显著；其他选择器在 RRE mean/RRE<10 或单池覆盖上有退化。`rot_normal_term`/`rot_edge_normal` 仍通过投影/facing/support 依赖平移，只有 `rot_dist_J` 是纯旋转分数。
2. **平移精化**：在固定旋转、上限 49 eval/start 的冻结固定源视角 proxy 下，低 RRE 粗位姿的平移偏差**确实部分可被消化**：plus_d5/f1 的 `coarse RRE<5 & RR=0` 子集分别 9/14、8/12 转 RR1（loss 0），配对 RTE/RMSE 下降；结构/旋转选择器的同类子集也 3/8–8/18 转化、loss 0；全 56 对 fine 后 RR 提升（如 plus_f1 .3929→.5000，W10/L4 p=.180；plus_d5 .3214→.4821，W13/L4 p=.049），bad 多下降。但 RRE 不变（旋转固定是正确性不变量，不是收益），全 56 的 RTE mean 并非所有配置下降，且 best fine .5714 相对 plus_f1 fine .5000 配对不显著、RRE<10 更差。
3. 因此本轮支持用户架构中的**机制方向**——“低 RRE 粗位姿 -> 固定预算平移精化可救回一部分平移失败”，但**尚未得到全面粗选择器成功或端到端显著改进**；按预注册不调参、不挑最优配置宣称成功，不替换默认。若继续，应围绕改善纯旋转选择（如 `rot_dist_J` 类）与更稳定平移精化证据设计下一轮，而不是在 dev56 上回调步长/权重。
4. 限制：相机链 P0 仍开放；proxy≠D3(render(TQ))；固定 dev56 非独立确认；p 值探索性未校正；fine 计时不含 DA3/下游；无端到端 FPS 声明。
