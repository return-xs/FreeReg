# 7Scenes RR 低于 FreeReg raw 的故障定位报告

**日期**：2026-12-18（v2：吸收 Codex gpt-6-astra(max) 评审对统计口径、归因边界、ordinate 字段与复现链的修正）  
**触发问题**：7Scenes test（2629 对，v2 统一协议）上 TF_GLOBAL（`TGT_CONF_ADAP_V2` + base D4/D5 连续几何目标，记作 **ours**）RR `.3286`，低于 FreeReg raw `.3978`。用户要求换个角度、不纠结 D4 重新设计评分，先定位真实瓶颈；用户假设“7Scenes 点云平面更完整、破碎更少”，并要求观察几个很失败的 pair。  
**研究动机**：在继续改方法之前先区分三种可能瓶颈：① optimizer/候选搜索漏掉 GT 盆地；② D4/D5 目标函数/结构场本身对 7Scenes 目标云失效（例如平面完整、少破碎）；③ 源单目深度（DA3）与目标几何失配，导致几何目标把错姿排得更高。区分三者决定下一步是改搜索、改结构核，还是改源深度/对应求解；避免继续在 D4 上做盲目的消融。  
**性质**：纯离线诊断，不引入训练、不使用 GT/标注进入任何推理；GT 位姿/GT 深度仅用于评测和误差归因。默认方法与缓存均未改动。

---

## 0. 诊断流程与复现

![7scenes diagnostic flow](figures/7scenes_diag_flow.png)

流程脚本：`idea-stage/figures/draw_7scenes_diag_flow.py`；可视化 notebook：`idea-stage/pilots/7scenes_failure_diag_20261218.ipynb`（plotly；含 population 统计、5 个失败 pair 的 RGB+目标结构投影、target 相机系 3D 点云、`be727` 的 DA3/GT 深度单独图和比值图）。

产物与代码（均在 `/home/data/return/paper_exam/FreeReg` 下）：
- `output/freereg_coarsepose/7scenes/failure_modes_diag.json`（2629 对，0 err）：目标函数评分、结构 overlap、结构统计、translation decomposition
- `output/freereg_coarsepose/7scenes/diag_da3_vs_gtdepth_pairs.json`（2629 对）与 `da3_vs_gtdepth_stats.json`（由脚本重算；字段 `mae` 实际是像素绝对误差中位数 **MedAE**，另给 `mean_ae`、`affine_res_med`、`valid_frac`）
- `output/freereg_coarsepose/7scenes/cloud_completeness_stats.json`（2629 对条目的 target cloud n/bbox/density，由脚本重算）
- `output/freereg_coarsepose/7scenes/diag_selected_structure_20261218.json`、`diag_selected_pairs_poses_20261218.json`（5–6 个代表 pair 的位姿/分数/overlap/metrics）
- 代码：`experiments/freereg_coarsepose/diag_7scenes_failure_modes.py`、`diag_7scenes_depth_completeness.py`、`diag_7scenes_selected.py`、`idea-stage/figures/build_7scenes_failure_diag_notebook.py`

**输入契约 caveat（需要先闭环）**：当前 `config/7scenes.yaml` 给 RGB/depth 都设 `fx=585`；但数据生成脚本 `UniCorrn/data/datasets_generate_scripts/7scenes/build_cloud.py` 区分 depth `585` 与 RGB `525`，并有 depth→RGB 配准流程。离线 DA3-vs-GT 比较假设两者在同一像素射线、同一相机坐标和同一 depth 定义下；目前没有追溯 RGB 是否重映射/GT depth 是否已注册/DA3 resize-crop 与尺度恢复方式。因此 DA3 误差信号可能混入系统性预处理/坐标链误差；这**不消除**深层误差与失败的相关，但在把误差直接归因于 DA3 模型前必须先核验相机链。

---

## 1. 全量结果与四象限

统一 v2 协议（`eval_agreement_v2.py`）：`T_gt = inv(source_pose) @ target_pose`（cloud→image）；TF_GLOBAL 输出 `T_ours`（image→cloud，source→target），评测用 `T_est = inv(T_ours)`；RR 在目标 `cloud_*.npy` 上 `RMSE = sqrt(mean_i ||T_gt p_i - T_est p_i||^2) < 0.1m`。FreeReg raw 用保存的 pps/feat 跑 `PnP-RANSAC(SOLVEPNP_P3P, 50000, 8px)` 还原位姿。**raw 与 ours 使用同一 RR 定义与精度阈值，不能用“raw 位姿要求更松”解释差距。**

| 类别 | 对数 | ours RR | raw RR | ours RRE med | ours RTE med | ours RMSE med | raw RRE med | raw RTE med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **raw-only**（raw=1, ours=0） | 712 | 0 | 1 | 4.98° | 0.241 m | 0.183 m | 2.82° | 0.093 m |
| **both**（raw=1, ours=1） | 595 | 1 | 1 | 3.00° | 0.096 m | 0.065 m | 2.88° | 0.086 m |
| **ours-only**（raw=0, ours=1） | 356 | 1 | 0 | 3.55° | 0.104 m | 0.072 m | 6.53° | 0.226 m |
| **neither** | 966 | 0 | 0 | 6.39° | 0.269 m | 0.224 m | 7.80° | 0.277 m |

逐 scene 宏 RR（raw vs ours）：

| scene | FreeReg raw | TF_GLOBAL ours | gap (raw−ours) |
|---|---:|---:|---:|
| chess | .625 | .427 | +.199 |
| fire | .294 | .165 | +.129 |
| heads | .233 | .183 | +.050 |
| office | .638 | .644 | −.006 |
| pumpkin | .331 | .443 | −.111 |
| redkitchen | .584 | .280 | +.304 |
| stairs | .080 | .160 | −.080 |
| **macro** | **.3978** | **.3286** | **+.0692** |

**精确的观察**：raw-only 对中 raw 的位姿本身较准（中位 2.82°/.093m），而 ours 落在 4.98°/.241m；两者 RR 阈值一致，差距来自方法产生的位姿分布，而不是评测宽松度。（此前 v1 报告用 ours 统计解释 raw 阈值优势，已撤回。）

---

## 2. raw-only 失败分解：低旋转误差组 + 目标偏好错姿

对 712 raw-only 按 ours 的 RRE 分箱：

| RRE 分箱 | 对数 | 占比 | ours RTE 中位 | ours RMSE 中位 | 该箱中 `GT sel > ours sel` 占比 |
|---|---:|---:|---:|---:|---:|
| [0°, 5°) | 359 | 50.4% | 0.199 m | 0.165 m | **0.0%** |
| [5°, 15°) | 323 | 45.4% | 0.270 m | 0.189 m | 1.9% |
| [15°, 45°) | 18 | 2.5% | 0.457 m | 0.472 m | 11.1% |
| [45°, 180°] | 12 | 1.7% | 1.618 m | 1.398 m | 25.0% |

- **50.4% 的 raw-only 失败旋转误差 <5°**，但平移误差中位 0.199 m，记为**低旋转误差组**（不是已证实的“沿表面滑移”）。对该组的平移差做目标法向协方差前两个特征方向分解：`dnorm` 中位 0.195 m，`norm_span_frac` 中位 **0.671**，即约 67% 的平移差错落在前两个法向主方向张成的子空间，而非单一平面内；是否属于表面切向滑移需进一步逐点法向/切向分解，本报告不使用该命名下定论。
- 在 RRE<5° 的 359 对中，GT 的 `sel` 分数高于最终 ours 姿态的为 **0 对**；即这些“旋转对、平移错”的对里，保存的最终错误姿态在 D4/D5 目标上一致压过精确 GT。

**目标偏好错姿的可靠发现**：最终选择用 D5 composite `comp = sel + 0.05 * search`。712 raw-only 中 **最终错误姿态的 composite 高于精确 GT 的为 696/712（97.8%）**；精确 GT 高于最终错误姿态的仅 **16/712（2.2%）**（`sel` 口径 11/712=1.5%，`comp` 口径 16/712=2.2%）。  
**不能外推为“搜索失败仅占 2.2%”**：`C(T_ours) > C(T_gt)` 只说明精确 GT 被最终错误姿态压过，不能证明所有满足 RR 的姿态都更低分、也不能证明优化器已充分最大化目标；搜索不足与目标失配可同时存在。`c91d` 是一个直接例子：非 GT 的 raw 姿态 composite `.02815` 高于 ours `.02519` 且 raw 成功 → 该对确有可用好解被漏掉。另诊断中 `search` 分使用了默认 `sg=.15`，而实际 Stage 1 使用 `.20/.12`，所以 `search GT>ours` 55/712（7.7%）只是近似参考，不是实际各阶段搜索目标的完整诊断。RRE<5° 箱内 GT `sel` 压过 ours 为 0%，这一事实仍成立。

---

## 3. 结构重叠与目标分数：描述性证据及耦合 caveat

对每对，把 source 结构场点云按 GT/ours 变换到 target 结构点云，计算加权最近邻 `<0.10 m` 比例 `wfrac10`（raw-only n=712；both n=595）：

| 指标 | raw-only 中位 | both 中位 | AUC(raw-only vs both) |
|---|---:|---:|---:|
| GT 位姿加权 overlap `ov.gt.wfrac10` | **0.394** | **0.685** | **0.134** |
| ours 预测位姿加权 overlap `ov.ours.wfrac10` | **0.612** | 0.717 | 0.313 |
| GT 无权重最近邻距离中位 `ov.gt.med_d`（越小越贴合） | 更大 | 更小 | **0.860** |
| GT 反向无权重最近邻距离中位 `ov.gt.rev_med_d` | 更大 | 更小 | **0.857** |

**耦合 caveat**：`wfrac10` 的权重为 `wP² × wQ[NN(T)]²`，最近邻与归一化分母随姿态变化，优化后重合提高有选择效应，更密目标也提高命中率；它也不是实际 D4/D5 目标（目标是双向各向异性核 + 有向法向一致性）。因此不能把 `wfrac10` 与目标分数当作两份独立因果证据；`.10m` 仅作为离线描述指标，不用于推理门控或最佳阈值选择。无权重、双向的 GT 最近邻中位距离 AUC 分别为 `.860/.857`，说明源-目标在 GT 位姿下的几何失配确实存在，但这些统计仍不能单独判定失配来自源深度、目标表示还是相机链/标定。

---

## 4. 对“7Scenes 点云平面更完整、破碎更少”假设的检验

### 4.1 跨数据集看：7S 目标表面仅略平滑（不是巨大差异）
target rendered structural field 缓存统计（`structure_cache_stats_20261218.json`，pair 加权；`tr50` 是局部切向残差中位，越小越局部光滑；注意该缓存脚本中 `lam_top`/`dir_ratio` 的特征值命名与 `failure_modes_diag.py` 相反，本表不混用这两个字段）：

| 指标 | 7Scenes (2629 pairs) | ScanNet (551 pairs) |
|---|---:|---:|
| target `w_mean` | 0.3461 | 0.3547 |
| target `tr50` | **0.00443** | **0.00557** |
| source `tr50` | 0.00097 | 0.00042 |
| target cloud 点数中位（unique cloud: 544 / 247） | 15,802 | 14,592 |
| target cloud bbox 中位 | 4.22 m | 3.94 m |

7Scenes 目标表面的确平均更平滑（tr50 低约 20%），但 `tr50` 只测局部表面变化，不直接测量平面连通范围、缺口或重复结构；且 target field 经过 splat、nearest-fill 与平滑，纹理/权重经过秩归一化，测得“光滑”也包含表示构造效果。因此不能仅凭此表断定是原生点云更完整/少破碎。

### 4.2 在 7Scenes 内部：所选结构摘要对 raw-only vs both 无判别力，但不能排除结构机制
以 raw-only=1、both=0 做单变量 AUC（>0.5 越大越预测 raw-only；<0.5 反向）：

| 特征（来自 `failure_modes_diag.py`，全量 2629） | AUC | 说明 |
|---|---:|---|
| target `w_mean` | .505 | 无区分 |
| target `tr_med` | **.611** | raw-only 反而略**粗糙/多噪声** |
| target `lam_top`（最大特征值口径） | .461 | 无区分 |
| target `dir_ratio` | .483 | 无区分 |
| source `tr_med` | .615 | raw-only 略粗糙 |
| pair overlap | .437 | 无区分 |
| target cloud 点数（rawonly n 中位 18,395 vs both 14,153） | raw-only 更密 | 大/完整表面为错姿提供高重叠背景 |
| target cloud bbox（rawonly 4.50m vs both 3.82m） | raw-only 更大 | 同上 |

**判断**：
- 用户“7Scenes 平面更完整/破碎更少”的直觉在**跨库平均**上有一点点现象支持（7S 的 `tr50` 比 ScanNet 略低、w_mean 略低），但**幅度很小**，不足以单独解释 7S ours RR 比 ScanNet 低一大截（.3286 vs .6191）。
- **在 7Scenes 内部，本报告所选标量结构摘要不能解释 raw-only 与 both 的差异**；raw-only 的目标表面反而略粗糙、点云更密更大。
- **不能据此说“结构算子不是主要矛盾”**：这些摘要不直接测平面连通/重复/弱约束；跨云权重被秩归一化/最大值归一化压缩；单变量 AUC≈.5 不排除非线性或“深度偏差 × 平面退化”的交互；`wfrac10` 又有姿态耦合。**“完整大平面是错姿放大器”目前仍是待验证机制**，需在原始观测 cloud 与填充结构场上检查连续残差、法向一致性和局部弱约束方向来分辨伪解来自真实平面退化还是填充/权重/法向机制；本轮的 `.10m` 截断与 AUC 不能证明它。

---

## 5. 源 DA3 相对 GT 深度偏差：最强相关信号（但非已证因果）

离线用 GT 深度（诊断专用）统计源 DA3 深度误差（2629 pair 加权；`mae` 字段=**MedAE** 像素绝对误差中位，非均值；另给 `mean_ae`）：

| 指标 | raw-only (712) | both (595) | ours-only (356) | neither (966) | AUC(raw-only vs both) |
|---|---:|---:|---:|---:|---:|
| `ratio_med`（DA3/GT 中位比） | **0.9386** | 1.0011 | 0.9959 | 0.9427 | .235（反向 .765） |
| `mae`（MedAE, m） | **0.1434** | 0.0532 | 0.0537 | 0.1434 | **.865** |
| `mean_ae`（均值, m） | 0.1578 | 0.0730 | 0.0718 | 0.1576 | .875 |
| `mae_rel`（相对误差中位） | **0.0695** | 0.0302 | 0.0318 | 0.0765 | **.843** |
| `affine_s`（拟合 `DA3≈s·GT+b` 的斜率） | 0.8869 | 0.9110 | 0.9114 | 0.8807 | .386 |
| `affine_res_med`（仿射拟合残差中位, m） | 0.0407 | 0.0323 | 0.0342 | 0.0387 | .660 |
| `corr` | .9689 | .9728 | .9709 | .9586 | .431 |
| `valid_frac`（有效深度像素比例中位） | .899 | .888 | .880 | .892 | — |

说明：`affine_s` 含尺度/偏移拟合；`affine_mae` 旧字段是拟合曲线相对 GT 的偏差，不能当校正后残差。形状误差应结合 `affine_res_med` 等看；尺度、偏移、剩余形变需分开报告。表中 `ratio_med`/`MedAE` 强相关，且 `MedAE` AUC .865 是候选特征里最高之一；但 `ratio_med` AUC .235 与 `corr` .431 是反向/弱信号，说明并不是简单“整体缩放就能修好”，更多是复杂形状/像素误差。

逐 scene（pair 加权中位；MedAE 为像素绝对误差中位）：

| scene | ratio_med | MedAE (m) | mae_rel | affine_s | n pairs |
|---|---:|---:|---:|---:|---:|
| fire | .939 | .156 | .105 | .743 | 504 |
| redkitchen | .937 | .136 | .066 | .891 | 855 |
| stairs | .889 | .209 | .113 | .701 | 50 |
| heads | 1.173 | .150 | .173 | .977 | 60 |
| office | 1.002 | .054 | .030 | .911 | 508 |
| pumpkin | .990 | .072 | .030 | .917 | 305 |
| chess | 1.023 | .081 | .049 | .913 | 347 |

scene 内 AUC（`mae` 字段，raw-only vs both）：chess .630（112/105）、fire **.883**（117/31）、heads .958（12/2，负类仅 2 对）、office .681（81/243）、pumpkin .829（47/54）、redkitchen **.935**（339/160）、stairs 无法计算（4/0）。**fire、redkitchen 在 scene 内仍强相关**；heads/stairs 样本不足不能并列当稳定证据；chess 的 RR gap 其实是 19.9pp（不能因 depth AUC .63 说“chess 差距小”）；stairs DA3 ratio .889 有偏差但 ours RR .160 > raw .080，说明 scene 组成/目标视角/相对几何也在起作用。

**统计组成 caveat**：2629 pair 只有 507 个 unique source；raw-only 与 both **共享 113 个 source**（同一深度图在不同 pair/目标/视角下结果不同）。上表是 pair 加权统计，不能写成“507 个独立 source 的组间比较”；需要 source/序列聚类不确定性分析。结论是**条件在 raw 成功条件下，DA3 误差是失败最强相关信号之一，尤其在 fire/redkitchen 内**，不能单独证明 DA3 是唯一主因；目标表示、视角关系、相机预处理与交互未识别。

---

## 6. 代表失败 pair 观察（notebook 内有 2D/3D 图与深度图）

Notebook：`idea-stage/pilots/7scenes_failure_diag_20261218.ipynb`（已执行，含 plotly 输出；图像侧为源 RGB，点云侧为 target 结构点投影到图像平面；3D 图为 target 相机系下的 structure alignment；`be727` 给出 DA3 深度与 GT 深度分别单独显示及比值图）。

| pair | scene | overlap | ours (RRE/RTE/RMSE) | raw (RRE/RTE/RMSE) | GT sel score | ours sel score | GT wfrac10 | ours wfrac10 | DA3 ratio / MedAE / rel | target K / pi_top3 / tr_med |
|---|---|---:|---|---|---:|---:|---:|---:|---|---|
| `c91d…` | redkitchen | .539 | 165.5° / 2.650m / 2.134 | 3.04° / .150m / .076 | **.0202** | **.0192** | .666 | .230 | .959 / .087m / .041 | K5 / .932 / .0051 |
| `55d…` | office | .517 | 118.2° / 1.454m / 1.312 | 7.19° / .251m / .088 | .0185 | **.0246** | .628 | .519 | .954 / .064m / .047 | K5 / .795 / .0029 |
| `698…` | fire | .517 | 58.7° / .658m / .770 | 5.65° / .135m / .058 | .0106 | **.0212** | .646 | .456 | .951 / .086m / .055 | K4 / .821 / .0044 |
| `be727…` | fire | .526 | **1.17° / .554m** / .548 | 3.51° / .081m / .044 | .0148 | **.0271** | **.161** | **.775** | **.731 / .512m / .270** | K5 / .779 / .0044 |
| `cf3b…` | chess | .506 | 42.6° / .402m / .802 | 3.72° / .041m / .060 | .0164 | **.0187** | .284 | .287 | 1.052 / .121m / .066 | K5 / .820 / .0037 |
| `0b88…` | redkitchen | .686 | 6.56° / .240m / .183 | 2.54° / .098m / .089 | .0189 | **.0229** | .421 | .577 | .955 / .084m / .049 | — / — / .0036 |

逐类观察：
- **`be727`（fire，最直观机理样本）**：ours 旋转仅 1.17°、平移错 0.554m；源 DA3 深度中位压缩到 0.731× GT，MedAE .512m、meanAE .499m；仿射尺度斜率 .570、残差中位 .0252m、corr .905。GT 位姿下 source-target wfrac10 只有 .161，错位姿 .775，目标 sel 从 .0148 翻倍到 .0271 → 优化器在几何似然上“正确”收敛到错平移；无权重 GT 最近邻中位距离 .353m 也显示 GT 下几何失配很大。
- **`698`/`55d`/`cf3`/`0b88`**：DA3 ratio .95–1.05、MedAE .064–.121m，并非整体尺度大错，但 corr .94–.98、仿射残差 .022–.096m、形状误差 + 完整重复平面使错姿目标分高于 GT（`698` .0212 vs .0106 2×；`55d` .0246 vs .0185；`cf3` .0187 vs .0164）。`cf3` GT 与 ours wfrac10 相近（.284 vs .287）但目标仍偏好 ours，说明表面距离在重复平面有歧义；`0b88` GT wfrac10 .421 < ours .577。
- **`c91d`（少数精确 GT 压过最终位姿的样本，但非唯一原因）**：GT 的 sel .0202 / search .1507 / comp .0278 高于 ours 最终姿态的 .0192/.1192/.0252（目标函数偏好 GT，但最终搜索没落在 GT 盆地）；同时 raw 非 GT 姿态 composite .02815 也高于 ours，说明存在可用好解被漏掉；这类精确 GT 压过最终姿态的全量只有 16/712 comp（或 11/712 sel），不能当搜索失败占比。另一对 `8071…`（redkitchen，DA3 ratio .932、MedAE .150m、rel .070、GT sel .0121 > ours .0111）同属搜索漏盆地候选。

---

## 7. 综合归因与边界（严格按当前证据）

**可靠发现**
1. **D4/D5 几何目标在大多数 raw-only 失败对上偏好最终错误姿态**：696/712（97.8%）最终错误姿态 composite > 精确 GT；仅 16/712（2.2%）精确 GT 的 composite 压过最终姿态。低旋转误差组（50.4%）里 GT `sel` 压过 ours 为 0%。这是与归因不冲突的强事实：优化器基本在最大化目标，目标本身在源-目标失配下把错姿排前。
2. **源 DA3 vs GT 深度误差与失败强相关**：MedAE AUC .865、相对 MedAE AUC .843；raw-only 中位 ratio .939/MedAE .143m/rel .0695 vs both 1.001/.053m/.030；scene 内 fire .883、redkitchen .935 仍强。GT 下无权重最近邻中位距离 AUC .860（反向 .857），说明存在真实几何失配，不只 `.10m` 截断造成。
3. **raw 的精确率/协议与 ours 相同**：raw 在 raw-only 对的中位 RRE/RTE 2.82°/.093m 确实贴近正确几何；不能归因于评测宽松。

**未建立 / 需撤回或降级为待验证**
- 不能把 1.5%–2.2% 解读为搜索失败占比；搜索遗漏与目标失配可同时存在；`search` 分使用了默认 `sg=.15`，Stage1 实际 `.20/.12`，未做全阶段搜索审计。
- 不能把 DA3 误差直接定为唯一主因：统计条件于 raw 成功、pair 加权且 113/507 source 交叉；相机/深度坐标链未闭环；未做受控深度替换；不能排除目标表示/视角/标定/预处理交互。
- 不能撤回“结构算子不是主要矛盾”的谨慎性：本报告只能说明所选标量结构摘要（w_mean/tr/lam/dir）不能解释 raw-only vs both，不能排除平面连通/重复结构退化或深度偏差×平面交互；**“完整大平面是放大器”仍是待验证机制**，`.10m`/加权 overlap 非独立因果证据。
- 不能把 raw 说成整个流程不依赖单目深度：raw 的匹配特征来自 ZoeDepth 派生的 FCGF；准确说法是 **raw 的位姿求解用 2D-3D 对应 + PnP-RANSAC，不直接把源单目深度当作 3D 点云与 target 对齐**，而 ours 的 D4/D5 直接对齐源 DA3 3D 结构点云，因此对 DA3 尺度/形状误差更敏感。完整归因还需区分 ZoeDepth 与 DA3 的差异/匹配能力差异。

**边界**：离线相关归因；GT 深度/位姿只在诊断中使用，不进入推理；不使用新阈值做门控；未改默认方法/缓存；未训练。

---

## 8. 下一步最小补证（不缩小问题范围、不调阈值、不使用 GT 推理；本轮未执行）

| 补证 | 具体执行 | 能回答的问题 |
|---|---|---|
| 定义/统计闭环 | 核对相机链（RGB 525/depth 585/配准与 DA3 resize-crop）；报告四象限/逐 scene/source 等权与 source 聚类不确定性；统一特征名称口径 | 相关有多少来自相机链/组成/预处理 |
| 搜索与选择审计 | 全量离线比较已有非 GT raw 姿态与 ours 的 composite（只用于归因，不进入方法推理）；从 raw 姿态运行固定预算现有优化并记录分数/位姿轨迹，最后再算 GT 误差 | 是否存在被漏掉的好解/优化把好解推坏 |
| 深度干预 | 固定其余流程/种子/预算，只替换源深度（Zoe vs DA3 等已有缓存），并做“是否加入 raw 候选”的交叉对照（诊断口径） | 深度替换收益与对应/候选补充收益各占多少 |
| 几何机制检查 | 在原始观测 cloud 与填充结构场上分别检查连续残差、法向一致性、局部弱约束方向 | 伪解来自真实平面退化还是填充/权重/法向机制 |

优先支持后续（若重启此分支）探索“把源深度尺度作为待估计量而非精确米制事实”的连续、无训练、无硬门控方案；同时必须用上述对照拆开“新增对应/候选”与“深度处理”的收益。**本轮不实施新分支，也不在 D4 权重/结构核上继续盲调。**

**当前可采用的结论表述**：
> 当前 D4/D5 在多数 raw-only 对上将最终错误姿态排在精确 GT 之前（composite 696/712=97.8%），且失败与源预测深度误差显著相关，尤其在 fire/redkitchen 内。源深度失配是优先验证机制；目标表示、几何退化、相机链预处理与搜索遗漏的独立贡献尚未识别。“7S 平面更完整/少破碎”在跨库平均上仅略成立（tr50 .00443 vs .00557），scene 内所选结构摘要无法解释失败，完整平面作为放大器仍待验证。

---

## 9. 复现

```bash
# 0) 离线诊断数据（GT 仅用于评测/归因，不进入推理）
python experiments/freereg_coarsepose/diag_7scenes_failure_modes.py
python experiments/freereg_coarsepose/diag_7scenes_depth_completeness.py
python experiments/freereg_coarsepose/diag_7scenes_selected.py
# 1) 重建并执行可视化 notebook
python idea-stage/figures/build_7scenes_failure_diag_notebook.py
jupyter nbconvert --to notebook --execute --inplace idea-stage/pilots/7scenes_failure_diag_20261218.ipynb
```

> 备注：`idea-stage/pilots/7scenes_failure_diag_20261218.ipynb` 约 31 MB（plotly 输出），按项目 Git 规则不提交 ipynb，图可由上述脚本重建。  
> `diag_7scenes_selected.py` 的 `diag_selected_structure_20261218.json` 若不存在需先由对应结构诊断脚本生成；它只做 merge，不能凭空生成 0b88 detailed 字段（0b88 在报告中用 failure_modes/DA3 数据）。  
> 离线诊断不引入新方法/不调默认参数；默认仍为 `TGT_CONF_ADAP_V2 + base D4/D5`。
