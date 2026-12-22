# Target 结构场重设计：跨 7Scenes/ScanNet 同时成立（2026-12-17）

## 研究动机

上一轮 `CLOUD_TGT`（原生 3D 点云 kNN k=20 PCA + 连续特征）只在 7Scenes SUBSET140 上看起来改善（RR .2786→.2929，RRE 11.09→5.86°），却在 ScanNet 31 对隔离（RENDER .7097 vs CLOUD .5161）和全量 ScanNet（.5781→.4539）显著退化。用户明确要求：重新设计 target 结构场，必须同时在 7Scenes 和 ScanNet 成立，不能把单数据集收益包装成改进。

本实验目标：理解 CLOUD_TGT 在 ScanNet 失效的原因，设计并验证同时跨两个数据集不退化（并争取提升）的 target 连续结构场；保持 training-free、无 GT 推理、无阈值分类。图像侧不变（RGB+DA3 源深度）。D4/D5 默认固定为当前标量 immediate 配置，避免加速/更新策略混杂。

## 模型/推理流程图

![target struct v2 flow](figures/target_struct_v2_flow.png)

（脚本 `idea-stage/figures/draw_target_struct_v2.py`，输出 `idea-stage/figures/target_struct_v2_flow.png`。）

## 实验代号

| 代号 | 含义 |
|---|---|
| `TGT_RENDER` | 当前默认 target 结构场：目标点云 z-buffer 渲染 depth + 空洞最近邻填充 + D1–D3 |
| `TGT_CLOUD_K20/50/100/200` | 直接目标点云 kNN PCA 法向/连续特征，仅改变邻域尺度 k（无阈值） |
| `TGT_CLOUD_MULTI` | 多尺度法向/特征融合候选（由消融结果决定具体公式，不改 D4/D5） |
| `TGT_RENDER_V2` | 改进渲染/空洞/法向连续场路线（如半径/填充/中值/连续置信权重），双数据集对比 |
| `TGT_RENDER_MULTI` | 多渲染/多尺度结构场连续融合（合并多个渲染变体的结构点与连续权重，作为对渲染参数/分辨率的鲁棒集成；不在任何单数据集独有参数上收敛） |
| `EVAL_BOTH` | 7Scenes SUBSET140 与 ScanNet 31 对（每 scene 1 对）双数据集同协议对比；通过后再跑全量 ScanNet 551 |

## 评测口径

- 统一 v2 direct-pose 协议（`eval_agreement_v2.eval_ours_pair`，失败/无位姿 RR=0、bad_pose=True）；逐 scene 宏平均；同时报告逐对 lost/gained。
- 先做 GT 离线诊断（仅评估，不参与求解）：比较候选 target 场对同一 GT 位姿/identity 的连续目标分数与局部优化行为，但不能代替搜索实验。
- 预注册验收：候选必须在 7Scenes SUBSET140 与 ScanNet 31 对同时不弱于 TGT_RENDER（RR 不降，RRE/RTE 不升），再跑全量 ScanNet 551；否则记录为负结果。

## 当前进度

- 已建立候选流程与诊断口径，下一步运行邻域尺度消融与双数据集 solver 对比。

## 诊断与筛选结果（2026-12-17）

### 修复后 CLOUD_TGT 复核（v2 PCA 自点排除等修复）
- 7Scenes SUBSET140：`CLOUD_TGT`（k=20 新缓存，标量 immediate）RR .2714 / RRE 7.98° / RTE .240m / bad121；对比 `RENDER_TGT` RR .2786 / 11.09° / .263m / bad123 → 修复自点偏差后，旧“RR/RRE 都提升”不再成立（RR 反而略低，仅 RTE/RRE 部分更好）。
- ScanNet 31 对：`CLOUD_TGT` k=20 `.5161/3.65°/.285m`；k=100 `.4516/4.34°/.191m`；k=200 `.4516/4.48°/.193m`；`RENDER_TGT` `.7097/3.02°/.1225m`。增大 k 提高 GT 分数但不能恢复求解 RR → 直接 3D PCA 路线不成立。
- 结论：舍弃 CLOUD_TGT 作为通用 target 结构场。

### 渲染与连续结构场候选（小样本筛选：7Scenes 28 对 / ScanNet 31 对，标量 immediate）

| 候选 | 7S RR | 7S RRE | 7S RTE | 7S bad | SN RR | SN RRE | SN RTE | SN bad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TGT_RENDER`（r2 fill） | .2143 | 17.81 | .307 | 25 | **.7097** | 3.02 | .1225 | **13** |
| r1_fill | .3214 | 17.06 | .320 | 24 | .5806 | 3.61 | .143 | 19 |
| r3_fill | .2857 | 16.10 | .341 | 24 | .6452 | 3.04 | .133 | 15 |
| r2_nofill | .2857 | 5.81 | .251 | 23 | .5484 | 3.38 | .186 | 22 |
| r2_median | .3571 | 11.71 | .250 | 20 | .5806 | 3.78 | .142 | 17 |
| r2_gauss8（纯conf floor0） | .3214 | 11.10 | .270 | 23 | .6129 | 3.38 | .140 | 17 |
| smooth_sigma1 | .4286 | 11.03 | .230 | 20 | .6452 | 3.12 | .134 | 17 |
| smooth_sigma2 | .2857 | 11.61 | .254 | 22 | .6129 | 2.91 | .131 | 14 |
| mesh（Delaunay 线性插值） | .2857 | 10.87 | .279 | 20 | .7097 | 3.09 | .128 | 13 |
| conf8f5（固定8px, floor .5） | .4286 | 6.36 | .240 | 21 | .6129 | 3.19 | .133 | 15 |
| confadf0（自适应中位孔距, floor0） | .2857 | 5.25 | .241 | 23 | .7097 | 3.15 | .142 | 18 |
| aa_confr35f5（3.5×投影点距, floor .5） | .3214 | 6.24 | .274 | 23 | .6774 | 2.68 | .1224 | 14 |
| multi123/multi12/multi23 | .286/.357/.321 | 16.6/5.97/11.2 | - | - | .645/.613/.645 | 3.30/3.44/3.08 | - | - |

- **重复点合并警告**：早期 `mix_gauss`（直接 concat 两个相同网格缓存）出现 RR 7S .357/SN .710 的结果，是相同坐标不同权重的 KDTree 并列选择伪影；已改为按坐标去重/独立种子多尺度缓存 `multi*` 与干净单缓存 `conf*`，不得引用 mix_gauss/mix_median 旧结果。
- **大样本验证**（7Scenes SUBSET140 与 ScanNet 93 对=每 scene 3 对，标量 immediate）：
  - `TGT_RENDER`：7S140 RR .2786/RRE 11.09°/RTE .263/bad123；SN93 RR .6022/RRE 6.36°/RTE .169/bad50。
  - `conf8f5`：7S140 RR .3286/RRE 6.00°/.221/bad118（全指标提升）；SN93 RR .5806（-0.0216，约 2 对）/RRE 4.73°/.161/bad48（除 RR 外均改善）。
  - `confadf0`：7S140 .300/6.69°/.247/bad115；SN93 .5699/5.34°/.174/bad60（RR/bad 退化）。
  - `confr35f5`（连续置信权重按 `sigma=3.5×投影点中位像素间距` 密度自适应，floor .5）：7S140/SN93 验证进行中。

## 当前原则判断
- 任何只在 7Scenes 好、ScanNet 退化的固定像素/固定平滑参数不采纳；
- 候选必须具备 **尺度/密度/分辨率自适应**（置信距离按投影点局部/中位像素间距归一化、网格由输入分辨率/K 给出），具有跨传感器（后续 RGBDv2/TUM/12Scenes）可迁移性；当前先不在这些数据集上测试。

## 新候选：TGT_CONF_ADAP（密度/分辨率自适应的渲染目标结构场）

### 研究动机与泛化设计
- 不是针对 7Scenes/ScanNet 调参，而是从几何可观测尺度构造连续置信：
  1. 目标点云投影后估计**投影点中位最近邻像素间距** `s_px`（随分辨率、深度、点密度自适应）；
  2. z-buffer splat 半径按图像尺寸缩放 `max(1, round(2*min(H,W)/480))`（480p 时为2px），避免固定像素常量；
  3. 空洞最近邻填充距离 `dist_px` 只作为连续证据：`conf = exp(-0.5*(dist_px/(3.5*s_px))^2)`，再以 `wP *= 0.5 + 0.5*conf` 将未加权与置信证据连续平均（无硬阈值分类）；
  4. 目标侧 D1–D3 与源侧完全同构（同一套局部特征/BIC概率平面/连续边缘场），因此不引入跨模态特征分布偏移；
  5. 不使用 GT/训练/人工阈值；H/W 与 K 由输入图像与目标相机内参提供（当前 7Scenes/ScanNet 为 480×640；新数据集按实际分辨率传入，不写死）。
- 结构图：`idea-stage/figures/target_conf_adaptive_flow.png`；代码：`experiments/freereg_coarsepose/target_rendered_field.py`、`build_rendered_target_cache.py`（D4/D5 保持标量 immediate 默认，不混入加速/更新策略）。

### 筛选结果（标量 immediate，修复后 bench_tf_variants）
| 集合 | 配置 | RR | RRE | RTE | bad_pose |
|---|---|---:|---:|---:|---:|
| 7Scenes SUBSET140 (n=140) | RENDER_TGT 基线 | .2786 | 11.09° | .263 m | 123 |
| 7Scenes SUBSET140 (n=140) | **TGT_CONF_ADAP** | **.3214** | **7.12°** | **.243 m** | **114** |
| ScanNet 93 (31 scenes×3) | RENDER_TGT 基线 | .6022 | 6.36° | .169 m | 50 |
| ScanNet 93 (31 scenes×3) | **TGT_CONF_ADAP** | **.6237** | **4.53°** | **.157 m** | **50** |

- TGT_CONF_ADAP 在两个数据集大样本筛选上同时不退化并多数提升：7Scenes RR +.043、RRE -3.97°、RTE -.020m、bad -9；ScanNet 93 RR +.022、RRE -1.83°、RTE -.012m、bad 持平。
- 逐对 RR：7Scenes140 lost 8 / gain 14（net +6），ScanNet93 lost 5 / gain 7（net +2），两项均净增。
- 注：此前小样本 7Scenes28/ScanNet31 上 confr35f5 为 RR .321/.677 vs 基线 .214/.710（ScanNet 小样本略低1对），大样本 93 上反超至 .6237 vs .6022，说明小样本涨落大，必须以 140/93 及全量验证为准。
- 尚未测试 RGBDv2/TUM/12Scenes（按用户要求当前不测）；方法参数全部为相对图像/投影点间距的无量纲比率，预期迁移性来自尺度归一化与源/目标对称特征；是否真正迁移需后续数据集验证，不能现在宣称。

### 全量验证状态
- **ScanNet 551 全量（v2 协议，标量 immediate）**：`TF_GLOBAL_CONF_ADAP` RR .6135 / RRE 5.37° / RTE .164 m / bad_pose 324；旧 `TGT_RENDER` TF_GLOBAL RR .5781 / RRE 6.10° / RTE .168 m / bad_pose 321（逐 scene 宏平均；IR/FMR=N/A）。即 RR +.0354、RRE -0.73°、RTE -.004m，bad_pose +3 对；详见 `output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap.json`。
- 7Scenes 全量 2629 对仍在运行（标量 immediate）。

## 全量 v2 结果与筛选外 holdout（TGT_CONF_ADAP，旧冻结缓存支撑版本；2026-12-17）

| 数据集/集合 | 方法 | n | RR (macro) | RRE mean/median | RTE mean/median | bad_pose | 说明 |
|---|---|---:|---:|---:|---:|---:|---|
| 7Scenes test overlap50 | RENDER_TGT | 2629 | .3130 | 8.71°/5.35° | .241/.193 | 2135 (.8389) | 旧默认 TF_GLOBAL |
| 7Scenes test overlap50 | **TGT_CONF_ADAP** | 2629 | **.3296** | **8.62°/5.58°** | .245/.191 | 2153 (.8423) | RR +.0166；RRE -0.09°；RTE +.004/bad +18 |
| 7Scenes holdout（剔除筛选140） | RENDER→CONF | 2489 | .3137 → **.3303** | 8.29° → 8.65° | .236 → .244 | 2012 → 2039 | 逐对 RR: 165 丢 / 175 增（净+10）；RRE/RTE 略退 |
| ScanNet test overlap50 | RENDER_TGT | 551 | .5781 | 6.10°/3.19° | .168/.126 | 321 (.5766) | 旧默认 TF_GLOBAL |
| ScanNet test overlap50 | **TGT_CONF_ADAP** | 551 | **.6135** | **5.37°/3.27°** | **.164/.127** | 324 (.5842) | RR +.0354；RRE -0.73°；RTE -0.004；bad +3 |
| ScanNet holdout（剔除筛选93） | RENDER→CONF | 458 | .5649 → **.5946** | 6.12° → **5.65°** | .174 → **.172** | 271 → 274 | 逐对 RR: 33 丢 / 41 增（净+8） |

- 两句结论：**RR 在 7Scenes/ScanNet 全量及筛选外 holdout 均提升**；ScanNet RRE/RTE 与 holdout RRE/RTE 改善，7Scenes 全量 RRE 基本持平但 RTE/bad_pose 轻微退化。因此 TGT_CONF_ADAP 可作为双数据集同时成立的 target 结构场候选，但并非全指标支配 RENDER_TGT；是否设为默认需结合后续任务权衡。
- 评审（gpt-6-astra max）核对：存在 `conf_ratio=3.5, conf_floor=0.5` 为两数据集共用但经筛选定下的超参数、splat 半径未在非 480p 数据上验证、旧 `spacing_px` 可能被不可见远层/重复投影到同像素点塌缩的问题（已新增 pre-splat z-buffer support 版本 `tgt_conf_adap_v2`：间距/置信距离共用 pre-splat 去重 visible support；140/93 复测进行中）；缓存元数据校验/解析内参等工程项待补。RGBDv2/TUM/12Scenes 按要求未测试，迁移性仍仅是设计假设。

## 评审修复后 pre-splat 支撑版本复核（tgt_conf_adap_v2，2026-12-17）

按 Codex 评审修复 `target_rendered_field.py`：`spacing_px` 与置信距离 `dist_px` 均来自 **pre-splat 去重 z-buffer visible support**（不再受不可见远层/重复投影同像素点塌缩影响；`dist` 不再从 splat 扩张掩码起算；回索引用 `P` 原始 z 一致投影）。缓存 `tgt_conf_adap_v2` 在两筛选集复测（标量 immediate，统一 bench）：

| 集合 | RENDER_TGT 基线 | TGT_CONF_ADAP（旧支撑） | **TGT_CONF_ADAP_V2（pre-splat 支撑）** |
|---|---:|---:|---:|
| 7Scenes140 RR / RRE / RTE / bad | .2786 / 11.09° / .263 / 123 | .3214 / 7.12° / .243 / 114 | **.3286 / 7.94° / .238 / 116** |
| ScanNet93 RR / RRE / RTE / bad | .6022 / 6.36° / .169 / 50 | .6237 / 4.53° / .157 / 50 | **.6129 / 4.32° / .164 / 48** |

- V2 在 7Scenes140 与 ScanNet93 两集合相对 RENDER_TGT 仍是 RR/RRE/RTE/bad 全指标改善；与旧支撑版本略有波动（7S RRE 7.94 vs7.12，SN RR .6129 vs .6237），不做逐数据集选择，采用修复后的 pre-splat 版本作为最终代码默认。
- 说明：pre-splat 版本（最终代码默认）现已完成全量 7Scenes 2629 与 ScanNet 551 v2 评测，见下节；旧支撑版本全量表仅作历史对照。


## pre-splat V2 全量 v2 评测最终结果（2026-12-18）

评测文件：
- 7Scenes：`output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json`
- ScanNet：`output/freereg_coarsepose/scannet_2d3d/compare_scannet_test_overlap50_agreement_v2_conf_adap_v2.json`

| 数据集/集合 | 方法 | n | RR (macro) | RRE mean/median | RTE mean/median | bad_pose | 逐对 RR (lost/gain/both/fail) |
|---|---|---:|---:|---:|---:|---:|---|
| 7Scenes 全量 | RENDER_TGT | 2629 | .3130 | 8.706°/5.346° | .2410/.1927 | 2135 (.8389) | - |
| 7Scenes 全量 | **CONF_ADAP_V2** | 2629 | **.3286** | **8.279°/5.388°** | **.2402/.1927** | **2112 (.8280)** | 184/187/764/1494 (net +3) |
| 7Scenes holdout（去筛选140） | RENDER→V2 | 2489 | .3137 → **.3248** | 8.29° → **8.27°** | .236 → .239 | 2012 → **1996** | - |
| ScanNet 全量 | RENDER_TGT | 551 | .5781 | 6.099°/3.187° | .1684/.1260 | 321 (.5766) | - |
| ScanNet 全量 | **CONF_ADAP_V2** | 551 | **.6191** | **4.959°/3.051°** | **.1679/.1268** | **319 (.5549)** | 37/39/303/172 (net +2) |
| ScanNet holdout（去筛选93） | RENDER→V2 | 458 | .5649 → **.6068** | 6.12° → **5.21°** | .174 → .174 | 271 → 271 | - |

- 最终代码默认（pre-splat visible support 支撑）已完成两数据集全量 v2 复跑：7Scenes 全量 RR +.0156、RRE -0.43°、RTE -0.0008、bad_pose -23；ScanNet 全量 RR +.0410、RRE -1.14°、RTE -0.0005、bad_pose -2；筛选外 holdout RR 也均提升（7S +.0111，SN +.0419），7S holdout RTE 微升 .003、SN holdout RTE 持平。
- 逐对 RR 净增在宏平均上被小场景放大：7S/SN 全量产对 net 分别 +3/+2（场景等权宏平均提升更多），如实记录。
- 计时（标量 immediate，本机重负载）：7Scenes 全量 32 并行 wall 1353.2s、mean 16.39s；ScanNet 551 16 并行 wall 623.5s、mean 17.87s。


## 默认启用（2026-12-18）
- 用户确认将 `TGT_CONF_ADAP_V2`（pre-splat visible support + 密度自适应连续置信）设为默认 target 结构场；`run_7scenes_thresholdfree.py`、`run_scannet_thresholdfree.py`、`bench_tf_variants.py` 的默认 `target_dir` 已改为 `structural_cache/tgt_conf_adap_v2`；旧 `structural_cache/tgt` 仅保留作 RENDER_TGT 基线与消融。
- early v1 vs final 问题（scene0197_01:0->5）尚未解决：此前仅定位到 D4/D5 sharp 权重/有限支撑目标偏置及其选择准则变化，本轮默认替换只改 target 结构场，未修改该目标函数/候选选择逻辑；不能宣称该 pair 现象已修复。
