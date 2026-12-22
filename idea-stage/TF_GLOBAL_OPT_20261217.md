# TF_GLOBAL 优化：目标结构场与 D4 粗到细搜索（2026-12-17）

## 研究动机

当前 TF_GLOBAL 在统一 v2 协议下已超过 FreeReg raw 与 identity，但落后于 DA3+剪枝 B，且单对推理 ~15–16 s、FPS 约 2–2.4 pair/s（大批量并行口径），主要瓶颈有两处：
1. 目标点云侧原先把 dense depth 当图像栅格重新做 D1–D3 结构场（`build_structural_cloud`），既丢弃原生 3D 点云几何、又引入栅格/采样开销；直接使用目标点云原生 3D 邻域可得到更贴近真实几何的连续结构场，且不需要渲染 target 深度。
2. D4 的全局 differential evolution 在 2 seeds × 2 sigmas × 35 iter × pop10×6 维上做全量目标打分，耗时占主要部分；简单降低全流程预算会明显掉点（已测 fast1 RR .214、fast2 RR .150、vB RR .229），说明不能直接削减同一预算，而应把“候选发现”和“全量评分/精化/选择”解耦：粗阶段只负责提出候选，后续用全量连续似然筛选/精化/选择。

## 模型/推理流程图

![tfopt flow](figures/tfopt_cloud_hierarchical_flow.png)

（脚本 `idea-stage/figures/draw_tfopt_hierarchical.py`，输出 `idea-stage/figures/tfopt_cloud_hierarchical_flow.png`。）

实际推理流程（训练无关，无 GT/人工标注/阈值分类）：
- 源端：RGB+DA3 深度 `Ds/Ks` → D1 连续特征、D2 BIC 平面混合、D3 tie-aware 幅度-秩连续边缘场 → 采样结构点 `P,NP,wP`。
- 目标端新方案 `CLOUD_TGT`：直接读目标点云原生 3D 点（不经过 target 深度栅格）；kNN k=20 局部 PCA 法向（朝相机一致）、连续特征 `sqrt(lambda0)`、`lambda0/sum(lambda)`、邻域法向差、邻域 log-depth std，以 tie-aware 秩×幅度融合为连续边缘权重，采样 2500 点 → `Q,NQ,wQ`。
- D4 粗到细 `HIER_H*`：
  - Stage 1a（coarse proposal）：在 `SO(3)×R^3` 用较低 `coarse_n_eval/coarse_maxiter/coarse_popsize` 的连续 robust 目标做 DE；保留 raw 与粗 IRLS 候选；仅用于提出候选。
  - Stage 1b（full re-rank/refine）：所有候选（含 identity）用全量 `sel_n_eval` 目标打分，保留 top `full_top`，并用全量目标 IRLS 精化。
  - Stage 2：对 top `stage2_top` 候选固定旋转，在全量锐利连续似然下进行 3D 平移 DE。
  - D5：对所有候选（含 identity）用全量复合分数 `sharp + 0.05*robust` 选 MAP；输出 source→cloud 的 4×4 位姿。
- 约束：粗阶段只改变搜索提案；所有评分、精化、选择均为全量连续似然，不引入几何阈值分类、不使用 GT、不训练。

## 实验代号映射

| 代号 | 含义 |
|---|---|
| `RENDER_TGT` | 原目标深度栅格 + D1–D3 结构场（`structural_cache/tgt`） |
| `CLOUD_TGT` | 直接目标点云原生 3D 结构场（`structural_cache/cloud_tgt`） |
| `HIER_H*` | D4 粗到细预算配置（具体 JSON 参数见结果节） |
| `SCALE` | `search_scale=True, scale_bound=0.25` 的尺度自由度变体 |
| `SUBSET140` | 7Scenes test matchable+overlap≥0.5 固定分层子集（每 scene 20 对，共 140 对，`output/freereg_coarsepose/manifests/7scenes_subset_bench140.json`） |

## 代码

- `experiments/freereg_coarsepose/cloud_structure.py`：目标点云原生结构场。
- `experiments/freereg_coarsepose/build_cloud_structural_cache.py`：构建 cloud_tgt 缓存。
- `experiments/freereg_coarsepose/continuous_global.py`：新增可选 `sel_n_eval/refine_iters/stage2_maxiter/stage2_popsize` 及粗到细参数（默认保持基线行为）。
- `experiments/freereg_coarsepose/bench_tf_variants.py`：固定子集并行基准（direct-pose v2 协议口径）。

## 评测口径

`SUBSET140` 上按 `eval_agreement_v2.py` 同口径：`T_gt=inv(image_pose)@cloud_pose`，`T_est=inv(T_ours)`，在目标 `cloud_*.npy` 上 RMSE<0.1m 记 RR=1，RRE/RTE 对全部有效位姿计算后逐 scene 均值再跨 scene 宏平均；无对应输出 IR/FMR=N/A。计时受共享机器负载影响，最终加速以同批独立运行为准。

## 当前状态

- 已完成 `CLOUD_TGT` 在 `SUBSET140` 的初测、预算/尺度实验及 Codex 评审修复；后文记录 ScanNet 跨数据集反转与修复后结果。

## 初测结果（SUBSET140，旧 cloud v1 缓存/旧代码；结论已被文末“跨数据集反转”与 Codex 修复更正，见文末）

| 配置 | macro RR | macro RRE | macro RTE | mean_time_s | 说明 |
|---|---:|---:|---:|---:|---|
| `RENDER_TGT`（原目标渲染结构场） | .2786 | 11.09° | .263 m | 15.4 | 原基线 |
| `CLOUD_TGT`（直接目标点云结构场，原预算） | .2929 | **5.86°** | **.243 m** | 15.4 | 精度明显改善，目标结构场缓存构建 0.12s vs 0.54s/cloud |
| `CLOUD_TGT + VEC_TW4`（vectorized=True, tree_workers=4，完整预算） | .2857 | 6.14° | .248 m | 6.6 | 单对同负载 9.1s→4.5s；RRE/RTE 接近原预算 |
| `VEC_TW4 + stage2_top=8` | .2929 | 6.99° | .246 m | 8.4 | RR 持平基线，RRE 变差，不采用 |
| `HIER_H1` coarse_n_eval=100, maxiter18, pop6 | .179 | 6.83° | .263 m | 4.2 | 粗预算候选筛选掉点严重 |
| `HIER_H2` coarse_n_eval=200, maxiter22, pop8 | .221 | 6.67° | .252 m | 6.1 | 仍明显掉点 |
| `HIER_H2I150` + coarse_importance=True | .214 | 8.86° | .264 m | 5.5 | 重要性采样粗阶段仍掉点 |
| `VEC_1SIG` vectorized tw4 + sigmas=(0.16,)（单 sigma） | .236 | 7.37° | .266 m | 4.2 | 少一半全局探索仍掉点，不采用 |
| `SCALE` search_scale=True, bound=.25 | .007* | — | — | 9.5 | 139/140 输出 det^(1/3)≠1，不满足 rigid SE(3) valid_T；按 rigid 协议无效 |

- **目标结构场**：直接原生 3D 点云结构场在相同预算下把 RRE 从 11.09° 降到 5.86°、RTE .263→.243m、RR .279→.293，说明原先把目标点云当栅格投影丢掉原生 3D 几何是主要误差源之一。
- **加速**：向量化 `score_batch` 与 `score` 数值一致（maxdiff <1e-17）；`vectorized + tree_workers=4` 保持完整预算且质量接近（RR -1/140，RRE +0.28°），单对延迟约 2x 降低。简单粗到细/降 n_eval 会掉 RR 的主因是粗阶段找到的候选盆地变差；曾尝试 importance 采样仍掉点，说明不能仅靠粗阶段随机子集替代全量连续似然搜索。
- **尺度自由度**：`SCALE` 在 7D（旋转+平移+log scale）DE 下倾向估计非 1 尺度（min .784 / med 1.050 / max 1.282），导致 139/140 位姿不再是刚体变换（det^(1/3) 分布 min .784/med 1.050/max 1.282），`valid_T` 判无效、RR .007；即使按非刚体矩阵直接算，140 对 median RRE 22.85° / RTE .198m，明显差于 VEC_TW4 的 median RRE 5.13° / RTE .197m。历史记录也只说“搜索 scale 未带来稳定收益”，本轮确认在 rigid SE(3) 评测协议下应保持 `scale=1`，不开尺度自由度。
- **scene0197_01:0->5 复盘**：见 `idea-stage/TF_GLOBAL_PAIR_DIAGNOSTICS_20261217.md` 与下文“scene0197 诊断”。

## scene0197_01:0->5 诊断（用户问题 4）

对象：`output/freereg_coarsepose/thresholdfree/pair_diagnostics/TF_Global_pairs.ipynb` 中 `scene0197_01:0->5`。历史 `test24_TF_GLOBAL_v1.json` early global 位姿（RRE 4.32°, RTE .030m）优于最终 `test24_TF_GLOBAL.json`（RRE 13.48°, RTE .088m）。

复算结果：
- 旧 v1 archived score `.4537` 属旧目标/旧尺度的分数；当前完整目标函数对 old/final/GT 的分数分别为：`obj_sel(w_exp2,w_floor0,n_eval400)` old `.01994` / final `.02242` / GT `.01955`；`obj_search(w_exp1,w_floor.3,n_eval350)` old `.15693` / final `.15645` / GT `.15110`；当前复合选择 `sel + 0.05*search` old `.02798` / final `.03034` / GT `.02730`。也就是说，**当前锐利选择目标本身把错误 final 排在了 old/GT 之前**，并非仅是候选筛选漏掉 old。
- 从 old 或 GT 出发用当前 `refine_icp` 都在当前目标下漂移（old→11.4°/.195m；GT→11.4°/.197m），进一步说明当前有限支撑 sharp 目标（w_exp=2, w_floor=0）偏好错误平面重合（final 高权重内点率 .868 vs GT .770；mean |rn| .064 vs .080，但切向/整体几何偏移更大）。
- 最终归档前 20 候选中其实存在更好候选（rank3 RRE 6.48°/.072m，rank4 7.62°/.053m），但均被当前复合分数排在 final 之后。
- 结论：early global 更好是 **D4/D5 目标函数与选择准则（旧 v1 旧目标尺度 vs 当前 sharp 权重 w_exp=2,w_floor=0 + 有限支撑 Welsch + 复合权重 0.05）发生变化**，加上旧 test24 使用原始 `data/scannet/dense.depth.png` 与当前 `datasets/scannet_gen` 目标深度口径不同；不是单个候选筛选 bug。后续若改 D5 需重新全局验证，不能只在该 pair 上调权重（本记录仅诊断）。

## Codex gpt-6-astra max 评审处理（2026-12-17）

已提交并收到 Codex MCP 评审（会话线程 `01a28441-9496-70b2-9e57-416d594eda47`；Codex MCP 返回说明本次独立复核由会话内 gpt-6-astra/max 完成）。逐项处理：

1. **CRITICAL 评测/计分健壮性**：`bench_tf_variants.py` 不再静默过滤缺失 ID；校验 `--ids` 非空、唯一、全部属于 manifest；输出 `rows` 保留失败记录；逐对调用统一 `eval_agreement_v2.eval_ours_pair`（失败/缺失 T ⇒ RR=0、bad_pose=True，不跳过）；结果保存 resolved `config`。此前 SUBSET140 八份归档 140/140 完整，未受影响。
2. **CRITICAL 深度有效性裁剪**：`cloud_structure.build_cloud_structural_cloud` 去 `0.01<z<15` 裁剪，仅保留 `isfinite & z>0`；`thresholdfree_features.local_features` 去 `D>0.1`，改为 `isfinite & D>0`。已重建 7Scenes/ScanNet `structural_cache/cloud_tgt`（旧版改名为 `cloud_tgt_v1` 供对照）。
3. **MAJOR 向量化与 DE 更新策略混杂**：`solve_continuous` 新增 `de_updating`（标量可设 immediate/deferred），`vectorized=True` 强制 deferred；下一步区分 scalar/immediate、scalar/deferred、batch/deferred 及 tree_workers=1/4（本记录前节的 VEC_TW4 是 batch/deferred，不能当作标量 immediate 等价加速）。已有 ScanNet 31 对（每 scene 1 对）隔离：RENDER_TGT 标量 A vs RENDER_TGT batch/deferred C → RR 均 .7097，RRE 3.02°→3.27°，RTE .1225→.1272m，单对均值 11.92→6.77s（1.76×；共享高负载机器仅作配对参考）。
4. **MAJOR 粗到细预算/候选保真**：删除未生效的 `full_top/local_top/local_*` 及错误 double-weight 的 `coarse_importance`/`importance`（H2I150 因缺概率校正作废，不再作为证据）；粗到细仅保留 `coarse_n_eval/coarse_maxiter/coarse_popsize/coarse_sigmas` 的粗 DE 提案；D5 明确用**全部 raw/refined/identity + Stage2 候选**按完整复合分选 top，不用 `sel` 提前截断 raw 候选池；Stage2 仅按 budget 取 top `stage2_top` 填平移搜索。ICP 精化在文档中改称“加权提案精化”（IRLS/Umeyama 无似然单调保证）；前节 H1/H2 仅作负结果记录。
5. **MAJOR 重要性采样偏差**：H2I150 同时改变采样分布与重复加权（double weight），已作废并删除代码路径；未用于任何结论。
6. **MAJOR 计时/配置可复现**：`bench_tf_variants.py` 保存 manifest/target_dir/solve 配置与 resolved seeds/stage2_top；CLI 未显式给 `--seeds/--stage2_top` 时保留 JSON 设置；后续同负载独立复测延迟/吞吐。
7. **MINOR PCA/接口**：`cloud_structure.py` 已改为 k+1 查询并按点索引显式排除自身、校验 k≥3/N≥4、特征值 clip≥0、法向点积 clip[0,1]；`score_batch` 校验 6/7 维并处理空批次；`free_w` 标量同时扣双侧惩罚（主配置 free_w=0，不影响主线）。

## 更正：ScanNet 全量与 31 对隔离结果（2026-12-17）

此前仅凭 7Scenes SUBSET140 认为 CLOUD_TGT 更好，但全量/跨数据集验证发现它不能作为通用替换：

| 数据集/配置 | n | macro RR | macro RRE | macro RTE | mean_time_s |
|---|---:|---:|---:|---:|---:|
| ScanNet `test matchable+overlap50` 旧 TF_GLOBAL（RENDER_TGT 标量） | 551 | .5781 | 6.10° | .168 m | 14.78 |
| ScanNet 全量 CLOUD_TGT + VEC_TW4（v1 缓存，旧代码） | 551 | **.4539** | 8.27° | .263 m | 6.5（12×4 线程） |
| ScanNet 31 对（每 scene 1 对）RENDER_TGT 标量 A | 31 | .7097 | 3.02° | .1225 m | 11.92 |
| ScanNet 31 对 CLOUD_TGT 标量 B | 31 | .4516 | 3.67° | .2615 m | 11.32 |
| ScanNet 31 对 RENDER_TGT batch/deferred C | 31 | .7097 | 3.27° | .1272 m | 6.77 |
| ScanNet 31 对 CLOUD_TGT batch/deferred D | 31 | .4839 | 4.08° | .1935 m | 6.62 |

结论（修正）：
- **目标结构场 CLOUD_TGT 在 ScanNet 上显著掉点**（同子集 RR .710→.452，全量 .578→.454），说明直接目标点云局部 PCA 特征与 7Scenes 的收益不可泛化；默认保持 `RENDER_TGT`。7Scenes 上 CLOUD_TGT 的收益（RR .279→.293、RRE 11.09→5.86°）仅作为数据集特定候选记录，必须在修复后的 PCA 缓存上复测确认。
- **加速上真正可用的候选是 batch/deferred + tree_workers**：在 ScanNet 31 对 RENDER_TGT 上 RR 完全一致（.7097），RRE 仅 +0.25°、RTE 几乎不变、单对延迟 11.92→6.77s。全量 ScanNet `RENDER_TGT + VEC_TW4` 对照正在跑（结果待补充），再判断是否保留为默认加速配置。
- 尺度自由度：Codex 同意暂不开；现有 SCALE 结果说明的是“输出 Sim(3) 与 rigid SE(3) 评测不兼容”，并不否定未来把 s 建模为源深度校正且输出刚性 `[R,t]` 的独立研究；当前主线保持 `search_scale=False, scale=1`。

## 更新：修复后隔离与全量结果（2026-12-17 续）

### ScanNet 31 对（每 scene 1 对，修复后代码与新 cloud_tgt_v2 缓存；`bench_tf_variants.py` 统一逐对 eval）

| 代号 | 配置 | RR | RRE | RTE | bad_pose | mean_time_s |
|---|---|---:|---:|---:|---:|---:|
| A2 | RENDER_TGT，标量 immediate | .7097 | 3.02° | .1225 m | 13/31 | 11.84 |
| B2 | CLOUD_TGT（新PCA缓存），标量 immediate | .5161 | 3.65° | .2851 m | 23/31 | 11.32 |
| C2 | RENDER_TGT，batch/deferred, tree_workers=4 | .7097 | 3.27° | .1272 m | 14/31 | 6.81 |
| D2 | CLOUD_TGT，batch/deferred, tree_workers=4 | .5161 | 3.55° | .1488 m | 24/31 | 6.60 |
| E | RENDER_TGT，标量 deferred | .7097 | 3.27° | .1272 m | 14/31 | 12.07 |
| F | RENDER_TGT，batch/deferred, tree_workers=1 | .7097 | 3.27° | .1272 m | 14/31 | 12.29 |

- **E = C2 = F 指标完全一致**：`score_batch` 与标量分数数值一致；性能/结果差异来自 DE 的 `deferred` 更新策略（`vectorized=True` 被 SciPy 强制 deferred），不是向量化数学；`tree_workers` 只影响延迟（C2 6.8s vs F 12.3s）。
- **CLOUD_TGT 确认为数据集特定负迁移**：新 PCA 缓存仍使 ScanNet 子集 RR .710→.516、RTE .122→.285；默认保持 RENDER_TGT。
- ScanNet 全量 `RENDER_TGT + batch/deferred + tree_workers=4`：RR .5671 / RRE 4.90° / RTE .173 m / bad_pose 343，mean_time 6.84s（12 jobs×4 threads；旧标量 immediate 全量：RR .5781 / RRE 6.10° / RTE .168 m / bad_pose 321，mean_time 14.78s）。全量配对结果：单对延迟约 2.16×（14.78→6.84s）；归档吞吐 2.10→1.74 pair/s（并发配置不同：32 jobs 标量 vs 12 jobs×4 threads，非同等 CPU 配额结论）；逐对 RR 丢 50 / 增 33（净少 17 对），宏平均 RR -0.011，RRE -1.2°，RTE +0.005m，bad_pose +22；因此 **暂不把 deferred 加速设为默认**，保留为显式可选配置，后续若需要可在保持每路 immediate 更新顺序的同时跨 seed/sigma 并列批量（Codex 建议）继续优化。

### 7Scenes/ScanNet 结论更新

- 7Scenes SUBSET140：CLOUD_TGT（v1 缓存/旧代码）RR .293/RRE 5.86° 优于 RENDER_TGT .279/11.09°，但该收益在 ScanNet 上反转（同子集 .710→.516，全量 .578→.454），因此不作为通用改动；默认目标结构场仍为 RENDER_TGT。
- 尺度：保持 `search_scale=False`（rigid）。既有 SCALE 实验仅证明 Sim(3) 输出与 SE(3) 接口不兼容；若未来把 log-scale 建模为源深度校正并输出刚性 `[R,t]`，需重新设计 DE/IRLS 的尺度约束（当前 DE 的 `scale_bound` 约束 log(s)，ICP allow_scale 未受该约束），不在本轮启用。
- 未完成/待办：7Scenes 全量 2629 对尚未用修复后代码复测；CLOUD_TGT 需在满足约束下作为独立消融而不是默认；deferred 加速的保轨迹版本尚未实现。

### 二次复核修复（Codex gpt-6-astra max，2026-12-17）

- `render_scannet_target_depth.py` / `render_7scenes_target_depth.py` 渲染点云有效性统一改为 `isfinite & z>0`，去除 `0.01<z<15` 硬裁剪（复核确认旧裁剪未剔除有效点，既有渲染缓存与结果可保留）。
- `run_scannet_thresholdfree.py` / `run_7scenes_thresholdfree.py` 参数优先级修正：显式 CLI > JSON `seeds/stage2_top` > 默认，并归档实际生效配置。
- 更正统计：全量 ScanNet 新旧加速配置逐对 RR 丢 50 / 增 33（净少 17 对）；归档吞吐 2.10→1.74 pair/s（并发配置不同，非同等 CPU 配额结论）；单对延迟 14.78→6.84s（2.16×）。默认保留 RENDER_TGT + 标量 immediate；VEC_TW4 为可选加速配置，下一步可在相同 CPU 配额下做标量 immediate / 标量 deferred / 批量 deferred 的逐对复测。
