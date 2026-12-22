# DUALPOSE P1/P2 最小实验结果报告（2026-12-18，含 Codex 代码审计修订）

**研究动机**：回应用户对 7Scenes RR 低于 FreeReg raw 的三点想法：① 失败共性=可靠结构太少/难提取（c91d/55d 物体多，698 突变不明显）+ DA3 尺度偏差；② 能否在精位姿阶段处理（阶段一粗位姿、阶段二兜底、阶段三小偏移；但坏 pair 无可靠粗位姿）；③ 是否做两路分支（D1–D5 结构路 + 物体实例多/结构少路），各输出 best T 再设计分数比较。用户要求调研、方案、评审讨论、做试验尝试。本轮只用于机制/可行性诊断；不改默认如无说明；不训练、无 GT/标注/ROI 推理、无硬阈值分类、不用 FreeReg 分支/特征/缓存；GT/raw 仅离线评测/对照。

**方案与评审**：
- 方案：`idea-stage/DUALPOSE_RESEARCH_PLAN_20261218.md`（§6 为方案评审修订）；流程图 `idea-stage/figures/dualpose_pilot_flow.png`。
- 方案评审 Codex gpt-6-astra(max) thread `01a2888d-33c4-7782-b606-5148d8bd63fa`：**PROCEED WITH CAUTION**（Branch B 尺度-independent 位姿思路值得推进；禁止 PnP-RANSAC(8px) 作为方法组件；原始点 ID 锚定；共同评分需独立证据；raw 不是 B 上界；Stage3 未证新意）。
- 代码/结果审计 thread `01a288a4-6e7d-7a50-943d-12fbbd8efc3c`：**需修复后继续**；发现 `render_depth_ids` 重复像素 z-buffer 赋值非最小（已修复为 `np.minimum.at` 两遍+最小 ID 平局）、连续损失 `zmask` 删点与分母可产生零损失坏解（已修复为固定分母+全点连续投影+负深度软惩罚，并通过自检）、`attenuate_cert`/未取 raw logits、P2b 原输出受缺陷影响已弃用；重跑修正版 `p2b_roma_tf_fixed.json`。旧 `p2b_roma_tf_{weighted,pilot,s8}.json` 仅保留作调试记录，不作成绩。

## P1 结构可靠性/稀缺性（离线全量 2629 对）

实现：`experiments/freereg_dualpose/p1_structure_diag.py`；输出：`output/freereg_dualpose/p1_structure.json`。507 unique source DA3 + 544 unique target rendered depth，stride=4 plane mixture + 局部残差/法向一致性摘要，join 2629 pairs。

| 指标（均为截断后/填充图统计） | raw-only | both | pooled AUC |
|---|---:|---:|---:|
| src.K / tgt.K（**均值**；中位数均=5） | 4.90 / 4.71 | 4.86 / 4.50 | .508 / .536 |
| src.pi_top3 / tgt.pi_top3 中位 | 0.899 / 0.914 | 0.924 / 0.937 | .439 / .458 |
| src.entropy_mean / tgt.entropy_mean 中位 | 0.233 / 0.230 | 0.185 / 0.250 | .556 / .479 |
| src.tr_med / tgt.tr_med (m) 中位 | .0012 / .0048 | .0009 / .0042 | .610 / .608 |
| src.tr_q90 / tgt.tr_q90 中位 | .0086 / .0125 | .0073 / .0105 | .645 / .644 |
| src.ncc_mean / tgt.ncc_mean 中位 | .0239 / .0276 | .0231 / .0257 | .578 / .568 |

**解释（已按代码审计收紧）**：
- 当前模型摘要**未形成跨场景一致、可直接用于选择的结构可靠性证据**；不能写“均无强判别力”：scene 内 redkitchen source `tr_q90` AUC .826、`tr_med` .777，target `tr_q90` .772（见 `p1_structure.json scene_aucs`）；部分场景有残差相关，但机制/独立性未验证。
- raw-only 的 `tr_med/tr_q90` 反而更高；这不能反证“可靠结构更少”，它也可能反映结构更不可靠。所有 source/target 的 `valid_frac` 在该诊断里都为 1（DA3/填充图），并未测到原始支持稀缺；source/target 复用使 pair 非独立，聚类不确定性未完成；统计条件于 raw 成功。
- 用户点名 6 对无统一“低结构”模式（K 多为 4–6，pi_top3 .78–.98）；因此“结构稀缺”保留为个别 pair 的描述性直觉，不能直接变阈值/权重/门控。
- 历史互补背景（评审修正后明确**不是** Branch B 代理上界）：TF_GLOBAL ours macro RR .3286、raw .3978、二者 union macro .5493（micro .6326）；成功集无包含关系，仅说明可能互补空间存在。

## P2 Branch B 固定 20 对 pilot（6 点名失败 + 14 hash 对照）

固定样本：6 个点名 raw-only 失败对（c91d/55d/698/be727/cf3b/0b88，单独报告）+ 每 scene md5(pair_id) 前 2 对排除点名对 =14 对对照。仅接口与机制检查，非总体估计。

### P2a 含阈值/不同接口的探索对照（非方法）
代码 `p2_roma_branch_pilot.py`；输出 `p2_roma_pilot.json`。使用 wrapper sampled matches（含 certainty/match threshold、symmetric 输出混合）、填充深度反投影、统一 v2 PnP-RANSAC(8px)。**不满足新方法契约；仅作为“该前端有互补信号”的探索对照，且与 P2b 同时改变了采样/方向/渲染/锚点/solver，两者差距不能归因于 solver。**

| 变体 | 20 对 micro RR | scene macro RR | scene-median RRE 宏平均 | RTE 宏平均 | bad_pose | IR(valid子集) | FMR | 说明 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| P2a 探索对照 | .700 (14/20) | .6548 | 7.143° | .2160m | 13/20 | .452 | .90 | 含阈值+wrapper混合输出，非方法 |
| P2b fixed（权重采样，阈值-free原型） | **.600 (12/20)** | **.5833** | 7.685° | .2040m | 16/20 | .498 | 1.00 | 见下 |
| P2b 旧 weighted/stride/sigma8 | — | — | — | — | — | — | — | **已弃用（z-buffer/损失缺陷）** |

P2a 组内：named6 5/6=.833（仅 55d 失败 RRE14.83°/RTE.511）；hash14 9/14=.643；raw 12/20=.60，ours 3/20=.15，raw∪P2a 16/20=.80。

### P2b 修正版阈值-free 原型（弃用旧版，保留为探索记录）
代码 `p2b_roma_thresholdfree_pilot.py`；修正输出 `p2b_roma_tf_fixed.json` / `p2b_roma_tf_fixed_corr.npz`。修正内容：
- `render_depth_ids`：两遍 `np.minimum.at` 求每像素 min depth + 最小原始 ID 平局；置换不变自检通过；目标点取 `pcd[ids]`（不使用填充深度反投影点）。
- `torch_p3p_loss`：固定观测集合与分母 `w.sum()`；对所有点用 `sqrt(z²+eps²)` 投影并加连续负深度软惩罚，不做随位姿删点；自检全后方/跨相机平面/部分后方均正且梯度非零。
- 位姿方向统一 `T_cloud→image`（`solveP3P(target_xyz, source_uv, K)`→`T_est`；传给 `eval_ours_pair` 时显式取逆）；`symmetric=True, resize_by_stretch=True` 断言；dense `warp[:, :Wg]` 取 A→B（A=源 RGB，B=目标渲染深度）。
- 固定预算：5000 query 从 dense certainty 概率采样（无阈值；非精确 importance correction；正概率不足 k 时允许有放回采样；全零返回空证据）；P3P 固定 256 triplet 提案、768 子集连续 Cauchy 评分 top8、Adam 250 步、sigma=16px（`256/768/8×250` 是工程预算非最终证明）；无 PnP-RANSAC/内点阈值。
- **仍未闭合**：仍继承 RoMa 官方 `attenuate_cert=True`（low_res<0 分段重标定）与 sigmoid，不是 raw `gm_cls`/原始 logits；source/target 相机链与 Ks=Kt=585 未审计；最终 90 对前须按 §6/评审补契约（raw gm_cls、可见性、null、seed 集等）。

**P2b fixed 结果（micro .600/scene macro .5833；旧 output 不采用）**：
- all20：RR 12/20=.600；named6 RR 3/6=.500（c91d、cf3b、0b88 恢复；55d、698、be727 失败）；hash14 RR 9/14=.643。
- raw 12/20、ours 3/20；raw∪B 17/20=.85，ours∪B 12/20=.60（B 覆盖全部 ours 成功 pair）；RR 成功 12 个中 **8 个 bad_pose=True**（RRE≥5°或RTE≥.1m）；RRE 宏平均 7.685°、RTE .204m。
- IR：按协议 valid-GT-depth 子集分母，逐对 IR micro=.4978、scene macro=.4815；按全部对应分母（含 GT depth 无效对应）micro=.4459；FMR micro=1.0、scene macro=1.0。`eval_freereg_pair` 内另跑 PnP-RANSAC 的 `metrics_corr.RR=8/20` 是独立姿态成绩，未用于方法输出。
- 速度：RoMa dense forward 平均 .244s/pair（单对 GPU0，模型加载另计）；solver 在 **CPU** torch 上平均 1.938s/pair；记录总时间（含离线评测）2.263s/pair（脚本执行率约 .44 pair/s）。既非完整 DUALPOSE FPS 也非纯前馈；完整端到端需拆 DA3/结构构建/A 搜索/渲染/前向/solver/评分。旧记录 TF_GLOBAL 平均 time_s≈16.39s/pair（并发）仅作参考。
- 相对 A：19/20 对中 B 有额外成功（B-only 9、both 3、A-only 0、neither 8），证明**对已选 pair 存在相对 A 的成功集互补**；尚未隔离物体密集/结构稀缺/DA3 偏差的因果贡献。

## P2c 共同评分诊断（修正后）
代码 `p2c_score_pilot.py`；输出 `p2c_score_pilot.json`。A/B 固定证明集：B-only 9、both 3、A-only 0、neither 8（B RR 12/20，A RR 3/20，oracle union 12/20=.60）。
- `S_match`：B 的同一份固定 dense 对应上连续 Cauchy 损失（sigma=8px）→ 选择 B 20/20，selected RR=.60=oracle union；因为 B 在本小样本占优且覆盖全部 A 成功，**没有选择增益可证**；且 `S_match` 用 B 自身对应评价 A/B（自洽偏置），sigma8 与 solver 768 子集/sigma16 不完全同目标。
- `S_struct`：现有 D4/D5 selected 分数选 A 18/20、B 2/20，selected RR=.25，低于 B 单独 .60；多数错误 pair D4/D5 仍偏好坏 A 姿态，复现前轮“错姿分更高”诊断。
- 结论（按审计修正）：**不能证明“同源评分必然不可行”这一强命题，但当前两个分支拟合分数都偏向自身候选；下一轮必须用留出/交叉拟合证据（按空间区域/原始点 ID 分组，提案生成前确定）检验选择增益，不能用同一批候选同时拟合与验证。**

## 回答用户三点 / 结论边界
1. **观察 1（可靠结构少）**：P1 所选平面混合/局部残差/法向摘要在 pool 上无强跨场景区分；部分 scene 内残差相关、机制待验证；不能直接做分支门控/权重；DA3 尺度误差仍是更强相关机制（前轮），且 Branch B 的 2D-3D 位姿天然绕开源 DA3 深度。
2. **观察 2/3（阶段二兜底/两路）**：Branch B 有前景但还不能当完成方法：P2b 阈值-free 修正原型在 20 对 RR 12/20 vs A 3/20（旧缺陷版本 11/20 已弃用），named6 恢复 c91d/cf3b/0b88 但 55d/698/be727 失败，RR 成功中 8/12 仍 bad_pose；两路简单用现有分数选择失败/无增益；Stage3 未实现且不能承担全局救回，须留出锚点、零校准/未校准/仅匹配 SE3 对照，防自证反馈。
3. **下一步（90 对前必须完成）**：固定 raw `gm_cls`/matchability 读出与无 `cert_clamp` 阈值契约；固定 query/支持/null/提案/优化/种子预算并保存原始 ID/query/子集；按 source/target 组件检查划分（注意 7S28 已有 14 对在本轮 pilot，B0/B1 共享 3 个 7S source、1 target、7 个 SN source，不能称全新独立）；按前案预注册 90 对（7S28+SN62，B0/B1 各45）做 A/B主峰/B多峰/A+B共同评分/等总预算 B-only 对照，两库分开报告 scene 宏 RR/RRE/RTE/bad/IR/FMR/逐对 gain-loss/端到端耗时；不按 20 对调阈值或权重；不测 RGBDv2/TUM/12Scenes；不改默认。

## 产物与复现
- 方案 `idea-stage/DUALPOSE_RESEARCH_PLAN_20261218.md`；结果本文件；流程图 `idea-stage/figures/dualpose_pilot_flow.png`
- 代码 `experiments/freereg_dualpose/{p1_structure_diag.py,p2_roma_branch_pilot.py,p2b_roma_thresholdfree_pilot.py,p2c_score_pilot.py}`；`pipeline/` 按规约复制
- 数据/输出 `output/freereg_dualpose/`（P1 `p1_structure.json`；P2a `p2_roma_pilot.json`；P2b fixed `p2b_roma_tf_fixed.json` + `_corr.npz`；P2c `p2c_score_pilot.json`；旧缺陷 `deprecated_zbug/p2b_roma_tf_*` 保留仅作调试）
```bash
python experiments/freereg_dualpose/p1_structure_diag.py
PYTHONPATH="output/matchanything_deps:/home/data/return/paper_exam/MatchAnything:$PWD" CUDA_VISIBLE_DEVICES=0 \
  /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python experiments/freereg_dualpose/p2_roma_branch_pilot.py
PYTHONPATH="output/matchanything_deps:/home/data/return/paper_exam/MatchAnything:$PWD" CUDA_VISIBLE_DEVICES=0 \
  /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python experiments/freereg_dualpose/p2b_roma_thresholdfree_pilot.py --self-test
PYTHONPATH="output/matchanything_deps:/home/data/return/paper_exam/MatchAnything:$PWD" CUDA_VISIBLE_DEVICES=0 \
  /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python experiments/freereg_dualpose/p2b_roma_thresholdfree_pilot.py \
  --out output/freereg_dualpose/p2b_roma_tf_fixed.json --corr-out output/freereg_dualpose/p2b_roma_tf_fixed_corr.npz
python experiments/freereg_dualpose/p2c_score_pilot.py
```
