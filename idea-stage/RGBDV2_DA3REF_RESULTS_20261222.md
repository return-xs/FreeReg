# RGBDScenesV2 test FreeReg DA3+prune B 冻结参考结果（2026-12-22）

## 结论
在 231 对固定 manifest、统一 AGENTS v2（固定分母/scene-macro/pose-only 规则）上，FreeReg DA3+prune B 两个预注册层级变体参考为：
- **da3_prune_l246**（共同 7Scenes 超参下官方层 [2,4,6]）：**RR 0.626161**，RRE mean/median **10.889°/4.606°**，RTE mean/median **0.1975/0.0994 m**，bad **132/231（rate 0.4930）**，IR 0.4883 / FMR 0.9579，valid 231。
- **da3_prune_l046**（共同 7Scenes 超参下官方层 [0,4,6]）：**RR 0.633046**，RRE mean/median **10.042°/4.226°**，RTE mean/median **0.1759/0.0875 m**，bad **134/231（rate 0.4702）**，IR 0.4894 / FMR 0.9579，valid 231。
- 因此 RGBD-v2 统一参考判据：**RR > max(0.626161, 0.633046) = 0.633046**；两变体全部指标均报告，不挑单一变体。
- 对照冻结 R0 default（`current_bank14::M_raw5`）：RR 0.651203，RRE 5.4249/2.8214，RTE 0.1548/0.0949，bad 121/231。既有 `pool_unique × M_dual` RR 0.723227 超过两个 DA3 变体，但 RRE mean 5.9297 > default 5.4249、median 2.8586 > default 2.8214，仍不满足非劣 default，故需要跨数据集通用架构（随后以 `pool_dense × M_dual` 验证）。

## 实现、评审与隔离
- 目录 `experiments/freereg_rgbdv2_da3ref/`（含复制 `pipeline/`）：`common.py`、`binding.py`、`prepare_inputs.py`、`extract_features.py`、`match_prune.py`、`eval_reference.py`、`test_units.py`、`README.md`、`configs/`。
- 设计评审 Codex gpt-6-astra(max) session `01a29b90-beb1-7901-9c52-374a0f5530e9` **ACCEPT WITH FIXES**；代码 round1 `01a29b9c-c8d0-78c0-b4f6-1cc44181c027` ACCEPT WITH FIXES → round2 `01a29baa-4ec7-7b63-955a-a30c198123cf` ACCEPT WITH FIXES → round3 `01a29baf-e19a-7321-b757-c0bac0c57885` **ACCEPT**；单测 **12/12 PASS**。评审记录见 `output/freereg_rgbdv2_da3ref/{design_review,code_review_round1,round2,round3}_20261222.md`。
- Phase-1（GT-free）：仅读白名单 inference manifest、冻结 DA3 provenance（DA3METRIC-LARGE snapshot/weights/config、82 jobs、RGB/K/out SHA）与 target cloud+K；目标渲染 `render_variant(radius=2,fill=True,mode='rc')` 82 个 NPY/PNG 逐一与冻结 R0 渲染缓存**逐元素相等（max diff 0/0）**；特征由原始复制 `pipeline_feat` 一次 union save_layers [0,2,4,6] 前向（不改变原前向），匹配由复制 `pipeline_match` 在两个独立 PCA 缓存 key 下分别用官方层 [2,4,6]/[0,4,6]（共用 7S mask max=10 等超参），再 `prune_edges(tau=.3,grid=9,min_edges=6,seed=2929)`；不调用 SE3/GT；目标 PNG 每次验证；smoke 使用独立目录、固定顺序，不混正式。
- Phase-2（GT-only）：加载 GT 前完整校验 inputs/feature/match metadata、全部特征文件 SHA、索引（严格整数/去重/kept⊆pps/范围/空对应 (0,2)）并做 timed 精确 evaluator 与 `eval_freereg_pair` 逐对交叉核对；GT 加载后逐对比较白名单字段；`eval_ours_pair` 不使用（FreeReg 走对应 PnP）。
- GT 隔离/失败语义：缺失/哈希错/重复/额外/配置不符为执行失败；零对应/少于4对应/无效 PnP 为方法结果保留 231 分母。无训练/阈值/删样本/默认改动。

## 成本/FPS 口径（实测与历史）
- 目标渲染 82 云：3.14s（wall 4.17s）。
- 源/目标特征提取：wall **714.3s**（model_load 18.2s；源循环 189.4s，82 均值 2.30s/帧；目标循环 506.6s，82 均值 6.17s/帧）；共享一次 union 提取用于两变体。
- DA3 源深度历史冻结运行：wall 8.51s（meta `complete=true`；引用不记 0）。
- 两变体匹配+剪枝并行：l246 wall **925.6s**（mean pair 4.007s；pca 3.236s/fuse .693s/match .052s/prune .018s），l046 wall **924.6s**（4.003s/pair）；并发2进程（GPU0/GPU2，各单线程 CPU 饱和）；缓存条件下匹配+剪枝吞吐 = 231 / 925.6 = **0.2495 pair/s（约 3.90s/pair）**。这不是端到端 FPS。
- 完整首次构建（单变体、含共享特征一次 + 渲染 + DA3 + 匹配）/参考：8.51+4.17+714.3+925.6 ≈ 1652.6s（0.140 pair/s）若将并行的双变体共享 feature 视作摊销；两变体实验总 wall 非单方法 FPS。评估阶段 GT-only：wall 11.95s（prevalidate 4.90s、feature load/hash 1.89s、GT load .054s、GT file .91s、loop 4.18s；PnP l246 .879s / l046 .929s，other metric .125s/.121s；交叉核对额外时间未计入单次推理）；指标计算不计入前馈 FPS。
- 历史 FreeReg DA3 推理包含 PnP 位姿估计，上述匹配/剪枝延时与评估 PnP 应分列；本参考仅给匹配+剪枝缓存/首次构建口径。

## 产物
- 选择/评测：`output/freereg_rgbdv2_da3ref/rgbdv2_da3ref_eval.json`。
- 中间：`output/freereg_rgbdv2_da3ref/{phase1_inputs.json,features/features_meta.json,target_depth/,matches/matches_l246.json,matches/matches_l046.json,matches/pca_cache/}`。
- 日志/评审：`output/freereg_rgbdv2_da3ref/{prepare_inputs,extract_features,match_l246,match_l046,eval_reference}_20261222.log` 与 review md。
