# A/B/C/D/E 完整推理流程（截至 2026-12-14）

> 目的：把“实际跑的推理”逐步写清楚，包括输入来自哪里、坐标约定、每个算子、参数、候选池、选择规则、评测。
> 结论先说：**A 是配准方法；B/C/D/E 只是在 A 附近固定候选池上的“打分选择器”消融**，不包含结构边缘的跨模态对应。它们与“提取关键结构边缘后做整体跨模态对应”不是同一个问题。

## 0. 符号与坐标约定

- `S`：源 RGB 相机（ScanNet query RGB，1296×968 或类似），内参 `K_S=[[1163.45,0,635.626],[0,1164.79,481.600],[0,0,1]]`。
- `T`：目标深度相机（ScanNet query 的 measured depth / 点云，640×480），内参 `K_T=[[574.541,0,322.522],[0,577.584,238.559],[0,0,1]]`。
- `A = T_st`：source→target 的 4×4 位姿，作用是把**源相机坐标**变到**目标相机坐标**；渲染目标点云到源图像时用 `inv(A)`。
- PnP 内部求的是 `T_ts`（target→source，OpenCV `projectPoints` 约定），`fuse_solve` 返回前取逆成 `T_st`。
- 评测：`pose_err(gt, T)` 只在位姿选定后调用；`gt` 不进入任何候选生成/打分。

## 1. 共用输入（每对 pair 的缓存）

`output/matchanything/strict_holdout_cache_roma.pkl` → `['scannet']`，每项字段：

| 字段 | 形状 | 来源 | 含义 |
|---|---|---|---|
| `su` | (N_fr,2) | FreeReg 前端 | 源 RGB 关键点像素 |
| `tu` | (N_fr,2) | FreeReg 前端 | 目标深度关键点像素 |
| `tx` | (N_fr,3) | 目标 measured depth | `tu` 处反投影的目标相机 3D 点（米） |
| `u0` | (N_ma,2) | MatchAnything-RoMa | 源图像像素 |
| `u1` | (N_ma,2) | MatchAnything-RoMa | 目标深度图像素 |
| `Xma` | (N_ma,3) | 目标 measured depth | `u1` 处反投影的 3D 点（米） |
| `conf` | (N_ma,) | RoMa | 匹配置信度 |
| `K` | (3,3) | 配置 | 源 RGB 内参（与 `K_S` 相同） |
| `gt` | (4,4) | 数据集 | 仅评测 |
| `rr` | (2,) | 配置 | 成功阈值 |

FreeReg 分支的构造（`experiments/freereg_matchanything/edges.py:33`）：
1. 在源 RGB 关键点与目标深度关键点上做特征融合/匹配（`pipeline_match` / `feature_merge_on_kpts` / `feature_match`）；
2. **尺度一致性剪枝** `prune_edges(pps, src_xyz, tgt_xyz, tau=0.3, seed=2929)`（`experiments/freereg_scale_prune/scale_prune.py`）：按目标/源距离比的 log 带 0.20、9 个分位假设、贪心 clique，保留尺度一致的最大边集；
3. `su/tu/tx` 取剪枝后存活边的源像素、目标像素、目标 3D。

RoMa 分支：`conf ≥ 0.1`，按目标像素去重，按置信度截断到 500 条，用目标 measured depth 反投影得到 `Xma`（`edges.py:60-95`）。

> 注意：目标侧只读 measured depth（米制）；源侧深度是单目 DA3/Zoe（只用于法向/边，不参与 A 的 PnP）。

## 2. A 臂：FreeReg + 尺度剪枝 + RoMa 加权融合

代码：`experiments/freereg_creasepnp/p4_generative_view.py:37` → `experiments/freereg_fuse2match/fuse.py:133`。
配置：`experiments/freereg_roma_fuse/tuned_config.json` 的 `roma` 段（2026-12-01 冻结，ScanNet 7 场景 28 对调参、6 场景 24 对留出）。

### 2.1 全流程

```text
源 RGB + 目标 measured depth
  ├─ FreeReg 前端：特征融合匹配 → 尺度一致性剪枝 → (su, tu, tx)
  └─ RoMa：特征匹配 → conf 过滤/去重/cap=500 → (u0, u1, Xma, conf)
        │
        ▼
  提案表合并
  uv = [su; u0] ∈ R^{N×2}      （源像素）
  tu = [tu; u1] ∈ R^{N×2}      （目标像素，仅用于支持判断）
  X  = [tx; Xma] ∈ R^{N×3}     （目标相机 3D）
        │
        ▼
  1) 跨源支持 cross_source_support(r_src=16 px, r_tgt=20 px)
     对每条 RoMa 边：源 16 px 内存在 FreeReg 边，且目标 20 px 内也一致 → support=True
        │
        ▼
  2) 权重 build_weights
     w_fr = 1
     w_ma = clip( (conf/median(conf)) * (1.5 if support else 0.7), 0.1, 3.0 )
     support 预算：scale = mean(support)^1.0；cap = 0.75 * sum(w_fr) * scale
     若 sum(w_ma) > cap：w_ma *= cap / sum(w_ma)
        │
        ▼
  3) 加权 RANSAC（weighted_ransac, fuse.py:64）
     2000 次；每次按权重无放回抽 6 条边 → EPnP → 全量重投影误差 < 20 px 的内点
     得分 = sum(w[inlier])（加权内点质量），取最大
     内点 < 6 → 失败返回 None
        │
        ▼
  4) 分级 LM 精化（refine_stages, pnp_hier/solve.py:45）
     阈值 10 px → 5 px；每级用当前内点 solvePnPRefineLM，
     只有截断平方误差不升才接受新位姿
        │
        ▼
  5) T_st = inv(T_ts)   （source→target）
```

### 2.2 关键参数

`thresh=20 px`、`iters=2000`、`seed=0`、`stages=(10,5)`、`r_src=16`、`r_tgt=20`、`budget=0.75`、`support_gamma=1.0`、`bonus=1.5`、`penalty=0.7`、`weighted_refine=False`（RoMa 配置下精化用普通 `refine_stages`）。

### 2.3 输出

- 成功：`T_st`，以及 `info`（`inliers/score/n_edges/n_fr/n_ma/n_support/median_reproj/frac_lt10/frac_lt5`）。
- 失败（边 < 6、无假设、内点 < 6）：`None`。
- 历史留出集：24/24 复现，三种子均值约 2.58–2.88°/0.096–0.111 m。

> 这一臂就是可部署的前馈配准方法；“结构边”在这里只以 FreeReg 稀疏边的形式进入 PnP 提案与加权，**没有显式的结构元素对应**。

## 3. 候选池（B/C/D/E 共用，p13_blind.py:69-96）

以 A 为锚，构造 15 个候选（盲评 22 对；dev 只取前 13 个）：

1. `A`：`T_A = arm_A(e)`（见上）。
2. 12 个六自由度扰动 `perturb6(T_A, drv, dtv)`（`p13_multichannel_v2.py:245`）：
   - 旋转：绕 x/y/z 各 ±3°，`R' = Rodrigues(±3°·e_i) @ R_A`，平移不变；
   - 平移：沿 x/y/z 各 ±0.1 m，`t' = t_A ± 0.1·e_i`，旋转不变。
3. 2 个 PnP 备选（`alt5`、`alt20`）：在同一提案表上跑单次 `pnp_unified`（6 点 EPnP-RANSAC，3000 次，重投影阈值 5/20 px，seed 0），得到 `T_ts` 后取逆成 `T_st`。
   - 提案表：`uv=[su, u0(conf≥0.1)]`、`X=[tx, Xma(conf≥0.1)]`（`p13_blind.py:81-90`）。
   - 这是**粗匹配备选**，与 A 的区别是没有尺度剪枝权重/融合权重/分级精化，只有一次 RANSAC+LM。

> 注意：这 15 个候选都围绕 A（或同提案表的 PnP）；没有从结构元素生成任何新候选。

## 4. B/C/D/E：同一个渲染-参考比较，只换分数

### 4.1 结构化通道的预处理

每对 pair 预计算（盲评前一次性缓存，`p13_blind.py:33`）：

- **源平面标签** `Ls, Ns`：`source_plane_labels(dsrc, K_S)`（`common.py:97`）
  - 对 DA3/Zoe 深度反投影点云做 RANSAC 平面（最多 12 个，阈值 `0.012 × median‖X‖`，800 次），每像素归到首个内点平面，未命中 `-1`；
  - `Ns` 是每个平面的法向（源相机系）。
- **目标平面标签** `Lt, Nt`：同样函数作用于目标 measured depth（`K_T`）。
- **源逐像素透视法向** `Ns_px`：`perspective_normals(dsrc, K_S, smooth=5)`（`common.py:111`）
  - `X = D·K⁻¹[u,v,1]`，`n ∝ ∂uX × ∂vX`；中值滤波抑制深度噪声。
- **源结构边** `Es, Es_c, Es_o`：`boundary_split(Ls, dsrc, Ns, 20°, jump=0.05, relative=True)`
  - 相邻像素平面标签不同，且两平面法向夹角 ≥ 20° → 候选边界；
  - 边界两侧深度相对跳变 ≤5% → 折线 `Es_c`；>5% → 遮挡 `Es_o`。

### 4.2 每个候选的渲染（`render_surfel`, `p13_multichannel_v2.py:44`）

```text
目标 measured depth Dt (640×480)
  → 反投影 X_t = Dt · K_T^-1 [u,v,1]
  → Y = inv(T)[:3,:3] X_t + inv(T)[:3,3]     （目标点变到源相机系）
  → 投影 u = K_S Y_x/Y_z + cx, v = ...        （源 RGB 网格）
  → 每个像素在 (u,v) 处打一个半径 r=2 的 disk（覆盖单像素空洞）
  → z-buffer：每个源像素保留最近表面的深度/平面标签/旋转后法向
     （旋转后法向 n' = R_st · Nt[label]）
  → Dr, Lr, Nr, cov
```

- 只保留 `z>0.2 m`、投影落在源图内的点。
- `cov = Dr>0` 是渲染覆盖掩码。
- 目标边界 `Er_c, Er_o = boundary_split(Lr, Dr, Nt, 20°, jump=0.05, absolute)`（目标侧用绝对 5 cm 跳变）。

### 4.3 各通道分数（`score_candidate`, `p13_multichannel_v2.py:198`）

公共域：`common = (Dr>0) & (Ds>0) & (Ls≥0) & (Lr≥0)`；公共像素 < 500 → 该候选无效。

**(a) 法向通道 `ncos`**
- 在 `common` 去掉源边 3 px 膨胀带后，逐像素 `|⟨Ns_px, Nr⟩|` 的均值。
- 逐像素法向同时包含噪声与几何；边带被排除是因为边界像素的法向无定义。

**(b) 平面通道 `pcos`**
- 在 `common` 上，`|⟨Ns[Ls], Nr⟩|` 的均值（每个像素用它所属平面的法向）。
- 与 (a) 互补：法向通道看局部面元，平面通道看区域级朝向。

**(c) 原边 F1 `edge_f1`**
- `Es` 与 `Er` 两个二值边图，互相 2 px 膨胀后的 precision/recall，F1。
- 这是 P12 的旧边项（密度/覆盖偏置明显），只用于 C 臂。

**(d) 修复边分 `edge_fixed`**（`chamfer_score`, `p13_multichannel_v2.py:149`；`edge_terms:181`）
- 源/目标边都先连通分量分解（≥30 px），**每个物理分量等权**，避免长边/密边支配。
- 对每个源分量：
  - 用 `distanceTransformWithLabels` 求到最近目标边像素的距离 `d` 和目标边局部方向 `o_t`；
  - 局部方向由 5×5 图像矩主轴给出（`orient_map`），方向门控 `|angle diff| ≤ 35°`；
  - 截断 `τ=20 px`：`miss = d if (d≤τ and 方向过门) else τ`；
  - 分量得分 `1 - mean(miss)/τ`。
- 对每个目标分量做同样的事（双向）。
- **类型匹配**：折线只比折线、遮挡只比遮挡；两类分别先算，再对有定义的类型取平均。
- **固定源支持**：所有源边像素都计入；渲染覆盖不到的源边像素按 τ 罚，不删除；最后乘 `frac_sup`（源边被覆盖比例）。
- 40 px 平移错位对照：把 `Er`（及类型/覆盖图）整体平移 40 px 后重算，用于检查分数是否对细对齐敏感。

**(e) 组合与五臂**

| 臂 | 分数 | 选择 |
|---|---|---|
| A | 无 | 恒选 A |
| B | `B = 0.5·(ncos + pcos)` | argmax over 15 |
| C | `C = 0.5·(B + edge_f1)` | argmax |
| D | `D = 0.5·(B + edge_fixed)` | argmax |
| E | 若 `reliable` 则 D，否则 B | argmax |

`reliable = (frac_sup ≥ 0.4) and (#源边分量 ≥ 5) and (#渲染边分量 ≥ 5) and (方向熵 ≥ 1.0)`。

- 选择规则：每个臂在**同一个** 15 候选池上取该臂分数的最大值（并列取候选顺序第一个）。
- `edge_fixed` 占总分 50%，`ncos/pcos` 各 25% —— 这是“加一个模块”的消融，但实际也**重标定了分数尺度**。

### 4.4 评测

- 选择完成后才读 `gt`：`RRE = 旋转角误差`，`RTE = 平移误差`。
- 成功：`RRE < 5°` 且 `RTE < 0.20 m`。
- 报告：逐对选择、成功数、W/L 配对、连续严重度 `q=max(RRE/5, RTE/0.20)`、场景分层、候选级排序相关、切换审计。
- 盲评 22 对（排除 dev 0/23），选择规则在读结果前冻结。

## 5. 这条流程**没有**做什么（关键）

1. 没有把结构边/平面/折棱变成**跨模态对应**：源侧的 `Ls/Ns/Es` 与目标侧的 `Lt/Nt/Er` 只在“目标渲染到源图像后的 2D 掩码/法向图”层面比较，**没有建立 3D 结构元素之间的身份对应**（哪条折棱对应哪条、哪个平面是同一个面）。
2. 没有联合使用结构元素：平面、折棱、交点、连通区域、邻接关系都被压成逐像素分数，没有图/集合级的整体一致性。
3. 候选由 A + 扰动 + 粗 PnP 产生，结构信息**不产生候选**，只在最后一步当标量分数用；因此它最多能回答“这个分数能否在已知候选中挑一个”，不能回答“结构对应能否解出位姿”。
4. 15 选 1 的无弃权 argmax 会在 A 已足够好时仍可能换掉 A；这测的是选择器的部署风险，不是结构对应的信息量。

## 6. 计算成本（实测，单进程、机器接近空闲）

- A 臂：`fuse_solve` 2000 次 RANSAC + 两级 LM，约 0.4–0.5 s/pair（历史测量，CPU）。
- 评分：15 候选 × (surfel 渲染 + 边分割 + 连通分量 + 距离变换 + 方向图) ≈ 1.0–2.6 s/候选 → **16–39 s/pair**。
- 相对 A 的 3× FPS 预算，评分器本身超出 10–30×；这不是工程实现细节，是当前评分设计的成本结构。

## 7. 代码索引

| 模块 | 位置 |
|---|---|
| A 臂调用 | `experiments/freereg_creasepnp/p4_generative_view.py:37` |
| 融合/权重/RANSAC | `experiments/freereg_fuse2match/fuse.py:31,64,133` |
| 分级精化 | `experiments/freereg_pnp_hier/solve.py:45,94` |
| FreeReg 融合边构造 + 尺度剪枝 | `experiments/freereg_matchanything/edges.py:33`；`experiments/freereg_scale_prune/scale_prune.py` |
| 法向/平面标签 | `experiments/freereg_creasepnp/common.py:97,111` |
| 渲染/边/Chamfer/组合 | `experiments/freereg_creasepnp/p13_multichannel_v2.py:44,78,149,181,198` |
| 候选池/盲评 | `experiments/freereg_creasepnp/p13_blind.py:33,52,69` |
| 汇总/诊断 | `experiments/freereg_creasepnp/p13_blind_report.py` |

## 8. 一句话总结

```text
A：FreeReg(尺度剪枝) + RoMa 加权融合 → 6点EPnP加权RANSAC → 20/10/5px 分级LM → T_st
B/C/D/E：固定 15 候选（A、12 扰动、2 PnP），把目标点云按候选渲染到源图，
         比较法向/平面/2D 边掩码分数，argmax 选一个；GT 只在选择后评测
```

这条流程能检验“这个 2D 渲染分数能否选好候选”；它不能检验“关键结构边缘的整体跨模态对应能否解位姿”。后者需要结构元素（平面/折棱/交点/区域）在两侧的显式表示、匹配与联合求解——目前还没有实现。
