# 方法架构图汇总（按对比表顺序）

日期：2026-12-03。说明：你给的顺序里“FreeReg 变体单次”出现了两次，这里按对比表把第二个理解为“融合 RoMa 单次”。所有方法共用同一套严格 I2P 输入：源 RGB + 目标点云（实测深度补密），目标 RGB 不参与。

## 保存位置

| 方法 | 代码 | 结果 | 架构图 |
|---|---|---|---|
| FreeReg 变体单次 | `experiments/freereg_da3/`、`pipeline/` | `refine-logs/EXPERIMENT_RESULTS_20261130_da3.md` | 本文 |
| 融合 RoMa 单次 | `experiments/freereg_roma_fuse/` | `refine-logs/EXPERIMENT_RESULTS_20261201_fuse2match_sc2_roma.md` | 本文 |
| 融合 EfficientLoFTR 单次 | `experiments/freereg_matchanything/`、`experiments/freereg_roma_fuse/` | 同上 | 本文 |
| 稀疏内点（并集边） | `experiments/freereg_renderverify/` | `refine-logs/EXPERIMENT_RESULTS_20261201_render_verify.md`、`FULL_DATASET_TABLES_20261202.md` | 本文 |
| 纯渲染分 | `experiments/freereg_renderverify/render_score.py` | 同上 | 本文 |
| 组合分（渲染−α·支持） | `experiments/freereg_renderverify/consensus_select.py` | 同上 | 本文 |
| 三专家融合（冻结） | `experiments/freereg_dynamic/`、`idea-stage/pilots/three_expert_*.py` | `refine-logs/EXPERIMENT_RESULTS_20261202_three_expert_fusion.md` | `experiments/freereg_dynamic/README.md`、本文 |
| 混合权重（近景固定+远景逆方差） | `experiments/freereg_hybrid_weight/` | `refine-logs/EXPERIMENT_RESULTS_20261203_dynamic_expert_weights.md` | `experiments/freereg_hybrid_weight/README.md`、本文 |

---

## 1. FreeReg 变体单次

```
源 RGB
  ├─► 冻结 Stable Diffusion + ControlNet 深度条件特征（层 0/4/6）
  └─► 冻结 FCGF（源，基于源单目/DA3 深度）
                          │
目标点云（实测深度补密）──► 冻结 FCGF（目标）
                          │
        每对 PCA 降到 128 维 ─► 源/目标各 0.5+0.5 拼接
                          │
        互选最近邻（mutual NN）
                          │
        τ=0.3 尺度一致性剪枝
                          │
        2D-3D RANSAC / PnP，层次精修 20→10→5
                          │
                     输出 1 个位姿 T
```

输出只有一个位姿，不做候选选择。

---

## 2. 融合 RoMa 单次

```
源 RGB + 目标深度图渲染图
        │
        ├─► FreeReg 边（SD+ControlNet 与 FCGF 的互选边）
        └─► MatchAnything / RoMa 边（置信度 c）
                          │
        按来源权重拼接：FreeReg 边 + RoMa 边
                          │
        加权 RANSAC（4 个种子中取该次运行）
                          │
        10° → 5° 加权精修
                          │
                     输出 1 个位姿 T
```

权重来自 `experiments/freereg_roma_fuse/tuned_config.json`；目标图是深度渲染图，不是目标 RGB。

---

## 3. 融合 EfficientLoFTR 单次

```
源 RGB + 目标深度图渲染图
        │
        ├─► FreeReg 边
        └─► EfficientLoFTR 边（置信度 c）
                          │
        按来源权重拼接
                          │
        加权 RANSAC → 10° → 5° 精修
                          │
                     输出 1 个位姿 T
```

流程与 RoMa 版相同，只替换匹配器和对应权重。

---

## 4. 稀疏内点（并集边）

```
候选池：fr、fr_tau0.2、RoMa、ELoFTR、fuse_RoMa、fuse_ELoFTR
        每个来源 4 个 RANSAC 种子 → 每对约 24 个候选位姿
                          │
        构造“并集边”：所有来源的对应去重成同一套 2D-3D 边
                          │
        每个候选在这套并集边上重投影
                          │
        计内点数（5 px 阈值）
                          │
        取内点数最多的候选
                          │
                     输出位姿 T
```

只用一个证据：稀疏内点数量。

---

## 5. 纯渲染分

```
候选池（同上，约 24 个候选）
                          │
        每个候选：把目标点云按 T 渲染回源相机
                          │
        与源单目深度比较：
          4×4 分块
          每块取 |log(z_render / z_source)| 的中位数
          去掉最差的 20% 块，取剩余均值
                          │
        取渲染分最小的候选
                          │
                     输出位姿 T
```

不用稀疏内点，也不用跨来源支持。

---

## 6. 组合分（渲染 − α·log(1+支持)）

```
候选池
   │
   ├─► 每个候选的渲染分（同方法 5）
   └─► 每个候选的跨来源支持数：
         与它有至少 2 个不同来源的候选，位姿差 < 5° 且 < 0.10 m
                          │
        score = 渲染分 − α · log(1 + 支持数)，α=0.02
                          │
        取 score 最小的候选
                          │
                     输出位姿 T
```

你写的“渲染-0•支持”应是 α=0.02 的组合分；若 α=0 就退化成纯渲染分。

---

## 7. 三专家融合（冻结）

```
候选池
   │
   ├─► 专家 A：普通渲染分（方法 5）
   ├─► 专家 B：尺度归一化渲染分
   │     先估 median(z_source / z_render)，把渲染深度映射到源深度，再分块
   └─► 专家 C：稀疏内点数（并集边，方法 4）
   │
   ├─ 近景（源深度中位 log < 1.2）
   │     0.7·rank(专家 B) + 0.3·rank(专家 A)
   │
   └─ 远景
         0.5·rank(专家 B) + 0.5·rank(专家 C)
         − 0.02·log(1 + 跨来源支持数)
   │
   同分裁决：稀疏内点更多 → 候选序号更小
   │
   输出位姿 T
```

三个专家的权重是固定的，只按场景深度切换分支。

---

## 8. 混合权重（近景固定 + 远景逆方差）

```
候选池
   │
   ├─► 三个专家分数（同方法 7）
   └─► 远景额外可靠性：
         disp  = 归一化渲染 16 个分块残差的标准差
         tiles = 有效块数
         cov   = 渲染覆盖比例
         |log s| = 尺度偏差代理量
         n_inl = 稀疏内点数
   │
   ├─ 近景（log 中位深度 < 1.2）
   │     0.7·rank(归一化渲染) + 0.3·rank(普通渲染)
   │
   └─ 远景
         σ_render² = [disp²/tiles + (1.0·|log s|)²]
                     × (1 + 2.0·max(0, 0.5−cov)) + 0.05
         无效渲染（有效块 <4 或分数 ≥10）→ σ_render² = 1e6
         σ_sparse² = 1/(n_inl+1) + 0.05
         w_n, w_s ∝ 1/σ²，归一化到 1
         score = w_n·rank(归一化渲染) + w_s·rank(稀疏内点)
                 − 0.02·log(1 + 支持数)
   │
   同分裁决：稀疏内点更多 → 候选序号更小
   │
   输出位姿 T
```

与三专家融合的唯一区别：远景的 0.5/0.5 换成按每对可靠性估计的逆方差比例；近景不变。

---

## 共同点与差异

- 方法 1–3 是“单次求解”，每个 pair 只产生一个位姿；方法 4–8 是“候选池 + 选择器”，共享同一批约 24 个候选。
- 方法 4 只看稀疏内点；方法 5 只看渲染；方法 6 是渲染加支持项；方法 7 按深度 regime 固定融合三专家；方法 8 只把远景的融合比例改成逐对逆方差。
- 所有选择器用同一套同分裁决和同一成功阈值；IR/IN/FMR 在各自实际求解的边集上计算，RR/RRE/RTE 才完全同口径。
