# RGBDScenesV2 test R1 D6 源视角可见性连续结构似然结果（2026-12-22）

探索性验证（R1 方向/公式由 R0 GT 诊断选择）；固定 231 对（497 raw→468 curated→231 overlap>=0.5；82 图/82 云；scene 11/12/13/14=20/41/73/97）；统一 AGENTS v2；同一冻结 B14 bank；training-free、推理/选择无 GT/传感器深度/标注/overlap；无硬阈值、无 z-score 权重、不扩池、不删样本；主终点预注册：scene-macro `RR(D6_primary) > 0.6512031509949333`（R0 default 完整精度）。

## 关键结论

- **主终点通过（pre_registered.primary_pass=True）**：D6_primary RR **0.6538** vs R0 default **0.6512**（Δ +0.0026，scene-macro）；RRE mean 4.779° vs 5.425°，RTE mean 0.1264m vs 0.1548m，bad 122 vs 121/231。
- **Frozen R0 reference verified**：recomputed default RR 0.6512031509949 == frozen 0.6512031509949 (match=True)；R0/R1共享 anchor/d4/sp_raw digests、B14 索引与 pose hashes 一致。
- **但机制解释有限且必须如实披露**：D6_primary 相对 default 在 scene-macro RR 仅 +0.0026（paired repairs/regressions 29/30，净 -1 pair；macro由scene等权导致正差）；RRE/RTE 改善但 bad +1。**no_occ 消融 RR 0.6658（+0.0146）且 RRE/TE/bad 均优于 default，并与 primary 配对 changed=11/repairs=4/regressions=0**——说明预测表面后方的非对称降权项（occ）在本数据上未获支持、反而限制选择；自然机制的有效增量应限定为源视角绝对深度-法向联合/边结构连续似然（no_occ 形式）。 ablation no_depth (0.5055)、no_normal (0.6167)、point_only (0.6378)、edge_only (0.4239)、d6_raw (0.5426) 均低于 primary，表明深度、法向、边与 filled 表示均有贡献；fsv_full_fill_control 0.3126 远低（同B14 frozen FixedSourceView full score）。
- **未改默认**：`config/d1d_default.yaml` 与 R0 冻结产物未改；R1 为探索性；若未来采用去 occ 的 D6 形式，需新的预注册与独立判据（当前不追认）。

## 主结果表（scene-macro；固定 231；paired vs R0 default）

| 方法 | RR | RRE mean/med (°) | RTE mean/med (m) | bad rate/total | valid | vs default repairs/regressions | changed pairs vs default | per-scene RR (11/12/13/14) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| r0_default | 0.6512 | 5.425/2.821 | 0.1548/0.0949 | 0.4265/121 | 231 | 0/0 | 0 | 0.8000/0.9268/0.5068/0.3711 |
| d6_primary | 0.6538 | 4.779/3.144 | 0.1264/0.0967 | 0.4175/122 | 231 | 29/30 | 177 | 0.8500/0.8293/0.6575/0.2784 |
| d6_no_occ | 0.6658 | 5.194/3.060 | 0.1291/0.0955 | 0.4106/120 | 231 | 31/28 | 178 | 0.8500/0.8293/0.6849/0.2990 |
| d6_raw | 0.5426 | 7.198/3.008 | 0.1854/0.1310 | 0.5091/147 | 231 | 18/51 | 173 | 0.8000/0.8049/0.4110/0.1546 |
| d6_no_normal | 0.6167 | 6.224/3.343 | 0.1434/0.1043 | 0.4381/129 | 231 | 25/36 | 187 | 0.8500/0.7805/0.5890/0.2474 |
| d6_no_depth | 0.5055 | 6.072/3.624 | 0.1822/0.1314 | 0.5705/145 | 231 | 30/43 | 192 | 0.4500/0.5366/0.7260/0.3093 |
| d6_point_only | 0.6378 | 4.993/3.085 | 0.1293/0.0986 | 0.4276/128 | 231 | 27/37 | 175 | 0.8500/0.9024/0.6027/0.1959 |
| d6_edge_only | 0.4239 | 9.519/4.292 | 0.2409/0.1683 | 0.6351/162 | 231 | 23/60 | 204 | 0.5000/0.3902/0.5890/0.2165 |
| fsv_full_fill_control | 0.3126 | 12.381/4.606 | 0.2694/0.1971 | 0.7729/176 | 231 | 28/70 | 201 | 0.1500/0.1951/0.5753/0.3299 |

## 消融相对 primary（RR 与 paired 选择变化）

| 方法 | RR | vs primary repairs/regressions | changed vs primary | RRE mean | RTE mean | bad total |
|---|---:|---:|---:|---:|---:|---:|
| d6_no_occ | 0.6658 | 4/0 | 11 | 5.194 | 0.1291 | 120 |
| d6_raw | 0.5426 | 3/35 | 160 | 7.198 | 0.1854 | 147 |
| d6_no_normal | 0.6167 | 1/11 | 49 | 6.224 | 0.1434 | 129 |
| d6_no_depth | 0.5055 | 29/41 | 156 | 6.072 | 0.1822 | 145 |
| d6_point_only | 0.6378 | 7/16 | 101 | 4.993 | 0.1293 | 128 |
| d6_edge_only | 0.4239 | 14/50 | 150 | 9.519 | 0.2409 | 162 |
| fsv_full_fill_control | 0.3126 | 27/68 | 185 | 12.381 | 0.2694 | 176 |

## 成本/FPS（GT-free D6 selection 实际并发 wall）

- D6 全 8 方法/全部消融 selection-only：wall **40.72s**, jobs=16, 5.673 pairs/s；mean per-pair total 2.364s（fields_fill 字段构建/primary/fill ablations/control/raw 分段见 selection meta `mean_timing`；wall 覆盖全部方法工作量，非 primary-only FPS）。
- 对比 R0：default actual 23.52s (9.819 pairs/s) / full R0 selector 59.96s (3.853 pairs/s)；D6 依赖同一冻结缓存与提案链；端到端以同一提案链计：cache cold 18.22s + anchor/d4/sp_raw proposals 1091.67s + D6 selection 40.72s = 1150.61s（0.2008 pairs/s，实际顺序 stage wall 求和，jobs=16；未宣称 primary-only FPS）；完整 R0 五提案链下 = cache 18.22 + proposals full 2147.35 + D6 40.72 = 2206.3s（与 R0 full 2225.5s 相近）。

## 产物与绑定

- 代码：`experiments/freereg_d6/{d6_sourceview,d6_binding,run_d6_rgbdv2,eval_d6_rgbdv2,test_d6_units}.py` + 复制 `pipeline/`；单测 3/3 PASS；设计评审 ACCEPT WITH FIXES 已修入 plan v2；代码 round3 ACCEPT。
- 选择（Phase-1 GT-free）：`output/freereg_d6/rgbdv2_d6_selection_r1.json`；Phase-2 评测：`output/freereg_d6/rgbdv2_d6_eval_r1.json`；绑定：manifest/proposal digests/DA3/base/target inputs/公式常数版本、B14重建、分数/argmax/pose；Phase-2 在 GT manifest 之后核对目标输入相同才计指标。
- 公式常数固定：FRONT_EPS .05, NORMAL_EPS .01, SIGMA_Z .15, SIGMA_OCC .40 (D5 迁移先验), EDGE_SIGMA 2.0, ANG .2/.8, EDGE_EPS 1e-12, STRIDE 4；D6=.5*(S_vis+S_edge)；无训练/无 GT/无阈值。
