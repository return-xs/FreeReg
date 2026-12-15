# 评测与实现审计（2026-12-15）：Kabsch 中心化 bug + 恒等位姿饱和

> 本轮 E0c 代码评审（Codex gpt-6-astra max）发现两类足以推翻历史 E0/E0b 结论的问题。本文只记录事实与影响，供修订方案使用；方法内仍不使用 GT。

## 1. 点 Kabsch 未去质心（严重）

`experiments/freereg_structcorr/e0_plane_pose.py:kabsch(a,b)` 计算 `H = a.T @ b`（无 `a-mean`、`b-mean`）。这是方向向量（法向）配准的 Wahba 形式，对法向合适；但 E0b `ransac_kp` 与我们的点集求解把它当**点 Kabsch** 用：
- 正确点 Kabsch 必须先去质心：`A_c=A-mean(A), B_c=B-mean(B)`；否则平移项 `A^T(R m + t)` 混入旋转估计。
- 合成检验：随机 R、t 下未中心化误差 ~2.4 rad；中心化误差 ~1e-15。
- 在真实 dev 对上后果：未中心化点 Kabsch 系统性把旋转往**小角度/近恒等**拉；而本 dev split 全是相邻帧（GT 旋转 2.6–29°），所以“近恒等”恰好接近 GT、RRE 小、RR 容易过。E0b 的 5/8 与 1.98°/0.118 等结果**部分/主要是这个 bug + 相邻帧饱和的假象**，不能作为基元好坏的证据。
- 已修：`experiments/freereg_edgecorner/e0c_edge_corner_2x2.py:kabsch_points`（点集中心化）；法向拟合仍用未中心化 Wahba。修复后 E0c v2 全部四臂用同一正确点求解器。

## 2. 恒等位姿打满官方 RR（评测 split 问题）

缓存 `output/matchanything/strict_holdout_cache_roma.pkl` 的 24 对全部是相邻帧 `(k, k+1)`：
- GT 旋转 2.6–29.0°，平移 0.05–0.37 m。
- **恒等位姿 `T=I`**：官方 RR（20°/0.5m）**22/24** 通过（dev pair1–8 为 **7/8**，只有 pair1 失败；strict 5°/0.2m 为 4/24）。
- 因此：在这 24 对上官方 RR 饱和，不能区分方法好坏；E0b 的 pair5/6 “误差 50°+”而恒等位姿却能过官方 RR，说明官方 RR 在本 split 上不是有效主指标。
- 建议：① 报告恒等位姿与 A 臂基线；② 主指标改为 RRE/RTE（中位/均值）+ 灾难率（>10°/0.5m），官方 RR 仍照报但不单独作判据；③ 重新按**非相邻/大基线 pair**组建评测 split（用数据集定义/帧间隔，不靠方法；GT 只用于评测统计）。不得用 oracle 上界。

## 3. E0c 统计口径偏差

- 旧 E0 pair4 为 6.46°/0.519m，官方 RR 失败 → E0 应为 3/8（旧写 4/8）。
- E0b 的 IR 是结构元素支持比例，不是“真对应/输出对应”；本轮已改为固定真值门的对应级 IR（0.15m + 15° 无向方向）。
- FPS 计时包含平面拟合+边/角点提取+匹配+回退，但 DA3 深度是预计算缓存（未计）；报告需注明，不能声称含 DA3 前向。

## 4. 产物

- 代码：`experiments/freereg_edgecorner/e0c_edge_corner_2x2.py`（v2 修复版）、`e0c_eval.py`、`baseline_identity_check.py`
- 结果：`output/freereg_edgecorner/identity_baseline.json`；E0c v0/v1 为被取代记录，v2 为修复后确认性运行。
