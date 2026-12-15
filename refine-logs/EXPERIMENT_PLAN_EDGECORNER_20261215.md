# 实验计划（2026-12-15）：E0c 边交点角点图 2×2（pose-first）

## 0. 冻结规则

- 方法内无 GT；输出先封存到 `output/freereg_edgecorner/e0c_sealed_runs.json`，再跑 `e0c_eval.py` 用 GT 评测。
- 主指标只有：IR（真输出对应/输出对应，固定阈值 0.15m）、RR（ScanNet 20°/0.5m；弃配计失败）、RRE/RTE（中位/均值；含失败但有输出，弃配数单列）、FPS（全流程；≥FPS_A/3 ≈ 1.4 s/pair）。
- 不设覆盖率门槛、不做 oracle/best-of-pool 上界、不事后挑子集/改阈值。

## 1. E0c 2×2（8 对 dev，3 seeds）

| arm | 基元 | 匹配/求解 |
|---|---|---|
| old-1st | E0b：三面交点+折棱端点 | kp_pairs 一阶签名 + 3 点 RANSAC Kabsch |
| old-2nd | 同上 | 相对距离二阶一致性 + 3 点 RANSAC |
| new-1st | 结构边 C/B/I + 边交点角点 | 一阶软门控 + 3 点 RANSAC |
| new-2nd | 同上 | 二阶兼容（相对距离比+连接向量·入射边夹角）+ 稀疏图 RANSAC + 点+无向方向软残差 |

共享：平面精化/回退（与 E0b 相同）、候选预算 top-10 per source、RANSAC 3000 iters、种子 0/1/2；计时含平面拟合+边/角点提取+匹配+回退。

## 2. 判据（先定后看）

1. 正确约束：new 平均去重真对应数 > old（同匹配器/预算/种子）。
2. 位姿：new-2nd 官方 RR > 5/8 且 pair5/6 至少救回 1 对；或 RR 持平且 RRE/RTE 中位改善 ≥10% 且无新增成功→失败（补充，不单独算通过）。
3. FPS ≥ FPS_A/3（1.4 s/pair）。
4. 失败 → 停“边交点独立对应基元”路线，保留负结果。

## 3. 诊断（只解释 pose）

C/+B/+I 消融；一阶/二阶；点 Kabsch vs 点+方向；pair6 查筛选误杀 vs 真实欠提取；pair1 放宽偏移门槛诊断。后续按场景留出 24 对，再到数百/全量（ScanNet/3DMatch/KITTI）。
