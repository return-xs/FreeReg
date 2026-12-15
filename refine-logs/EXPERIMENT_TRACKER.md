# EXPERIMENT TRACKER：GSF

更新：2026-12-06

| 阶段 | 项 | 状态 | 结果/路径 | 备注 |
|---|---|---|---|---|
| Pilot | 旋转扫视信号 | done | `idea-stage/pilots/`；真值偏航 rank 1 | 3DMatch lab 1 对；真值平移 |
| Pilot | 平面基元诊断 | done | `plane_pose_smoke6.json` | 平移误差 0.45–1.1 m；关联脆弱 |
| Pilot | GSF 4 对闭环 | done（零基线） | `pose_sweep_results4e.json` | 4/4 RR，但 **identity 也 4/4 且平移更小**；按裁剪重排 3/4；约 36 s/对 CPU |
| Pilot | 可配准性正负 | done（阴性） | `registrability_results.json` | AUC≈0.56；ScanNet 负对高于正对 |
| Pilot | 池缺失 16 对 | done（决定性阴性） | `pose_sweep_poolmissing.json` / `poolmissing.log` | 最终 2/16（12.5%），top-6 3/16（18.75%）；3DMatch 0/8、0/8 |
| M0 | D1 同样本真假位姿 AUC | done（未过） | 4 对快速诊断 | AUC 0.375–1.0；redkitchen 失败；不足以支撑可靠验证器 |
| M0 | D3 池缺失恢复 | done（未过） | `pose_sweep_poolmissing.json` | 2/16（12.5%）；门槛 25% |
| M0 | D4 重力敏感性 | done（部分） | oracle 日志 | 估计重力可用但有场景失败（redkitchen）；未系统 12 对 |
| M0 | D5 速度 | partial | CPU 36 s/对 | 未 GPU 优化；Codex 指实际约 950 次渲染，非 36 视角 |
| M1 | 32 对小试 | cancelled | — | GSF ABANDON，不再跑 |
| M2 | 选择性评测 | cancelled | — | D2 阴性；不作为主 claim |
| M3 | 全量 | cancelled | — | GSF ABANDON；不再全量 |
| Pivot | SCG 语义/实例共现查新 | done（PROCEED WITH CAUTION） | `.aris/traces/idea-discovery/gsf-20261206/review2_scg.md` | 只值得一次 ≤2h 判别实验；不作为已验证方法 |
| Gate | idea-discovery evidence gate | PASS | `idea-stage/IDEA_REPORT.md` | 5 phases accepted；GSF 负结果 + SCG 下一方向 |

## 关键决策记录

- 2026-12-06：Glance 纯结构门控阴性（AUC≈0.56）→ 不作为主 claim；曾改为 Sweep + Fixate；后池缺失 2/16 → ABANDON。
- 2026-12-06：平面基元不适合单独做全局位姿生成 → PGR 降级为备选。
- 2026-12-06：选择规则比较因两次候选集不同不合法；固定已保存候选按裁剪误差重排是 3/4，不能宣称 2/4→4/4。
- 2026-12-06：朴素 ICP 精修发散（67–148°）→ 改用渲染分数驱动的模式搜索。
- 2026-12-06：池缺失 16 对最终 2/16（top-6 3/16）→ Codex 最终 **ABANDON GSF**；不再跑 24 对/全量。
- 2026-12-06：oracle 诊断：GT 旋转+估计平移 1/8；GT 旋转+GT 平移 4/8 final、6/8 top-6 → 初始化与评分双瓶颈。
- 2026-12-06：SCG 下一方向 Codex **PROCEED WITH CAUTION**；只做一次 ≤2h 两关实验。

## 未解决

- KITTI 未跑；大尺度/稀疏 LiDAR 的平移与尺度是最大未知。
- 4 对样本太小；不能外推。
- 与 DepthI2P 的差异需要正文明确；本地只有摘要级信息。
- 速度是 CPU 未优化数字；GPU 版待做。

## 阶段总档案：A 之后的结构候选验证（P9–P13，2026-12-14）

目标：在 GT-free 粗位姿 A 之上，用结构边/法向/平面在固定候选池里选择或校正位姿。
排序按“冻结选择下的盲评成功数与风险”排，而非 dev 单点最好看。

| 排名 | 方案 | 证据 | 结论 |
|---|---|---|---|
| 1 | **always-A** | 22 对盲评 17/22，2.47°/0.108 m；无额外风险 | 当前最优选择策略 |
| 2 | C = 法向+平面+原边 F1 | 19/22，vs B W2/L0（p=0.25）；条件偏相关≈0 | 仅诊断，收益疑为 alt 候选切换噪声，不得作主对比 |
| 3 | B = 法向+平面 | 17/22，2.89°/0.111；候选级 rho(score,q)=−0.303 最好，但 argmax 换坏 | 有排序信息、无成功增益；可作弃配/置信度特征，不作选择器 |
| 4 | D = B+修复边（surfel/固定支持/分量/方向类型） | 18/22，vs B W3/L2 净+1，A 成功→失败 2/17；偏 rho(edge_fixed,q\|B)=+0.030 | 未过预注册门槛；边分被 B 支配，50% 混合稀释排序 |
| 5 | E = 可靠性门控 D | 18/22，门控 22/22 全触发，退化为 D | 门控测“边是否丰富”而非空间敏感性，无效 |
| 6 | D_local（仅 13 局部候选） | 17/22，vs A W1/L1，q 均值 +0.066 | 局部邻域内边项也无净收益 |
| 7 | P11 plane_score（E54 修正版） | dev pair23/pair0 均 A 最高（0.768/0.751） | 保守验证器，无净收益 |
| 8 | P9a 法向渲染分数 | 旋转单调，但只纠部分旋转、会把好位姿拉坏 | 只可作窄域旋转校正 |
| 9 | P9d 边 DT | RRE≲1.3° 有效，6° 发散，错位对照更低 | 窄盆，不可用于粗位姿 |
| 10 | P10 生成式评分器 | 3 seed 排序被噪声主导 | 不可作位姿评分 |

判定：STOP_D —— 结构边不作位姿选择/校正项；若要重开，须先给出对错位敏感的方向性残差 + 弃权机制，并重新预注册。
详见 `idea-stage/DECISION_20261214_structural_route.md`、`idea-stage/STRUCTURAL_VIEW_RESEARCH_20261214.md`、`实验树.md`。

## 阶段总档案：结构边交点角点（E0c，2026-12-15）

> 目标：按用户意见，把“关键结构边缘之间的交点”作为关键角点（不是关键点/折棱端点），做结构边网络 + 2×2 消融。
> 重要前提：本轮实现审计发现 **点 Kabsch 未去质心**（E0b 历史结果受此 + 相邻帧 split 饱和影响）与 **恒等位姿官方 RR=22/24（dev 7/8）**。详见 `idea-stage/EVAL_AUDIT_20261215.md`、`idea-stage/E0C_RESULT_20261215.md`。

| 排名 | 方案 | 结果（v2 修复后，8 对 × 3 seeds） | 结论 |
|---|---|---|---|
| 1 | **恒等位姿（评测基线）** | 官方 RR 7/8；RRE/RTE 中位 ~7.5°/0.24m | 当前 split 官方 RR 饱和；必须同时报 RRE/RTE 并换非相邻 split |
| 2 | old-2nd（旧基元 + 距离二阶） | RR_final 0.500，RR_raw 0.250，RRE 5.86°，IR 0.206，真对应/对 0.88，0.37s | 旧基元二阶暂列方法第一，但 raw 仍不稳 |
| 3 | old-1st（旧基元一阶，去 hand 硬门，同预算） | RR_final 0.458，RR_raw 0.167，RRE 6.26°，IR 0.135，真对应/对 0.58，0.41s | 旧 E0b 5/8 含 Kabsch bug，不可作对照；同预算重跑显著下降 |
| 4 | new-1st（边交点一阶） | RR_final 0.375，RR_raw 0.042，RRE 12.53°，IR 0.050，真对应/对 0.17，1.36s | 未过预注册：真对应更少、位姿更差、FPS 不达标 |
| 5 | new-2nd（边交点二阶） | RR_final 0.375，RR_raw 0.042，RRE 15.33°，IR 0.010，真对应/对 0.04，1.44s | 未过预注册：naive 边交点（无关键性筛选）失败 |

判定：**停止 naive“边交点角点独立对应”路线**（预注册判据全未过）；研究问题不收窄，下一版必须先修评测 split 与“关键角点”定义（支撑/条件数/稳定性/实体邻接/边网络二阶），再重做。
