# EXPERIMENT RESULTS：删掉跨来源支持项的等条件对照（2026-12-06）

## 结论

**删掉跨来源支持项不掉点。** 同一候选池、同一混合分数、同一 `ok` 标签，只把 `support_w` 从 0.02 改成 0：

| 库 | A 含支持 | B 删支持 | RR A | RR B | 配对 recover B / lose B | 选择改变 |
|---|---:|---:|---:|---:|---:|---:|
| ScanNet | 4187/4660 | 4187/4660 | 0.89850 | 0.89850 | 0 / 0 | 0 |
| KITTI | 338/342 | 338/342 | 0.98830 | 0.98830 | 0 / 0 | 1 |
| 3DMatch | 1023/1210 | 1023/1210 | 0.84545 | 0.84545 | 0 / 0 | 0 |
| KITTI-Odometry | 305/324 | 305/324 | 0.94136 | 0.94136 | 0 / 0 | 0 |
| 合计 | 5853/6536 | 5853/6536 | 0.89550 | 0.89550 | 0 / 0 | 1 |

- 全量分母：ScanNet 4660、KITTI 342、3DMatch 1210、KITTI-Odometry 324；缓存里缺失的对 A/B 都按失败计。
- KITTI 只有 1 对选择改变，但没有成功↔失败转换；ScanNet/3DMatch/KITTI-Odometry 选择完全不变。
- 场景 cluster bootstrap 的 net=B−A 95% CI 各库都是 [0,0]。

## 协议

- 脚本：`experiments/freereg_hybrid_weight/ablate_support.py`。
- A：显式冻结的 `LEGACY` 参数，`support_w=0.02`（历史现状）。
- B：`LEGACY` 只覆盖 `support_w=0.0`（删掉支持项）。
- 过滤无效位姿后再对齐 `ok/cand_ids`；所有评分字段长度先校验；行 key 唯一。
- 同一候选池、同一 `hybrid_pick`、同一 tie-break；`ok` 只用于评估。
- 输出：`output/freereg_hybrid_weight/support_ablation.json`、`.csv`。

## 代码评审

- codex 评审：**CRITICAL 没有**；MAJOR“输入对齐/字段长度校验”已修复并复审关闭。
- 复审意见还要求零权重路径不读取/校验 `sup`；已改为 `pair_features(use_support=...)`，实测缺 `sup` 的 far row 在默认路径正常、在 0.02 历史路径报缺失。
- A 不再复制 `DEFAULT`，避免以后默认值漂移影响历史复现。

## 解释

- 近景分支本来就不使用支持项，所以 ScanNet/3DMatch 近景不会变；远景里可恢复样本只有 0/3/0，支持项没有 RR headroom。
- 支持项保留为非零历史路径；默认零权重路径完全不读取/校验 `sup`，也不做 `log1p`。
- 这个结果和之前诊断一致：支持是置信信号，不是有效的位姿排序项。

## 决策

- **后续混合权重组合默认不包含跨来源支持**：`DEFAULT['support_w']=0.0`，`hybrid.json` 同步为 0；README/方法演进文档更新。
- 历史结果（`support_w=0.02`）保留可复现入口；新实验默认走无支持版本。
- 置信头/失败检测作为另一条线保留，不混进默认混合权重。

## 限制

- 这是选择器层消融，不重跑特征/匹配/求解；候选池固定。
- `ok` 标签按各库成功阈值（室内 20°/0.5m、KITTI 10°/4m），不是 5°/0.10m 支持阈值。
- 全量缓存中 6507/6536 对有候选；缺失 29 对 A/B 都失败，不影响配对比较，但 RR 分母按全量。
