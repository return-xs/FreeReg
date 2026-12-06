# EXPERIMENT TRACKER：部分/非平衡 OT（2026-12-04）

| 阶段 | 实验 | 状态 | 门槛 | 产物 |
|---|---|---|---|---|
| P0 | 互选丢 vs 剪枝丢拆分诊断（12+12 对） | planned | 互选丢 ≥50% 才继续 | `output/freereg_partialot/phase0_split.json` |
| P1 | 实现 `experiments/freereg_partialot/` + 单元测试 | planned | 四个单测通过 | `experiments/freereg_partialot/` |
| P1 | 三库各两对 smoke + 保存/独立加载闭环 | planned | 三库各 2/2 读回；回退分支通过 | `output/freereg_partialot/smoke-*` |
| P2 | 开发集 A/B/C + 补充对照 | planned | 池上界 3DMatch/ScanNet 各 +≥20；C > B | `output/freereg_partialot/dev` |
| P3 | 全量六项指标 + 速度 | planned | RR 不降、合计净增 ≥20、≤3× FreeReg | `output/freereg_partialot/full` |
| P4 | confirmation/holdout 冻结跑一次 | planned | 不下降 | `output/freereg_partialot/holdout` |

## 当前结论

- 方案阶段：P0 之前，只有只读诊断与小试，没有任何正式实验。
- 已完成的只读证据：
  - `output/idea_pilots/mnn_rank_12.json`（24 对池缺失，rank 分布）
  - `output/idea_pilots/domain_calib_kitti2odom.json`、`domain_calib_odom2kitti.json`（深度标定小试，信号弱，降级）
- 未完成：互选丢/剪枝丢拆分；实现；三库 smoke。

## 停止记录

（运行后填写：触发哪条停止条件、停在哪一步、保留什么阴性结论。）
