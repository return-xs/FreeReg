# plain 截尾评分全量对照：阴性

日期：2026-12-03。协议见 [`README.md`](README.md)。原始数据：`output/visitrim/full.json`。

## 结论

**plain 截尾评分在全量候选池上不如当前混合规则。** 截尾与“截尾+稀疏”融合都净亏，score 线到此为止；三态变体已在 100 对机制实验里否定，plain 截尾又在全量上否定。当前混合规则仍是最好。

## 全量结果（同一候选池、同一 `ok` 标签）

| 数据 | 对数 | 当前 hybrid | trim_top1 | trim+sparse | 池上界 |
|---|---:|---:|---:|---:|---:|
| ScanNet | 4632 | **4187** | 4153 | 4155 | 4313 |
| 3DMatch | 1209 | **1023** | 1016 | 1019 | 1067 |
| KITTI-DC | 342 | **338** | 331 | 334 | 341 |
| KITTI-Odom 00 | 108 | **102** | 98 | 102 | 106 |
| KITTI-Odom 05 | 108 | **98** | 83 | 97 | 106 |
| KITTI-Odom 07 | 108 | 105 | **107** | 106 | 107 |
| 合计 | 6507 | **5853** | 5788 | 5813 | 6040 |

翻盘（相对 hybrid）：

- trim_top1：救回 60、弄丢 125，净 **−65**。
- trim+sparse：救回 59、弄丢 99，净 **−40**。
- 室内（ScanNet + 3DMatch）：hybrid 5210、trim 5169（−41）、fuse 5174（−36）。
- 唯一正项是 Odom07（+2），样本小，不能作为方向。

## 怎么读

1. **机制实验的“plain 更好”没有迁移到真实候选池。** 100 对机制实验用的是“真值 + 8 个阈值外、覆盖率相近”的困难负样本；真实池里错误姿态的分布不同，截尾把大残差全部忽略后，反而更容易被“少数块碰巧吻合”的错误姿态骗到。
2. **当前混合规则不是简单的“对称误差”。** 它用尺度归一化、名次融合、稀疏内点和支持项；plain 截尾只换掉两个渲染专家，破坏了这套平衡。
3. **score 线已经走完**：三态（机制实验否定）、plain 截尾（全量否定）、自由空间罚（26 救回/26 弄丢）、尺度重估（无独立增益）。没有证据支持继续在评分头上做文章。

## 下一步

- 候选池缺失（约 490 对）是剩下的主战场；先看“更多 RANSAC 种子”能否补（`seed_oracle.py`），再看剪枝（`prune_diag.py` 已显示失败对的真边很少）和匹配层。
- 如果种子/剪枝/匹配都没有净增，则冻结推理链的优化空间基本耗尽；下一步需要新表示或训练，而不是继续调推理规则。

## 复现

```bash
cd /home/data/return/paper_exam/FreeReg
PYTHONPATH=. python experiments/freereg_visitrim/eval_full.py --workers 32 --out output/visitrim/full.json
PYTHONPATH=. python experiments/freereg_visitrim/select_trim.py --eval output/visitrim/full.json --out-dir output/visitrim/poses
```

## 限制

- 只换评分，候选/匹配/求解不变；池缺失不受影响。
- 成功判定用保存的候选 `ok` 标签；没有重算六项指标（因为全量已经净亏，不再进入指标阶段）。
- 当前 hybrid 在 KITTI-DC 复现为 338（官方 335），差异仍未解释；但 trim 在两种口径下都更差。
