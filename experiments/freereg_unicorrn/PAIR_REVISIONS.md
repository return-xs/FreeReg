# 48 对诊断集的修订记录

本文件记录清单的修订，避免把修订后的诊断集冒充“原冻结清单的独立复现”。

## v0：初始抽样（未使用）

- 文件：`pairs_48.json`
- SHA256：`72fee44769394ff7687a75fff9c80ab302c6ed394be7c33d28112b2cdebfd41c`
- 方法：用旧 `three_expert_rows` 的 `any(ok)` 当“基线成功”。
- 问题：`any(ok)` 是三专家候选池里至少一个候选成功，不是本轮 A 臂成功；两对冒烟里 A 也失败。已废弃。

## v1：A 臂 seed 0 两次筛选（已废弃）

- 文件：`pairs_48_screened.json`（已被 v2 覆盖，无独立哈希）
- 方法：A 臂 `solve` 默认 seed 0 跑两次，按场景轮转取 8 个控制。
- 问题：两次都是同一个 seed 0，不是“两种子稳定”；且当时 `solve` 的 `prune_edges` 还误用了源像素，后来修正。

## v2：A 臂 seed 0/1 筛选（当前）

- 文件：`pairs_48_screened.json`
- SHA256：`31ecb488c05621ee8d1b5b9366c36774af16da58e77bd8faeb7b9884d1829253`
- 方法：A 臂 `solve(seed=k), k=0,1` 两次都成功；按场景轮转，3DMatch 7 场景、ScanNet 8 场景；KITTI 4 段×4。
- 相对 v1 的变化：`scannet|scene0224_00|0|3` 在 seed 1 失败（评测为 `[1,0,1]`），替换为 `scene0224_00|4|7`；其他控制对按 seed 0/1 重新核验。
- 性质：这是**修订后的诊断集**，不是原始冻结清单的独立复现；B/C 结果未参与筛选。

## 使用约定

- 最终报告引用 v2 的哈希与 `output/freereg_unicorrn/eval_48.json`。
- 不再为了翻案重筛样本；若要新样本，另立清单并重新冻结。
