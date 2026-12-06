# freereg_visitrim：plain 截尾渲染评分

冻结日期：2026-12-03。只替换评分头，不改候选、匹配、求解。来源是 100 对 3DMatch 机制实验：三态方向有信息，但任何尾部惩罚都不如“两侧都截断”；因此这里只保留 plain 截尾。

## 研究动机

当前两个渲染专家把所有覆盖像素都算进 `|log(渲染深度/源深度)|`；大残差（遮挡、深度偏差、边缘混合）会把正确位姿排低。机制实验（`freereg_occl_ablate/RESULTS.md`）显示：忽略两侧大残差、只信表面像素并重估尺度，比三态方向罚更稳。本目录把这一评分接到完整候选池上，做“当前混合规则 vs plain 截尾”的等条件对照。

## 评分

对每个候选位姿 `T`：

```text
渲染目标点云到源相机（grid=2, 4×4 分块）
e = log( r·s / d )，s 只在 |e|<τ 的像素上迭代重估（τ=0.15）
每块取 median(min(|e|, τ))，至少 4 块、每块至少 8 像素
分数 = 有效块均值；不足 4 块记 10（无效）
```

参数只有 `τ=0.15` 和最小支持量；没有方向斜率、没有自由空间罚。

## 两种接入方式

- `trim_top1`：直接取截尾分最低的候选。
- `trim_sparse`：保留现规则的结构，近景用截尾分；远景 `0.5·rank(截尾) + 0.5·rank(稀疏内点) − 0.02·log(1+支持)`。

两者都与当前 `hybrid`（复现的混合规则）在同一候选池、同一真值标签上比较。

## 复现

```bash
cd /home/data/return/paper_exam/FreeReg
PYTHONPATH=. python experiments/freereg_visitrim/eval_full.py --workers 32 --out output/visitrim/full.json
```

输出：`output/visitrim/full.json`（逐数据集成功数、救回/弄丢、池上界）。

## 结果

见 `output/visitrim/full.json` 与 `RESULTS.md`（待写）。门槛：ScanNet + 3DMatch 净增 ≥ 40 对、两个数据集都不下降；KITTI-DC 不下降超过 3 对；原成功损失 ≤ 36 对（0.69%）。

## 限制

- 只换评分，不换候选/匹配/求解；池缺失（约 490 对）不受影响。
- 成功判定用保存的候选 `ok` 标签，与正式评测同一阈值；但还没有重算六项指标（IR/IN/FMR/RR/RRE/RTE）。
- `τ` 是手调参数；全量结果不能用来回头调参。
