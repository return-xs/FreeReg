# UniCorrn 原生路径：非确定性的真正原因与确定性替换（2026-12-05）

## 一句话结论

上一轮把首个差异定位在 PTv3 `embedding`（`spconv.SubMConv3d`），这个定位是对的，但**根因不是 spconv 内核不可复现，而是我们喂给它的网格坐标有重复**。spconv 子流形卷积要求索引唯一；重复索引时行为未定义。把目标点云按体素去重（每个体素保留一个点，和 UniCorrn 数据集 test 模式的做法一致）之后：

- **原 spconv 路径自身就完全可复现**：同进程重复 0；两进程独立运行 `corr/info/desc_s/pred_xyz/T` 逐元素相同，`pnp_ok`、内点集合一致。
- 自写的确定性 `SubMConv3d` 替换也完全可复现，并且在合法输入上与 spconv 语义一致（embedding 差 1.2e-6，最终 corr 差 ~6e-6，内点集合相同）。

因此：**修可复现性的正确做法是输入去重**，稀疏卷积替换不是必需项，只作为可选的确定性后端保留。上一轮“spconv 不可复现 → STOP”的结论要修正为“输入不合法 → 去重后可复现”。

## 研究动机

如果输入保真度不够，任何“原生查询解码/坐标回归是否有效”的对照都会混入伪影：同一份输入两次运行结果不同，就无法区分方法效应和数值噪声。先要把“可复现”这件事做实，再谈方法。本轮本来打算替换稀疏卷积；查证后发现真正的问题是输入契约，替换只是把这个未定义行为固定成“取重复行中的第一行”，属于改变了计算内容，不能当作等价。

## 根因：重复网格坐标

| 样本 | 有效点数 | 去重后体素数 | 最终输入 |
|---|---:|---:|---:|
| 3DMatch `sun3d-hotel...3\|5` | 269,039 | 20,926 | 20,926 |
| ScanNet `scene0224_00 4\|7` | 279,549 | 26,890 | 26,890 |
| KITTI `2011_09_26_drive_0005 21\|23` | 278,342 | 215,138 | 30,000 |

旧入口先随机抽 30k 点、再 `floor` 量化到 0.02 m 网格，**没有去重**，因此大量点共享同一个 `grid_coord`。新入口改为“先全量去重、再按需截 30k”，点数关系与旧入口不同，这是显式的预处理变化。UniCorrn 数据集（`GridSample_Pointcept` test 模式）按体素分组、每组取一个真实点来构造样本，保证样本内网格坐标唯一；旧入口偏离了这个契约。我们的去重规则是**按当前网格定义、每格保留原始顺序中的第一个观测点**，不声称等同于数据集里“第 i 个点”的某个固定 i（数据集的 `np.argsort` 未要求稳定排序，分组内首点不一定是原顺序首点）。

spconv 对重复索引没有定义行为；我们的键查找对重复键只能命中第一行，连中心项也如此，于是两行重复点读到了同一份中心特征。这不是“累加顺序不同”，是把输入的含义改了。

直接对照（`experiments/freereg_unicorrn_native/test_duplicate_cause.py`，同一份去重点集）：去重 20,926 点重复运行 embedding 差 **0**；把同一批点再复制 9,074 行凑到 30,000 点后，重复运行差 **3.11**。重复索引就是非确定性的直接原因。

## 修复

1. `native_infer.py` 新增 `dedup_grid(points, gc)`：`np.unique(gc, axis=0, return_index=True)`，保留每个体素的第一个点，再按原始顺序排序；`run_pair` 与 `diagnose_ptv3.py` 都先调用它，再做 30k 截断。
2. `deterministic_spconv.py` 明确输入契约（索引必须唯一）、拒绝 k=1/偶数核、拒绝 stride/groups/dilation≠1；`indice_key`/`fp32_accum` 仅接受参数、不使用。
3. `smoke_reload.py` 增加严格相等、有限性检查，位姿改存 float64；新增 `state_residue.py` 做 A→B→A 检查。

## 证据

### 1. 原 spconv 路径（去重后）

- 同进程两次（`diagnose_ptv3.py`，未替换）：serialized/grid/offset/embedding/enc 全部 max_abs=0，`first_divergence=null`。输出 `output/freereg_unicorrn_native/ptv3_diag_dedup_spconv.json`。
- 两进程（`smoke_reload.py save` → 独立进程 `check`，未替换）：3 对 `corr/info/desc_s/pred_xyz` 全部 `max_abs=0`、`strict_equal=true`；位姿旋转/平移 0/0；`pnp_ok`、内点集合一致；`all_pass=true`。输出 `output/freereg_unicorrn_native/reload_dedup_spconv/compare.json`。
- 真值隔离（未替换）：3 对 repeat_diff 与 poison_diff 全 0，verdict=pass。输出 `truth_isolation_dedup_spconv.json`。
- A→B→A 状态残留（未替换）：`corr/info/desc/pred_xyz/T` 全 0，`pnp_ok`/内点一致，pass。输出 `state_residue_spconv.json`。

### 2. 确定性替换（去重后）

- 同进程两次：全部 0。输出 `ptv3_diag_dedup_det.json`。
- 两进程：3 对数组 `strict_equal=true`；3DMatch 的位姿矩阵逐元素相同（`max_elem=0`），但比较器输出的 `rot_deg=1.2e-6°` 是 `acos((trace-1)/2)` 在 trace≈3 时的浮点伪差，不是两次求解不同；ScanNet/KITTI 的 `rot_deg` 为 0。内点集合一致；`all_pass=true`。输出 `reload_dedup/compare.json`。
- A→B→A 状态残留检查：`corr/info/desc/pred_xyz/T` 全 0，`pnp_ok`/内点一致，pass。输出 `state_residue.json`。
- 真值隔离：3 对 repeat_diff 与 poison_diff 全 0，verdict=pass。输出 `truth_isolation_dedup.json`。

### 3. 替换 vs 原实现（同一合法输入）

| 量 | 3DMatch | ScanNet | KITTI |
|---|---:|---:|---:|
| embedding max_abs | 1.19e-06（逐层诊断） | — | — |
| corr max_abs | 6.20e-06 | 2.26e-06 | 9.83e-07 |
| desc_s max_abs | 6.01e-05 | 9.30e-05 | 2.00e-05 |
| pred_xyz max_abs | 8.29e-06 | 4.41e-06 | 4.96e-05 |
| 位姿矩阵 max_abs | 1.46e-06 | 5.08e-07 | 1.32e-05 |
| 内点集合 | 相同 | 相同 | 相同 |

差异来自 fp32 累加顺序（我们的 GEMM 与 spconv 内核不同），不是语义差异。

### 4. 耗时（同卡、同输入、模型已加载，单次 `run_pair`）

| 对 | 原 spconv | 确定性替换 | 倍数 |
|---|---:|---:|---:|
| 3DMatch (20,926 点) | 1.81 s | 2.50 s | 1.38× |
| ScanNet (26,890 点) | 1.6 s 量级 | 2.08 s | ~1.3× |
| KITTI (30,000 点) | 2.42 s | 2.67 s | 1.10× |

未替换的 ScanNet 单次耗时没有单独落盘，仅作量级参考。这项比较的是“替换实现 vs 原 UniCorrn”，**不是 FreeReg 三倍速度上限的验证**；那个上限要在正式小试里按同一计时口径对 FreeReg 报告。

### 5. 运行清单

- `output/freereg_unicorrn_native/run_manifest_dedup_spconv.json`（正式采用的路径）：后端 spconv 2.3.8 未替换、权重 SHA256、`code_hashes()`、预处理文件 SHA256、确定性开关、设备、每对有效点数/体素数/最终输入、替换层数 0。
- `output/freereg_unicorrn_native/run_manifest_dedup.json`（可选替换路径）：补丁 SHA256、替换层数 16、torch 2.7.0+cu128、spconv 2.3.8、RTX 4090、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、每对点数与耗时。

## 对上一轮数字的更正

- 旧文档写的“embedding 首差 4.34、894,984/900,000 元素”与产物不符。`output/freereg_unicorrn_native/ptv3_diag.json` 的实际值是 **max_abs=4.321359、n_diff=895,852、形状 [30000,32]（960,000 个元素）**；`layer_diag.json` 的 `point_encoder` 首差是 3.231。已在旧结果文档中改正。
- “900k 点全路径”是记录错误：`run_pair` 一直截到 30,000 点，900k 是把 30k×30 误写成了点数。所有正式运行都是 ≤30k 点。
- 旧结论“spconv 层不可复现”应限定为“在重复网格坐标的非法输入下不可复现”；合法输入下 spconv 可复现。

## 下一步（评审放行小试的前置项）

1. 固定评分接口：变换方向、单位、查询坐标缩放、有效深度掩码、失败样本处理；内点数/内点率按真值几何误差计算，不能拿 PnP 返回的内点数代替；真值只进评分。
2. 固定样本清单，FreeReg 与原生路径用同一批样本、同一阈值，分别报告耗时（同计时口径）。
3. 小试用原 spconv + 固定去重规则；替换后端默认关闭。

## 复现

```bash
export CUDA_VISIBLE_DEVICES=1
PY=/mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python

# 原 spconv 路径（去重后）
$PY experiments/freereg_unicorrn_native/diagnose_ptv3.py --out output/.../ptv3_diag_dedup_spconv.json
$PY experiments/freereg_unicorrn_native/smoke_reload.py save --dir output/.../reload_dedup_spconv
$PY experiments/freereg_unicorrn_native/smoke_reload.py check --dir output/.../reload_dedup_spconv

# 确定性替换（去重后）
FREEREG_DET_SPCONV=1 $PY experiments/freereg_unicorrn_native/diagnose_ptv3.py --out output/.../ptv3_diag_dedup_det.json
FREEREG_DET_SPCONV=1 $PY experiments/freereg_unicorrn_native/smoke_reload.py save --dir output/.../reload_dedup
FREEREG_DET_SPCONV=1 $PY experiments/freereg_unicorrn_native/smoke_reload.py check --dir output/.../reload_dedup
FREEREG_DET_SPCONV=1 $PY experiments/freereg_unicorrn_native/truth_isolation.py --out output/.../truth_isolation_dedup.json
FREEREG_DET_SPCONV=1 $PY experiments/freereg_unicorrn_native/state_residue.py
```

## 边界

- 只覆盖 3 对固定样本、≤30k 点；没有跑 IR/IN/FMR/RR/RRE/RTE，不构成性能或方法有效性结论。
- 去重规则是“按当前网格定义、每格保留原始顺序中的第一个观测点”；它依赖输入点序，固定并记录该顺序即可，**不能声称对点序变化不敏感**，也没有穷举数据集的“第 i 个点”所有 i。
- 原 spconv 路径的确定性只在当前 GPU/驱动/torch/spconv 版本与上述确定性设置下验证；换硬件或版本需要重跑。
- 替换实现的 fp32 累加与 spconv 内核不同，两者输出相差 ~1e-5，不是逐位相同。
- 上一轮的“STOP”作废。外部评审（thread `01a24404-92f5-7993-8548-0041f9f8f05d`）本轮裁定 **PROCEED WITH CAUTION**：放行“固定去重规则 + 原 spconv”的配准小试，确定性替换默认关闭、保留为后备；小试启动前需固定评分接口与样本清单、补正式路径运行清单。
