# freereg_unicorrn_native：UniCorrn 原生查询解码/坐标回归前置核查

## 状态（2026-12-05）

- 计划评审：PROCEED WITH CAUTION（thread `01a2419a-…`）。
- 前置核查（2026-12-04）：权重/代码锁定通过；同输入重复不稳定，真值隔离 `cannot_judge`；两进程重载未通过 → STOP。
- 逐层定位：首个差异在 PTv3 `embedding`（`spconv.SubMConv3d`）。
- **根因更正（2026-12-05）**：不是 spconv 内核不可复现，而是旧入口喂了**重复网格坐标**（3DMatch 全量 269,039 点去重后只有 20,926 个体素）。spconv 子流形卷积要求索引唯一；重复时行为未定义。`run_pair` 改为“先全量去重、再按需截 30k”，去重规则是每格保留原始顺序中的第一个观测点。
- **去重后**：原 spconv 路径自身完全可复现（同进程 0；两进程 `corr/info/desc/pred_xyz/T` 逐元素相同，A→B→A 全 0，真值隔离 pass）。自写确定性 `SubMConv3d` 也可复现，且在合法输入上与 spconv 语义一致（embedding 1.2e-6、最终 corr ~6e-6、内点集合相同）。替换不是必需项，默认关闭、作为后备保留。
- 外部评审（thread `01a24404-…`）：**PROCEED WITH CAUTION**，放行“固定去重规则 + 原 spconv”的配准小试。

## 动机

上一轮只拆 256 维描述子并回到 FreeReg 硬互选，`feature_only.py` 跳过了查询解码和坐标回归。本轮只检查原生 `forward_img_to_pcd` 的三件事：真值隔离、权重/代码锁定、独立进程重载。不训练、不跑配准指标。

## 文件

| 文件 | 作用 |
|---|---|
| `pipeline/` | 从 FreeReg `pipeline/` 复制的完整快照 |
| `native_infer.py` | 允许输入构造（固定 44×32 查询网格、目标点云）、原生前向、反归一化、PnP；不读真值 |
| `truth_isolation.py` | 先重复同输入，再注入伪造真值字段，判断输出是否变化 |
| `smoke_reload.py` | 两进程保存/重载/比较 |
| `deterministic_spconv.py` | 纯 PyTorch `SubMConv3d` 替换；`install()` 运行期打补丁，不改源码/环境 |
| `test_deterministic_spconv.py` | 算子级等价与重复性检查 |
| `test_duplicate_cause.py` | 直接 A/B：去重 vs 复制索引的重复性 |
| `state_residue.py` | A→B→A 状态残留检查 |
| `pairs_smoke.json` | 3 对（3DMatch/ScanNet/KITTI 各 1），不与 BUFFER-X 36 对重合 |

## 环境

原生路径只能跑在 `return-unicorrn`（spconv/flash-attn/xformers/timm/pointcept）。`return-freereg` 无法 import UniCorrn，FreeReg 侧评分可在两个环境跑。两边环境都未修改。

## 复现

```bash
# 单对原生前向（return-unicorrn）
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  freereg_unicorrn_native/native_infer.py --limit 1

# 真值隔离（repeat-first）
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  freereg_unicorrn_native/truth_isolation.py

# 两进程重载
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  freereg_unicorrn_native/smoke_reload.py save
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  freereg_unicorrn_native/smoke_reload.py check

# 确定性稀疏卷积替换（可选；默认关闭）
FREEREG_DET_SPCONV=1 CUDA_VISIBLE_DEVICES=2 \
  /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  freereg_unicorrn_native/smoke_reload.py check --dir output/freereg_unicorrn_native/reload_dedup
```

## 结果摘要

- 权重/代码：Stage2 SHA256 `d7e264a…`，commit `1cc6cc6`；实际解码器 `unified_query_decoder.py`；实际文件哈希已记录。
- 修复前（重复索引输入）：真值隔离 `cannot_judge_due_to_nondeterminism`；两进程重载 3DMatch 16.76°/0.919 m、ScanNet 8.94°/0.161 m、KITTI 0.028°/0.017 m；逐层首差在 PTv3 `embedding` 4.321359、895,852/960,000 元素。
- 确定性控制：固定 seed、cudnn deterministic、关闭 flash/mem-efficient SDP、xFormers 换 math SDPA、stable argsort、关闭 PTv3 `shuffle_orders`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、TF32 关闭、严格 `use_deterministic_algorithms`。
- 根因（2026-12-05）：输入 `grid_coord` 有重复（spconv 要求唯一）。去重后原 spconv 路径同进程重复 0、两进程逐元素相同、A→B→A 0、真值隔离 pass；确定性替换同样可复现，且与原实现差 ~1e-5、内点集合相同。详细结果 `refine-logs/EXPERIMENT_RESULTS_20261205_unicorrn_native_detspconv.md`。

## 边界

- 只做 3 对；只验证可复现性，没有算 IR/IN/FMR/RR/RRE/RTE，也没有和 FreeReg 比准确率。
- 去重规则是“按当前网格定义、每格保留原始顺序中的第一个观测点”；它依赖输入点序，不能声称对点序变化不敏感，也没有穷举数据集的“第 i 个点”所有 i。
- 替换实现的 fp32 累加与 spconv 内核不同（~1e-5），不是逐位相同。
- 固定网格查询是允许输入的迁移配置，不是原生训练查询；原生 GT 查询未使用。
- k=1 的 `SubMConv3d` 不支持；UniCorrn 不使用。
