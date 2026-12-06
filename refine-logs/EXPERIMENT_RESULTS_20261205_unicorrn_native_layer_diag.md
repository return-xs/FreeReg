# EXPERIMENT RESULTS：UniCorrn 原生路径非确定性逐层定位（2026-12-05）

## 一句话结论

**第一个出现差异的位置是点云编码器 PTv3 的 `embedding`（`spconv.SubMConv3d`）；图像编码器和查询/点序都完全一致。** 该 spconv 层在相同输入、相同 seed、严格确定性设置下仍不一致，且 `torch.use_deterministic_algorithms(True)` 无法拦截它。**按约定停止：不重写 spconv 后端，不进入配准小试/48 对/全量。**

## 诊断协议

- 样本：固定一对 `3dmatch|sun3d-hotel_umd-maryland_hotel3|3|5`（与两进程重载样本相同）。
- 输入只建一次：源 RGB、目标观测深度/点云、固定 44×32 查询网格、目标点云归一化参数。
- 同一进程跑两次，每次前恢复 `torch.manual_seed(0)` / `np.random.seed(0)`。
- 确定性设置：`cudnn.deterministic=True`、`benchmark=False`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、关闭 flash/mem-efficient SDPA、xFormers 换成 math SDPA、PTv3 `shuffle_orders=False`、`argsort(stable=True)`、`TF32=False`、`set_float32_matmul_precision("highest")`、`use_deterministic_algorithms(True)`（严格模式也试过）。
- 逐层捕获：图像编码器 → 点云 PTv3 `serialization/sparsify`（order/inverse/grid/offset）→ `embedding` → `enc` → 联合编码 → 查询解码 → 坐标/置信度/描述子。

## 结果

| 阶段 | 最大绝对差 | 有差异元素数 |
|---|---:|---:|
| 图像编码器 | 0.0 | 0 |
| 序列化 order / inverse | 0.0 | 0 |
| 网格坐标 / offset | 0.0 | 0 |
| **PTv3 embedding** | **4.321359** | **895,852 / 960,000** |
| PTv3 enc | 2.89 | 721,408 |
| 联合编码（源/目标） | 1.92 / 2.92 | 6.29M / 2.44M |
| 查询解码 q | 0.25 | 360,448 |
| 坐标回归 | 0.156 | 4,224 |
| 置信度 | 0.392 | 1,408 |
| 源描述子 | 1.67 | 360,447 |

**第一个差异点：`pcd_encoder.embedding`。** 它之前的所有阶段（图像编码、点序、网格、offset）完全一致；之后的所有差异都是它的下游传播。

> **2026-12-05 更正**：本文的数值已按产物 `ptv3_diag.json` / `layer_diag.json` 更正（原文误写 4.34、894,984/900,000）。更重要的是，这里的输入含有**重复网格坐标**（30k 点量化到 0.02 m 后只有约 2 万个不同体素），而 spconv 子流形卷积要求索引唯一。去重后同一 spconv 路径在相同进程和跨进程都完全可复现（0 差）。因此“spconv 层不可复现”应限定为“重复索引的非法输入下不可复现”，根因是输入契约，不是内核。详见 `EXPERIMENT_RESULTS_20261205_unicorrn_native_detspconv.md`。

## 为什么停止

- `embedding` 是 `spconv.SubMConv3d`（kernel 5，`torch.mm` 路径）。相同输入重复运行仍差 4.34；严格确定性模式没有报错，说明 spconv 的 CUDA 实现不受 PyTorch 确定性开关约束。
- 要在保持原计算含义的前提下修掉它，需要替换 spconv 的稀疏子流形卷积实现或改其后端；这不是“最小诊断”，也会引入新的语义/性能风险。
- 因此按用户约定停止：不改后端、不跑配准小试/48 对/全量、不宣称原生路径有效或无效。该结论只说明“当前受限推理链在 spconv 层不可复现”。

## 边界

- 只做一对样本的逐层定位；没有跑三对、没有算 IR/RR/RRE/RTE。
- 没有证明“非确定性只来自 spconv”；只证明第一个差异出现在这里，且图像编码/序列化在此之前完全一致。
- 没有尝试替换 spconv 或改其 CUDA 实现；若以后重启方向，这是必须先解决的前提。
- 不把“这条推理链不可复现”写成“UniCorrn 原生方法无效”。

## 文件

- 诊断脚本：`experiments/freereg_unicorrn_native/diagnose_layers.py`、`diagnose_ptv3.py`
- 结果：`output/freereg_unicorrn_native/layer_diag.json`、`ptv3_diag.json`
- 前置核查：`refine-logs/EXPERIMENT_RESULTS_20261204_unicorrn_native_precheck.md`
