# freereg_bufferx：BUFFER-X 冻结局部描述子诊断

## 状态（2026-12-04）

- review 1（`01a240a7-…`）、review 2（`01a240b8-…`）、review 3（`01a240d6-…`）：均 PROCEED WITH CAUTION。review 3 发现球邻域补 0、C 用第二级点云、B 的 KITTI 权重/深度过滤、掩码未用、无法评分边、FMR/冻结清单、C-shuffle 跨标签、控制样本仍来自成功池等阻塞项；修正后需重跑正确性冒烟，36 对计分尚未放行。
- 已复制完整 `pipeline/` 快照；已固定官方 BUFFER-X 源码子集（commit `07dd9be`）；3 对冒烟与两进程重载曾跑通（旧版代码；修正后需重跑）。
- 36 对计分未运行；旧版 36 提取已作废。
- 不训练、不微调；`model.eval()` + `torch.no_grad()`。

## 动机

FreeReg 的候选池缺失与真假边不可分（旧口径 AUC 0.55/0.66）可能来自“固定体素化、邻域支持与特征转移让单目伪点云和目标点云的局部表示不可比”。BUFFER-X 提供三件可直接冻结拆用的输入处理：球度自适应体素、密度感知半径、逐 patch 尺度归一化 + PCA 局部参考轴，以及 32 维 Mini-SpinNet 局部描述子。本轮只做机制诊断，不宣称配准门槛通过。

## 文件

| 文件 | 作用 |
|---|---|
| `pipeline/` | 从 FreeReg `pipeline/` 复制的完整快照 |
| `bufferx_src/` | 官方 BUFFER-X 的 `models/`、`utils/`、`loss/` 固定副本；只改包内相对导入 |
| `bufferx_desc.py` | 官方 `MiniSpinNet` + torch shim（ball_query/grouping/FPS/SVD）；确定性 patch 选择；共享体素/半径；权重 SHA256 校验 |
| `make_pairs_36.py` | 冻结 36 对（室内各 12 困难 + 4 控制；KITTI 4）+ 3 对冒烟 |
| `extract_diag.py` | 提取 A/B/C/C-fixed 描述子、两套标签、扩散特征；保存 npz + run_meta |
| `eval_diag.py` | 独立进程算 top-1/top-16/AUC、互选、τ=0.3 剪枝后 IR/IN/FMR |
| `smoke_reload.py` | 两进程保存→重载→同输入推理；容差 abs 1e-5、rel 1e-4 |
| `test_ops.py` | 球邻域/分组/FPS/确定性 patch/最后槽位中心点/PCA 参考轴检查 |

## 复现

```bash
# 0) 算子检查（CPU 即可）
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python experiments/freereg_bufferx/test_ops.py

# 1) 冻结 36 对
python3 freereg_bufferx/make_pairs_36.py

# 2) 3 对冒烟提取 / 评测（不参与门槛）
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python \
  freereg_bufferx/extract_diag.py --smoke --out output/freereg_bufferx/diag_desc_smoke
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python \
  freereg_bufferx/eval_diag.py --desc output/freereg_bufferx/diag_desc_smoke \
  --out output/freereg_bufferx/diag_eval_smoke.json

# 3) 两进程重载
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python \
  freereg_bufferx/smoke_reload.py save
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python \
  freereg_bufferx/smoke_reload.py check

# 4) 36 对（仅 review 3 放行后）
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python \
  freereg_bufferx/extract_diag.py
/mnt/nvme0n1/anaconda3/envs/return-freereg/bin/python \
  freereg_bufferx/eval_diag.py
```

## 实现约定

- **A**：FreeReg 原样（室内 FCGF 0.025 m、KITTI 0.3 m），几何特征已缓存。
- **B**：只把 FCGF 体素换成 BUFFER-X 共享自适应 `v`；特征转移规则不变。
- **C**：官方两级体素（自适应 `v` → `voxel_size_0`：室内 0.035 m、KITTI 0.3 m）+ 密度感知中间尺度（2%）半径 + 冻结 Mini-SpinNet 32 维；关键点直接输出，不做额外最近邻转移。
- **C-fixed**：同权重、固定体素/半径：3DMatch Desc → 0.02 m / 0.3 m；KITTI Desc → 0.05 m / 3.0 m。
- **C-zero**：几何分支全零；**C-shuffle**：每个点云内部独立打乱描述子行。
- 权重协议：室内用 KITTI Desc（域外），KITTI 用 3DMatch Desc（域外）；3DMatch Desc 在室内只作同域参照。
- 标签：measured（源实测深度 + 目标关键点 + 真值位姿）为主；predicted（缓存预测源点 + 真值位姿）为次。真值只进 `eval_diag.py`，不进提取/匹配/求解。
- 描述子随机性：官方 `select_patches` 的 `np.random.choice` 被替换为固定 `default_rng(0)`；同输入描述子差异 0。

## 3 对冒烟（仅代码正确性，不作结论）

`output/freereg_bufferx/diag_eval_smoke.json`：measured 标签、fuse 臂的 top-1 约为 A 0.68/0.50/0.50、C 0.44/0.37/0.20（3DMatch/ScanNet/KITTI 顺序），C 低于 A。3 对不足以判断方向；36 对才作淘汰筛查。

## 边界

- 未跑 36 对/48 对/全量；未跑端到端 3× 速度；未做 RR/RRE/RTE 求解。
- 官方 CUDA 扩展未安装；shim 不能冒充“官方实现完全一致”。`test_ops.py` 只覆盖算子级行为。
- 3DMatch/KITTI 权重的训练/评测场景暴露清单仍待按检查点核对。
- 负结果只否定“本固定迁移配置”，不否定整个算法家族。
