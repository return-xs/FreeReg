# FreeReg 几何有效性融合

从 `pipeline/` 复制完整流程。`GeometryAwareFusion` 是独立、无可训练参数的代价模块：原双路特征、有效性标记 → 精确分块代价 → 双向互选。只改变融合；ZoeDepth、目标深度输入、冻结几何网络、关键点和原位姿求解不变。真假由数据集评测文件和位姿给出，预测阶段不读取真值。

| 规则 | 作用 |
|---|---|
| `distance` (v1) | 沿用原最近三维支撑阈值；任何一侧缺失时只用扩散描述子。 |
| `edge` (v2) | 另外按原局部深度窗口判断源像素是否跨深度台阶；只屏蔽几何分支、不删点。 |
| `soft_edge` (v3) | 对仍有支撑的边缘源点按原深度跨度阈值与实际跨度的比值保留部分几何贡献。 |

三种都对照仓库原版。这里的默认 `edge` 只是候选实验包的默认选项，不改变原 FreeReg 的默认行为。只有三库的固定机制开发和确认切片，不是全基准。

## 复现

在 FreeReg 根目录用原 `return-freereg` 环境，使用已有本地 MiDaS 和 FreeReg 权重。根据 `nvidia-smi` 选实际最空闲 GPU 编号。脚本只接受新输出目录名；再次运行前请改用新的输出路径（也可直接使用下文 Python 入口）。

```bash
# 单测
OMP_NUM_THREADS=3 python -B -m unittest -v freereg_geometry_fusion.test_geometry_fusion
# 三库真实输入、冻结推理、保存，然后另进程评分；把 GPU_ID 换成实际编号
bash freereg_geometry_fusion/run_paired.sh smoke distance GPU_ID 3dmatch kitti scannet
bash freereg_geometry_fusion/run_paired.sh development edge GPU_ID 3dmatch kitti scannet
bash freereg_geometry_fusion/run_paired.sh confirmation edge GPU_ID 3dmatch kitti scannet
```

`pilot infer` / `pilot score` 为独立进程；传入相同 `--dataset` 和 `--out`。运行时可用 `--cache` 重放**本模块已经生成**的同一切片特征，须有有效性和原深度记录，不可用历史无标记缓存。匹配阶段计时包含深度范围筛选、向 GPU 搬运及互选；不是整条链的延迟。决策性位姿差异可运行 `check_pose_randomness`，原求解器版本没有可设置的内部随机种子接口。

[模型图](../refine-logs/FINAL_PROPOSAL_20261130_geometry_module_da3.md) · [版本与确认计划](../refine-logs/EXPERIMENT_PLAN_20261130_geometry_bridge.md) · [实际输出](../output/freereg_geometry_fusion/)
