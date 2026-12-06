# 环境兼容性：return-unicorrn 跑 FreeReg 侧内容（2026-12-05）

结论：`return-unicorrn`（Py3.11 / torch 2.7+cu128）可以跑 FreeReg 的**配置读取、评测辅助、尺度剪枝、PnP/精修、描述子评测、BUFFER-X 诊断、UniCorrn 原生路径**；但**不能跑 FCGF/MinkowskiEngine 特征提取**。因此它不能替代 `return-freereg` 做 A 臂特征重算，但可以做“已有缓存之后”的评测与求解。

## 逐项探测

| 模块 / 功能 | return-unicorrn | 说明 |
|---|---|---|
| `torch` / `numpy` / `cv2` / `sklearn` / `open3d` | OK | torch 2.7.0+cu128，numpy 1.26.4 |
| `config` | OK | 数据集配置可读 |
| `freereg_anchor.benchmark` | OK | 真值/评分辅助可读 |
| `freereg_scale_prune.scale_prune` | OK | τ=0.3 剪枝可跑 |
| `utils.utils` / `pipeline.gen_eval` / `pipeline.gen_match` | OK | 匹配/评测入口可导入 |
| `freereg_da3.pose_fix` / `freereg_fuse2match.fuse` / `freereg_pnp_hier.solve` | OK | 位姿修正/加权 RANSAC/精修可导入 |
| `freereg_unicorrn.eval_free` | OK | 用缓存描述子实际跑了 1 对：A/B/C/Aw 均完成求解与评分 |
| `freereg_bufferx.bufferx_desc` / `test_ops` | OK | BUFFER-X 诊断代码可导入 |
| `freereg_unicorrn_native.*` | OK | 原生路径、真值隔离、重载脚本可导入 |
| `spconv` | OK | 2.3.8（UniCorrn PTv3 使用） |
| `MinkowskiEngine` | **NO** | 未安装 |
| `pipeline.gen_feat` | **NO** | 依赖 MinkowskiEngine，FCGF 特征链不可跑 |
| `tools.fcgf.fcgf_feat` | **NO** | 同上 |

## 实际跑通的例子

```bash
CUDA_VISIBLE_DEVICES=2 /mnt/nvme0n1/anaconda3/envs/return-unicorrn/bin/python \
  experiments/freereg_unicorrn/eval_free.py --limit 1 --reps 1 \
  --out output/freereg_unicorrn/eval_one_unicorrn_env.json
```

输出：3DMatch 1 对，A/B/C/Aw 都完成互选、剪枝、求解、评分；说明“缓存之后”的 FreeReg 评测可以在 return-unicorrn 里跑。

## 对当前方向的影响

- UniCorrn 原生路径的非确定性首差在 **PTv3 `embedding`（spconv.SubMConv3d）**，而 spconv 就在 `return-unicorrn` 里；换到这个环境并不能消掉它，反而正是它发生的环境。
- 若要继续原生路径，需要替换/改造 spconv 后端，或找一个确定性的稀疏卷积实现；这不是环境切换能解决的。
- 若只是想做 FreeReg 侧的评测/求解/评分，`return-unicorrn` 可用，但 A 臂特征必须来自已有缓存或 `return-freereg`；不能在 `return-unicorrn` 里重算 FCGF。
- 两套环境的分工保持：`return-freereg` 跑 FCGF/Minkowski 特征；`return-unicorrn` 跑 UniCorrn/PTv3 与“缓存后”的评测。

## 未尝试

- 没有尝试在 return-unicorrn 里安装 MinkowskiEngine（torch 2.7/cu128 编译风险高，且当前方向不需要重算 FCGF）。
- 没有在 return-unicorrn 里跑全量 FreeReg 评测；只做了 1 对冒烟。

## 2026-12-05 更正

- 上面“非确定性的首差在 spconv”只说对了位置，没有说对根因。实际上旧入口的 `grid_coord` 有重复（30k 点量化后约 2 万个体素），spconv 子流形卷积要求索引唯一；重复时行为未定义。
- 按体素去重后，`return-unicorrn` 里的原 spconv 路径同进程重复 0、两进程逐元素相同；不需要换后端，也不需要换环境。
- 自写确定性 `SubMConv3d` 仍保留为可选后备（`FREEREG_DET_SPCONV=1`），但不再是复现性的前提。
- 详见 `refine-logs/EXPERIMENT_RESULTS_20261205_unicorrn_native_detspconv.md`。
