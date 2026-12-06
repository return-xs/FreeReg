# freereg_hybrid_weight：远景逆方差加权的三专家混合选择器

冻结日期：2026-12-03。这是“近景固定 + 远景按逆方差调权”的组合留档，不训练任何网络，只对既有候选池重新排序。

## 研究动机

固定三专家规则只能按场景深度切换：近景 0.7·归一化渲染 + 0.3·普通渲染，远景 0.5·归一化渲染 + 0.5·稀疏内点 − 0.02·log(1+支持)。它不能回答“同一远景里，这一对该更信渲染还是更信稀疏”。远景按每个候选的渲染残差离散度、单目尺度误差和稀疏内点数估计可靠性，用逆方差比例调权，是唯一在开发集折外和额外室外序列上方向一致的动态方案。

## 推理流程图

完整架构图（2026-12-05，含冻结特征、候选池、四类证据、近景/远景分支和逆方差权重）：

![混合权重完整架构](../idea-stage/figures/hybrid_weight_arch_20261205.png)

```
源 RGB + 目标点云
   │
   ├─ 候选池（冻结，约 24 个/对）：FreeReg 边、τ=0.2 边、RoMa、EfficientLoFTR、两种融合边
   │
   ├─ 每候选三专家分数（冻结）
   │     ├─ 普通渲染：分块深度误差（4×4，保留 80% 最好的块）
   │     ├─ 尺度归一化渲染：先估 median(z_src/z_render) 再算分块误差
   │     └─ 稀疏内点：统一并集边上的内点数
   │
   ├─ 每候选可靠性（免训练）
   │     ├─ disp：归一化渲染至多 16 个有效块残差的标准差
   │     ├─ cov：渲染覆盖比例；tiles：有效块数
   │     ├─ |log s|：尺度偏差代理量（不是标定后的深度误差）
   │     └─ n_inl：稀疏内点数
   │
   ├─ 取两个专家的各自最优候选，估计该对的渲染/稀疏可靠性
   │     （整对共享一组权重，不是逐候选调权）
   │
   ├─ 近景（log 中位深度 < 1.2）
   │     0.7·rank(归一化渲染) + 0.3·rank(普通渲染)
   │
   └─ 远景
         w_n·rank(归一化渲染) + w_s·rank(稀疏内点)
         （2026-12-06 起不再包含跨来源支持项；历史 0.02 版本保留复现入口）
         σ_render² = [disp²/tiles + (1.0·|log s|)²]
                     × (1 + 2.0·max(0, 0.5−cov)) + 0.05
         σ_sparse² = 1/(n_inl+1) + 0.05
         w_n, w_s ∝ 1/σ²，归一化到 1
   │
   └─ 同分裁决：稀疏内点更多 → 候选序号更小 → 输出位姿
```

无效渲染（有效块 < 4 或归一化分 ≥ 10）直接给 `σ_render²=1e6`，避免“零离散度”被当成高可信。

## 冻结参数

见 [`hybrid.json`](hybrid.json)：

- 深度阈值 1.2（log 米）
- 近景 0.7 / 0.3
- 远景 c=1.0、d=2.0、ε=0.05；跨来源支持项默认 0（历史 0.02 仅用于复现）

远景参数在开发集 5 折中有 4 折选中同一组（其余折存在并列最优，代码按遍历顺序取第一组）；近景分支保持原固定规则不变。

## 结果（六项指标，官方口径）

以下成功率默认指“有候选子集”；全流程分母另列。

- 开发集有候选 4974 对（场景隔离折外）：固定 4522，本规则 **4524**；IR 0.8786、IN 179.8、FMR 97.0%、RR 90.95%、成功对 RRE 3.475°、RTE 0.180 米。把最终冻结参数直接应用到开发集全体（非折外，只作参考）为 4525/4974；按全流程 5002 对计为 4525/5002 = 90.46%（OOF 口径 4524/5002 = 90.44%）。
- KITTI-Odometry 324 对（全部远景，冻结，无缺失）：固定 303，本规则 **305**；IR 0.829、IN 383.8、FMR 99.4%、RRE 0.900°、RTE 0.646 米。
- 3DMatch 有候选 1209 对（近景为主，冻结）：固定 1023，本规则 **1023**；六项指标几乎相同；按全流程 1210 对计为 1023/1210 = 84.55%。

成功率与内点指标在有候选子集上计算；RRE/RTE 只对成功对求均值。收益幅度只有 2 对（开发集 +0.04 个百分点，远景子集 +0.54 个百分点），本次测试未建立统计显著性；默认系统仍用固定规则，本模块作为探索性候选方案留档。近景动态规则在本次测试中未观察到净收益。

**2026-12-06 支持项消融**：同一候选池、同一分数、同一标签，只把 `support_w` 从 0.02 改成 0；ScanNet 4187/4660、KITTI 338/342、3DMatch 1023/1210、KITTI-Odometry 305/324，A/B 完全相同；KITTI 仅 1 对选择改变，0 成功↔失败。结论：删掉跨来源支持不掉点，后续默认不含支持项。详见 `refine-logs/EXPERIMENT_RESULTS_20261206_support_ablation.md`。

## 复现

前置：候选池、对应缓存和打分明细。

以下命令均在 FreeReg 仓库根目录执行，并设置 `PYTHONPATH=.`（以及项目运行环境需要的 `output/freereg_anchor/runtime-py38`）。

```bash
export PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD"

# 0. 逐折选择与开发集复算（可选，验证冻结参数来源）
python idea-stage/pilots/dynamic_weight_pilot2.py \
  --rows output/matchanything/three_expert_rows_disp.json \
  --extra output/matchanything/three_expert_rows_kitti_odom2_disp.json,output/matchanything/three_expert_rows_3d_disp.json \
  --regime all --out output/matchanything/dynamic_weight2_all.json

# 1. 候选与缓存（以 KITTI-Odometry v2 为例）
python experiments/freereg_renderverify/candidates.py --split full \
  --datasets kitti_odom00,kitti_odom05,kitti_odom07 --extra-tau 0.2 \
  --cache-roma output/matchanything/full_cache_roma_kitti_odom2.pkl \
  --cache-eloftr output/matchanything/full_cache_eloftr_kitti_odom2.pkl \
  --out output/matchanything/full_cand_kitti_odom2.json

# 2. 打分明细（需要 norm_disp / norm_cov / norm_tiles）
python idea-stage/pilots/three_expert_dump.py \
  --candidates output/matchanything/full_cand_kitti_odom2.json \
  --split full --datasets kitti_odom00,kitti_odom05,kitti_odom07 --workers 8 \
  --cache output/matchanything/full_cache_roma_kitti_odom2.pkl \
  --out output/matchanything/three_expert_rows_kitti_odom2_disp.json

# 3. 本模块选择
python -m experiments.freereg_hybrid_weight.select \
  --rows output/matchanything/three_expert_rows_kitti_odom2_disp.json \
  --candidates output/matchanything/full_cand_kitti_odom2.json \
  --out-poses output/matchanything/hybrid_odom_poses.json \
  --out-picks output/matchanything/hybrid_odom_picks.json

# 4. 独立复算
python experiments/freereg_renderverify/verify_selection.py --split full \
  --poses output/matchanything/hybrid_odom_poses.json \
  --datasets kitti_odom00,kitti_odom05,kitti_odom07

# 5. 六项指标（IR/IN/FMR/RR/RRE/RTE）
python idea-stage/pilots/dynamic_weight_metrics.py --group odom \
  --methods fixed,hybrid --out output/matchanything/dw_metrics_odom.json
```

## 文件

- [`hybrid.py`](hybrid.py)：冻结规则与每对特征
- [`select.py`](select.py)：在已保存的候选/分数上应用规则
- [`hybrid.json`](hybrid.json)：冻结参数与开发集结果
- `pipeline/`：从 FreeReg 原 pipeline 复制的完整模型代码（本选择器不修改网络）
- `records/`：六项指标结果与里程计选中位姿
- 结果依据：[`refine-logs/EXPERIMENT_RESULTS_20261203_dynamic_expert_weights.md`](../refine-logs/EXPERIMENT_RESULTS_20261203_dynamic_expert_weights.md)

## 限制

- 只在远景观察到弱正信号；本次测试的近景动态规则没有净收益，默认仍用固定规则。
- 开发集只有 4 个 KITTI 序列，里程计只有 3 段，帧对相关性强，+2 对不能做显著性结论。
- “方差”是可靠性启发式指标，不是严格的位姿估计方差；两个渲染专家共享深度与投影，误差相关，逆方差只是近似。
- `select.py` 会校验打分明细里的候选身份（arm、seed）与候选文件逐项一致；字段缺失或非有限会直接报错，不会静默降级。
