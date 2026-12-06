# freereg_renderverify：深度渲染一致性位姿假设验证

## 模型流程（推理，无训练）

```
源 RGB ──► FreeReg 冻结特征（扩散 + FCGF）──► 互最近邻 ──┬─► τ=0.3 剪枝 ──► FreeReg 边
                                                          └─► τ=0.2 剪枝 ──► 补一路边（路线 A）
                                                                  │
目标实测深度 ──► 目标点云（全像素反投影）                          ├──► 候选生成：6 组边 × 4 个固定种子
MatchAnything-RoMa / EfficientLoFTR ──► 各自边 ────────────────────┤    · fr / fr_tau0.2 / roma / eloftr / fuse_roma / fuse_eloftr
                                                                  │    每个候选做 20→10→5 层次精修
                                                                  ▼
                                                      候选位姿 T（源→目标，4×4）
                                                                  │
                  目标实测点云按 T⁻¹ 渲染到源相机（z-buffer）      │
                                  │                               │
源单目深度 DA3 ──────────────► 稠密比较（粗网格 + 4×4 分块）──────┘
                                  │
                  得分 = 块中位对数误差，保留最好 floor(0.8·块数) 块取均值
                                  │
        共识支持（自身来源 1 票 + 其他来源各 1 票，<5°、<0.1 m）→ 组合分 = 渲染分 − 0.02·log(1+支持)
                                  │
                                  ▼
                        选最低分候选 → 输出位姿
```

## 与已有工作的关系

- DepthI2P（TMM 2026）：免训练深度一致性位姿检索/精修，直接相关工作；本模块不替换整条检索，而是在 FreeReg 多匹配器产生的固定候选池上做验证。
- InLoc 等：重渲染位姿验证是成熟工具；本模块的差异在处理可见性、支持区域、实测/补全深度区分，以及固定候选池上的公平对照。
- MaFreeI2P：候选位姿 + 学习代价体；本模块免训练、用显式几何。

## 代码

- `candidates.py`：从 `strict_{split}_cache_{matcher}.pkl` 生成候选并保存完整位姿矩阵、来源、种子、稀疏得分。
- `render_score.py`：目标点云渲染与两种评分（naive 全分辨率中位数；improved 粗网格 + 4×4 分块，默认不加可见性掩码）；z-buffer 用 `np.minimum.at`。
- `evaluate.py`：在同一批候选上比较稀疏分（自带分与统一并集边两种）、naive、improved、oracle 与固定单候选基线；缺失分支按失败计。
- `consensus_select.py`：按证据来源计票，比较纯渲染分、最大来源支持、组合分（另保留旧邻居计票作对照）；`--selfcheck-dup` 检查重复插入不改变选择；`--out-poses` 保存选中位姿。
- `verify_selection.py`：独立进程加载保存的位姿重新算误差（选择→保存→加载→评测闭环）。
- `candidates.py --extra-tau 0.2`：FreeReg 边改用 τ=0.2 再剪枝、再求解，作为额外候选来源（路线 A）。
- `diag_route_a.py` / `diag_route_b.py`：失败对诊断（候选是否存在、打分是否判别）。
- `timing.py`：候选生成与渲染打分相对 FreeReg 单次求解的耗时。
- `metrics.py`：按 FreeReg 官方 benchmark 口径计算 IR/FMR/RR/RRE/RTE（每个方法用其选中候选的对应集）。
- `--arms`：候选池剪裁（如 `fr,fr_tau0.2`），用于速度与成功率的权衡。
- `pipeline/`：从 FreeReg/pipeline 复制的模型结构代码。

## 冻结配置与结果（严格输入）

- 候选：默认五路（fr τ=0.3 / roma / eloftr / fuse_roma / fuse_eloftr）× 4 个种子；τ=0.2 是路线 A 的可选第六路，单独报告。
- 评分：网格 1/2、分块 4×4、块内中位对数误差保留最好 floor(0.8·T) 块（T=16 时实际丢弃 25%）；不启用可见性过滤。
- 选择：渲染分 − 0.02·log(1+来源支持数)；同源多种子与重复条目不加票。
- 结果（评审修正后）：六路调参 27/28、确认 24/24、参考 44/44；五路 28/24/42。FreeReg 单次 27/24/41。
- 修正说明：早先的“调参 28/28”部分来自融合回退的重复计票；稀疏分方向错误已修（21/20/31 → 27/22/38）。因此独立数据上没有增加成功对数，参考集 +1～+3 是历史数据。
- 完整指标（官方口径，`metrics.py`）：六路组合分在调参/确认/参考为 IR 0.930/0.953/0.933、FMR 1.000/1.000/1.000、RR 27/28、24/24、44/44、RRE 3.17°/2.38°/3.77°、RTE 0.128/0.095/0.121 m；FreeReg 单次为 IR 0.928/0.968/0.923、FMR 1.000/1.000/0.977、RR 27/24/41、RRE 3.96°/3.35°/3.66°、RTE 0.151/0.140/0.127 m。IR 按各自对应集算，不宜跨方法直接比大小。
- 速度（`timing.py`，单对）：候选生成 2.92 s（20 个候选，≈20× FreeReg 单次求解），渲染打分 51 ms；若以本项目特征提取耗时（约 22.7 s/对）为参照约 +13%，但计时不含匹配器前向与 DA3，不能据此宣称完整流程满足 3 倍预算；相对单次求解为 20.6 倍。
- 速度（`timing.py`，单对）：候选生成 2.92 s（20 个候选，≈20× FreeReg 单次求解），渲染打分 51 ms；若以本项目特征提取耗时（约 22.7 s/对）为参照约 +13%，但计时不含匹配器前向与 DA3，不能据此宣称完整流程满足 3 倍预算；相对单次求解为 20.6 倍。

## 数据

- 调参集：ScanNet `scene0265_02`、`0309_00`、`0334_02`、`0474_01`、`0477_01`、`0493_01`、`0569_00`（28 对）。
- 确认集：ScanNet `scene0578_01`、`0588_02`、`0642_02`、`0661_00`、`0694_00`、`0701_01`（24 对）。
- 参考集：上一轮 44 对（历史数据，非独立）。

## 复现

```bash
# 候选（含 τ=0.2 补路）
PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD" python experiments/freereg_renderverify/candidates.py \
  --split tune --seeds 4 --extra-tau 0.2 --out output/matchanything/rv_cand_tune_tau02.json
# 单候选打分比较（固定最终评分参数）
PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD" python experiments/freereg_renderverify/evaluate.py \
  --split tune --candidates output/matchanything/rv_cand_tune_tau02.json \
  --grid 2 --tiles 4 --viol-w 0 --out output/matchanything/rv_eval_tune_tau02.json
# 共识 / 组合分选择（保存位姿）
PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD" python experiments/freereg_renderverify/consensus_select.py \
  --split tune --candidates output/matchanything/rv_cand_tune_tau02.json --alpha 0.02 \
  --selfcheck-dup --out output/matchanything/rv_cons_tune.json \
  --out-poses output/matchanything/rv_sel_tune.json
# 独立进程评测
PYTHONPATH="$PWD/output/freereg_anchor/runtime-py38:$PWD" python experiments/freereg_renderverify/verify_selection.py \
  --split tune --poses output/matchanything/rv_sel_tune.json
```
