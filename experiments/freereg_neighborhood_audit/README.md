# 邻域支持只读诊断

本目录不包含新模型，也不修改 `pipeline/`。它只做一件事：在**原版已经失败**的帧对上，复用已保存的原版冻结特征，重建原版候选集合与原版等权平方距离，再给每个候选附加一个“邻域支持”计数，交给独立进程用数据集真值判读“原分数接近时，正确候选是否更常被邻域支持”。

- `cohorts.py`：冻结的失败帧对清单与来源（主队列来自 32 对开发重放的原版失败；次队列是历史原版臂失败，单独报告）。
- `audit.py`：只读候选索引、原分数、真实/置换邻域支持，输出 `candidates.json`（不读真值）。同时校验重建的原互选边与未改动的原匹配器逐条一致。
- `evaluate.py`：独立进程读取 `candidates.json` 与数据集评测深度/位姿，输出 `metrics.json` 与按场景的判读。

## 数据流

```text
已保存冻结特征 → 原联合降维、原关键点、原 0.5/0.5 拼接 → 原候选集与原分数矩阵
→ 每查询前 20 个候选（判读用 K=5/10/20，主结论 K=10）
→ 二维 8 近邻图 → 邻域内原互选边计数 / 64（中心边自排除）+ 目标端点置换对照
→ candidates.json（无标签）
→ evaluate.py：数据集真值 → 同查询“最好真候选 vs 1.2 倍分数带内最好假候选”配对比较
```

诊断规则、判读与停止条件见 [`refine-logs/DIAGNOSTIC_PLAN_20261130_neighborhood_support.md`](../refine-logs/DIAGNOSTIC_PLAN_20261130_neighborhood_support.md)。训练：无。

## 运行

```bash
python -m experiments.freereg_neighborhood_audit.audit --cohort primary \
  --out output/freereg_neighborhood_audit/primary
python -m experiments.freereg_neighborhood_audit.evaluate --audit output/freereg_neighborhood_audit/primary
# 次队列（KITTI-DC 历史原版臂失败），单独目录
python -m experiments.freereg_neighborhood_audit.audit --cohort secondary \
  --out output/freereg_neighborhood_audit/secondary
python -m experiments.freereg_neighborhood_audit.evaluate --audit output/freereg_neighborhood_audit/secondary
```
