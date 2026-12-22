# freereg_objlayout — SSCOF M0 关键物体布局观察审计

研究动机：无色目标点云难以单独提取与图像对应的几何形体；本目录先做观察审计，检验最朴素“源 SAM3 raw owner-cell 卡 + 目标无色几何 kmeans/voxel 卡 + 对称最近质心布局距离”是否提供可重复、能区分正确/错误候选的观察信号。仅冻结预训练模型推理，不训练、不改默认 `config/d1d_default.yaml` / StructBank-MEV；GT 只在离线审计评估/控制中读取。

## 文件
- `pipeline/`：从项目根 `pipeline/` 复制，仅作实验目录结构要求；本 M0 不修改默认 pipeline。
- `source_owner_cards.py`（GPU，conda `return-unicorrn`，仅冻结 SAM3 raw 推理）：固定 20 prompt × 200 raw query = 4000 slots；exact coarse grid (stride4) 每像素 `owner=argmax_j(score_j*p_j)`；保存 `owner_map/best_weight/valid_src` 与 meta（含 `expected_query_slots=4000`、`per_prompt_slots=200`、逐 prompt 槽数断言、缓存复用契约与 GPU 同步计时）。
- `objlayout_probe.py`（CPU，conda `return-freereg`）：构建源卡 `sam3_top16/32` 与几何对照 `geo_top16/32`、目标卡 `kmeans16/32/64/seed1` 与 `voxel32`；20 组合；离线评估冻结 14 槽 bank 诊断与 GT/近远端控制；无跳过分母缩小（无效组合 RR=0/bad=1），空云显式记录 20 组合 invalid/None 并继续；`--limit` 前校验固定 72 对 manifest 与 bank transform 契约。
- `test_objlayout_units.py`：10 项 CPU 单测（含缓存/聚合/空云/清单/bank 契约回归）。
- 结果/分析：`idea-stage/SSCOF_M0_LAYOUT_AUDIT_RESULTS_20261221.md`；输出 `output/freereg_objlayout/`；流程图 `idea-stage/figures/objlayout_m0_flow.png`。

## 复现
```bash
# GPU：仅冻结 SAM3 raw 推理；先 nvidia-smi 选空闲 GPU（本次 GPU0）
python -m experiments.freereg_objlayout.source_owner_cards --gpu 0

# CPU：smoke 与固定 72 对
CUDA_VISIBLE_DEVICES='' python -B -m experiments.freereg_objlayout.objlayout_probe --limit 2 --out output/freereg_objlayout/smoke.json
CUDA_VISIBLE_DEVICES='' python -B -m experiments.freereg_objlayout.objlayout_probe --out output/freereg_objlayout/m0_layout_audit.json

PYTHONPATH=. python experiments/freereg_objlayout/test_objlayout_units.py  # 10/10 PASS
```

## 当前状态（2026-12-21）
固定 72 对全量结果：7S 20 组合 RR 0.1429–0.2500（基线 0.5000），ScanNet 0.2500–0.5000（基线 0.5625）；GT 与 ±3°/±5cm near 控制的布局距离几乎不可分（差 ~0.0005–0.0013，winNear 0.588/0.635）。**该朴素构建 NO-GO**，不进入 M1；默认冻结未改。下一步需先建立承载面/重力参照与占据峰对象级观察并验证近位姿敏感性。深度扰动/mask split-merge/重复节点计票等稳定性检查待完成。
