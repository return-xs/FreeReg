# SSCOF M0 关键物体布局观察审计结果（2026-12-21，NO-GO for naive layout cards）

## 0. 研究动机与范围
用户指出：无色目标点云难以单独提取与图像对应的几何形体；先实验寻找构建“关键物体布局”观察的可行思路。本轮 M0 只做**观察审计**：在固定 72 对（7Scenes canonical dev56 + ScanNet RULE `PICF-P1-20261220` 16 distinct scenes）上，检验一种最朴素的“关键物体布局”构建（源 SAM3 raw owner-cell 卡 + 目标无色点云几何 proto-cards → 无标签对称最近质心布局距离）是否有可重复、能区分正确/错误候选的观察信号。GT 仅作离线审计/控制/冻结 bank 诊断；不训练、不改默认、不提出评分头/模块/公式用于方法，不声称 oracle 上界。

## 1. 实现与代码评审
- 新实验目录：`experiments/freereg_objlayout/`（从 `pipeline/` 复制的仅推理代码未改默认配置）。
  - `source_owner_cards.py`（GPU，`return-unicorrn`，仅冻结 SAM3 raw 推理）：固定 20 prompt × 200 raw queries = 4000 query slots；对 exact source coarse grid（stride 4）每像素 owner=argmax_j score_j·p_j（winner-take-all，无阈值）；保存 `owner_map`、`best_weight`、`valid_src`。新增 `expected_query_slots=4000`、`per_prompt_slots=200`、逐 prompt 槽数断言、缓存 `best_weight>=0` / `valid_src∈{0,1}` 整数 dtype 校验、GPU 计时 `torch.cuda.synchronize()`。
  - `objlayout_probe.py`（CPU，`return-freereg`）：源卡 `sam3_top16/32`（按 owner cell 质量取 top-K 加权质心/协方差/延展）与 `geo_top16/32`（同几何 KMeans 对照）；目标卡几何 KMeans K=16/32/64/seed1 与 voxel32 占据峰（无色、无语义、无 ID）；布局距离为对称最近质心加权平均 / 目标 bbox 对角线。离线评估冻结 14 槽 bank 的 argmin 诊断（RR/RRE/RTE/bad、scene-macro、AUC、repairs/regressions）、GT 对 near/far control 差、seed 稳定性；无效/缺失组合计 RR=0/bad=1，保留分母，RRE/RTE 排除无效位姿；空云显式记录全部 20 组合 invalid/None 并继续；`--limit` 前校验冻结 72 对 manifest 与 14 槽 bank 的 `(14,4,4)` 有限性契约。
  - `test_objlayout_units.py`：10/10 CPU 单测 PASS（合成反投影/源卡、KMeans/voxel 确定性、布局距离方向/权重/尺度、微小正质量保留/K>N/空云、非自逆旋移、无效组合分母/NA、空云记录契约、owner cache 契约含缺字段/非法 valid/负权/NaN/错网格/错 per_prompt/200.5、冻结清单篡改与 bank 契约、负权重点拒绝、观察 helper 无 GT 参数）。
- 流程图：`idea-stage/figures/objlayout_m0_flow.png`（`draw_objlayout_m0_flow.py`）；架构流程图 `idea-stage/figures/observation_arch_flow_20261221.png`。
- Codex gpt-6-astra(max) 代码评审（CLI fallback，只读）：
  - round1 session `01a2978b-9a38-7d32-90b8-286fb5ca3a77` **REJECT**（无效位姿/NaN污染、tiny positive mass 被 `>1e-12` 丢弃、owner 初始化、缓存/query 契约、空输入、场景宏/NA、输出卡诊断、bank 断言）→ 全部修复并重写聚合/缓存。
  - round2 session `01a29794-369b-7b31-a9be-56ebe6696b1f` **REJECT**（新缓存缺 `expected_query_slots` 必被拒；无效组合被排除出 RR/bad 分母；空云中断任务；固定清单/bank 契约未闭合；逐点权重/NA/valid/GPU 计时）→ 全部修复，单测扩至 10 项。
  - round3 session `01a2979e-0244-7c12-beb4-ab3a06bc43f1` **ACCEPT WITH FIXES**（无剩余 CRITICAL/MAJOR；2 MINOR：缓存复用端与消费端负权重/valid dtype 不一致；`int(x[1])` 截断接受 200.5）→ 两处 MINOR 已修复并加入回归断言（`_cache_ok` 与 `_validate_owner_cache` 对齐，`_slots_exact` 严格整数），10/10 PASS。审稿人独立静态/内存验证了真实清单 72 对、空云 main 路径与聚合分母；其指出的“计划中输出封存及其余稳定性检查未兑现”已标记待完成。
- 评审记录：`output/instance_observation_rethink/objlayout_code_review_{codex,round2_codex,round3_codex}.md` 与对应 `.log`。

## 2. 运行与成本
- GPU 检查：GPU0 5%/563 MiB 空闲，使用 GPU0（GPU1/2 忙）。未训练，仅冻结 SAM3 推理。
- 源 owner 缓存提取：63 unique frames，`source_owner_extract.log`，总 97.6s（含模型载入；逐帧 infer ~0.68–0.70s，load 首次计时含同步）；缓存 `output/freereg_objlayout/source_owner/<dataset>/<scene>/<digest>/` 63 个；首份 meta `raw_query_slots=4000/expected_query_slots=4000/per_prompt_slots=200`，20 个 prompt 槽计数均为 200；grid [120,160] (7S example)。
- smoke（固定前 2 对）：`output/freereg_objlayout/smoke.json`，exit 0，2 行 × 20 组合全 ok、严格 JSON 无 NaN，`total_main_s=0.767s`。
- 全量 72 对观察审计：`output/freereg_objlayout/m0_layout_audit.json` / `.log`，exit 0，72 行 × 20 组合全 ok（无跳过），`total_main_s=8.831s`（owner_load 0.023s + source_cards 2.140s + target_cards 3.543s + eval 1.568s；约 8.16 pair/s 仅观察审计计算，不含基础模型，非默认端到端 FPS）。无跳过、无空云。
- 默认冻结：`config/d1d_default.yaml` mtime `2026-12-20 20:55:06`，未改；StructBank-MEV 未改。

## 3. 主结果（固定 72 对；每组合均为 20 组预注册之一）
基线（冻结 14 槽 bank/存档所选）：7S mean baseline RR = 0.5000（56 对），SN = 0.5625（16 对）；oracle（bank 含 RR1）比例 7S 0.6607、SN 0.7500。

### 7Scenes（scene-macro）
- 20 组合 selected RR 范围 **0.1429–0.2500**（中位 0.2143），全部低于基线 0.5000；repairs 0–2，regressions 14–21。
- 最高组合（并列 0.2500）：`geo_top32__kmeans16`（RRE 6.323°/RTE 0.2408m/bad 0.8750(49)/AUC 0.4886/rep-reg 0/14）、`geo_top32__kmeans64`（RRE 6.012°/RTE 0.2340/bad 0.8214(46)/AUC 0.5088/2-16）、`geo_top32__voxel32`（RRE 7.356°/RTE 0.2578/bad 0.8571(48)/AUC 0.5388/1-15）、`sam3_top32__kmeans32`（RRE 10.525°/RTE 0.2588/bad 0.8214(46)/AUC 0.5380/1-15）。
- 预注册主源 `sam3_top16__kmeans32`：RR 0.2321，RRE 10.595°，RTE 0.2720 m，bad 49/56，AUC 0.5143，rep/reg 1/16，top1(RR1|oracle) 0.3291。
- GT 布局距离 vs near control：均值差 −0.0007（scale ~0.09）；vs far −0.0140；winNear 0.588（接近随机 0.5）。near ±3°/±5cm 控制几乎不改变对称最近质心距离。
- seed 稳定性（kmeans32 seed0 vs seed1 的 bank argmin 一致率）：0.580（n=224）。
- 代表性卡：source SAM3 top 卡 weight ~2500–4000、extent 对角 ~0.5–0.9m（多为大片背景/wall/floor 区域）；target kmeans 卡 extent ~0.16–0.23m，源/目标卡尺度与拓扑不匹配。

### ScanNet（scene-macro，16 distinct scenes）
- 20 组合 selected RR 范围 **0.2500–0.5000**（中位 0.3750）；最高 0.5000 仍低于基线 0.5625；repairs 0–2，regressions 2–5。
- 最高组合：`geo_top32__kmeans32_seed1` RR 0.5000（RRE 7.044°/RTE 0.2272/bad 0.6250/10/AUC 0.7690/2-3）、`sam3_top16__kmeans32` RR 0.5000（RRE 6.003°/RTE 0.2372/bad 0.6875/11/AUC 0.7905/2-3）、`sam3_top16__kmeans32_seed1` RR 0.5000（RRE 3.762°/RTE 0.1827/bad 0.6875/11/AUC 0.8159/1-2）、`sam3_top16__kmeans64` RR 0.5000（RRE 5.495°/RTE 0.2065/bad 0.5625/9/AUC 0.7870/2-3）、`sam3_top32__kmeans32` RR 0.5000（RRE 4.366°/RTE 0.1951/bad 0.6875/11/AUC 0.7645/2-3）。
- 预注册主源 `sam3_top16__kmeans32`：RR 0.5000，RRE 6.003°，RTE 0.2372，bad 11/16，AUC 0.7905，rep/reg 2/3，top1(RR1|oracle) 0.6667。
- GT vs near 差 −0.0005，vs far −0.0170，winNear 0.635；7S 几乎 chance，SN 轻微信号但被候选选择退化和基线差距抵消。
- seed 稳定性：0.594（n=64）。

### 源 SAM3 vs 几何分组对照
- 匹配同目标构造的 10 对源变体（sam3_top16/32 vs geo_top16/32，5 个 target 变体 × 2 k）：7S 560 次组合中 490 ties、33 wins/37 losses，均值 RR 差 −0.0071；SN 160 次中 130 ties、17 wins/13 losses，均值 +0.025。没有一致、稳定的方向性收益。
- 由预注册规则（不能只看单数据集/单最优组合，且需超过基线/控制）：**本轮“原始 SAM3 owner 大卡 + 无色点云几何聚类卡 + 对称最近质心距离”构建 NO-GO**；7S 大幅退化（.50→.25），SN 最多打平但低于基线且 repair<regression，GT 对 near 控制几乎不可分，seed argmin 仅约 0.58–0.59 一致。

## 4. 失败原因诊断（不是性能/优化问题）
1. **选出的不是关键物体卡**：源 top-K 按质量选中的是墙/地面/大背景或大块区域（extent 0.5–0.9m），target kmeans 是密集点云均分 Voronoi blobs（extent 0.16–0.23m），并非同层级物体；source 是可见轮廓、target 是采样表面，二者拓扑/尺度不匹配。
2. **对称最近质心距离对近位姿几乎不变**：near ±3°/±5cm 与 GT 的布局距离差仅 ~0.0007（尺度 ~0.09 的 <1%），winNear 7S 0.588/SN 0.635；最近邻匹配会吸收小旋转/平移，AUC 7S ~0.49–0.54（chance），无法支持细粒度候选排序。
3. **目标无语义/实例标签下，纯几何 kmeans/voxel 不能产生稳定的“关键对象”身份**：无支撑/重力/占据峰值结构，聚类只是空间剖分；在 7S 部分观测/非重叠更多，表现更差（SN AUC 较高但 RR 仍退）。
4. **缺少一对一/部分对应与可解释账本**：全对称最近质心把“不可见/未观测”的卡当作必须匹配的证据，未建模 split/merge 与部分可见；本次“布局观察”仍只是独立的 dense 几何块比较，没有承载面参照与候选解释验证。

## 5. 结论与对“关键物体布局”的下一步启示
- **结论**：朴素布局卡构建不可用于默认/不作 SSCOF M1 进入条件；本轮不部署、不调参数、不换样本；默认冻结不变。此结论只否证“原始 SAM3 top-mass 卡 + 几何聚类卡 + 对称最近质心”的实现，不否证“承载面—占位星座”架构。
- **下一思路（需重新设计+评审后实验）**：
  1. 先建**承载参照/重力框架**（源 DA3 深度平面/法向；目标几何平面/高度场），再定义“承载面上的可见占位卡/占据峰”，让两侧处于同一几何层级，而不是图像块 vs kmeans 块。
  2. 关键物体卡须用**相对承载面的位置/高度/延展/接触关系**表示（非语义、无 ID），并以连续支持/固定候选预算选择，不用硬阈值分类；保留无承载面/低纹理路径。
  3. 布局比较改为**部分可见/多对多占位星座匹配**（固定预算假设、重复/对称置换、split/merge 证据），配合**解释账本/复看**；先在合成扰动上验证近位姿敏感性（GT vs ±3°/±5cm 应可分辨）再进入 candidate bank。
  4. 稳定性审计补全（深度扰动、mask split/merge、重复节点不重复计票）待下一轮；本轮仅完成固定卡层 seed 稳定性和 GT/近远端控制。

## 6. 复现命令
```bash
# GPU（return-unicorrn，使用空闲 GPU0；已执行）
python -m experiments.freereg_objlayout.source_owner_cards --gpu 0
# CPU（return-freereg；已执行 smoke 与全量）
CUDA_VISIBLE_DEVICES='' python -B -m experiments.freereg_objlayout.objlayout_probe --limit 2 --out output/freereg_objlayout/smoke.json
CUDA_VISIBLE_DEVICES='' python -B -m experiments.freereg_objlayout.objlayout_probe --out output/freereg_objlayout/m0_layout_audit.json
PYTHONPATH=. python experiments/freereg_objlayout/test_objlayout_units.py  # 10/10 PASS
```
