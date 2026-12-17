# D1/D2 噪声归一化 + D4 比值匹配接入主流程（2026-12-16）

代码：
- `experiments/freereg_coarsepose/region_sample_probe.py`：新增 `noise_adaptive`，用局部切平面噪声尺度中位数 `sigma_med / sigma_ref=0.0023`（clip 0.5–2.0）缩放所有米制阈值，并同步缩放 `occl_jump`；meta 记录 `adaptive_scale/sigma_med`。
- `experiments/freereg_coarsepose/cloud_struct_region.py`：透传噪声自适应选项，按同一 `adaptive_scale` 缩放关键边 B 阈值。
- `experiments/freereg_coarsepose/pair_match.py`：新增 `use_ratio_test/ratio_thr=0.85`；按 query 前两个**不同 physical pair**（不受绝对距离预截断影响）做 ratio test；拒绝 `d2<=0` 的零距离歧义；通过后仅保留最佳 pair 再施加 `max_d`。
- `experiments/freereg_coarsepose/configs.py`：新增 `CP_ADAPT_REGION`（D1/D2）、`CP_ADAPT_RATIO`（D4）、`CP_ADAPT`（组合）。
- `run_coarsepose.py`：sealed code hash 加入 `adaptive_features.py`。
- Codex xhigh 评审发现并修复 3 项：ratio 前 `max_d` 截断绕过、`d2=0` 误保留、extractor `occl_jump` 未缩放。修复后 dev/test 正式结果均为当前代码哈希。

## 正式结果（无 GT 推理，GT 仅离线评测；code_hash_ok=true）

| split | config | n_acc | wrong | IR | IN | FMR | IR_dir | IR_gt | RR | RRE | RTE | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev24 | CP_REGION (baseline) | 16 | 4 | .305 | 7.96 | .542 | .177 | .441 | .500 | 10.53° | .381 | .106 |
| dev24 | CP_ADAPT_REGION | 19 | 2 | .385 | 7.88 | .792 | .216 | .616 | .708 | 5.45° | .216 | .106 |
| dev24 | CP_ADAPT_RATIO | 16 | 5 | .293 | 6.96 | .542 | .179 | .416 | .458 | 18.91° | .444 | .117 |
| dev24 | CP_ADAPT | 18 | 2 | .403 | 8.54 | .708 | .240 | .536 | .667 | 13.97° | .522 | .116 |
| test24 | CP_REGION (baseline) | 2 | 1 | .038 | .875 | .042 | .024 | .024 | .042 | 11.62° | .602 | .102 |
| test24 | CP_ADAPT_REGION | 5 | 4 | .030 | .792 | .042 | .019 | .038 | .042 | 81.17° | 1.021 | .102 |
| test24 | CP_ADAPT_RATIO | 2 | 1 | .040 | .833 | .042 | .024 | .025 | .042 | 6.30° | .580 | .112 |
| test24 | CP_ADAPT | 4 | 3 | .030 | .708 | .042 | .019 | .030 | .042 | 98.92° | 1.117 | .111 |

## 结论
- **D1/D2 区域噪声归一化（CP_ADAPT_REGION）在 dev24 有效**：accepted RR .500→.708、IR .305→.385、FMR .542→.792、误接受 4→2、RRE 10.53→5.45°、RTE .381→.216m；但 test24 accepted 5（4 wrong），大基线误接受恶化，说明 dev 收益不能直接外推 gap5。
- **D4 ratio 匹配单独使用（CP_ADAPT_RATIO）在 dev24 退化**：RR .458、wrong 5、RRE 18.91°，比 baseline 更差；probe 显示 ratio≤.85 仅保留 7–10% 查询，可能过严损失真实对应。
- **组合 CP_ADAPT**：dev accepted RR .667、IR .403、wrong 2，优于 baseline 但弱于 region-only、RRE 13.97°（ratio 副作用）；test24 仍失败。
- 建议后续以 CP_ADAPT_REGION 为有效主分支；ratio 阈值/特征需放宽或改用 soft ratio 权重，而不是当前硬筛选。
