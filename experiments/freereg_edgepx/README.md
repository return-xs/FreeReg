# freereg_edgepx：边缘点/像素级跨模态对应前端（EdgePX）

Training-free、不读 GT、不用 FreeReg 分支/特征/注册缓存。源端由 SAM3 关键结构实例
（物体/平面/边界）组织，DA3 度量深度提供 3D 提升、切向、类型与平面属性；目标端只在
`raw_recon`（raw 深度 16×16 棋盘 50% 分块）的重建 C/P/B 边上采样；`raw_holdout`
只进入独立验收 witness。

## 模块
- `edge_points.py`：源端/目标端关键结构边缘点采样、属性与邻域结构
  （mid/endpoint/corner/T-junction）、SAM3 轮廓采样（局部同侧深度、严格像素射线、
  同侧 3D 切向、B/C/P 统一定义）、固定预算与按实例分配、
  `source_mode ∈ {da3+sam3, da3, sam3}`。
- `pair_match.py`：边点对几何描述子（旋转不变角度项 + 无向法向项 + 度量距离先验）、
  目标点对 bank KD-tree 检索、加权对应投票（同一物理候选去重）、
  3 点相似变换 RANSAC（vote 加权+均匀混合、三角形非共线/尺度一致性、批量 Umeyama、
  一对一快速评分）、可选 2 点+切向 proposal 消融、1-1 精化
  （真实点估计尺度 + 独立无向方向 Procrustes 项）。
- `configs.py`：正式代号 `EDGEPX_MAIN` 与消融 `EDGEPX_DA3ONLY/SAM3ONLY/2PT/BOTH/
  NONORM/CONTEXT/NO_DIRREF`；所有配置固定 500 点预算、RANSAC 预算与 seed。
- `run_edgepx.py`：每 pair 独立进程推理，输入允许列表、sealed 输出
  （config、manifest_md5、code_hashes、耗时、假设日志），门控显式
  `G0_obs_full + edge_support>=8`，`accepted` 与 `top_gate/top_inl` 诊断分离。
- `eval_edgepx.py`：独立 GT 评测（IR/IN/FMR、IR_dir、IR_gtd/IN_gtd/FMR_gtd、
  RR/RRE/RTE/strict_RR、FPS、per-scene），manifest 全量作分母，abstain 计零/失败。
- `test_edgepx.py`：合成相似变换、法向翻号不变性、点+方向精化、空云、共线退化、
  SAM3 像素射线一致性（用 python 直接调用 test_*，环境无 pytest）。

## 运行
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
conda run --no-capture-output -n return-freereg python experiments/freereg_edgepx/run_edgepx.py \
  --dataset scannet --split dev24 --config EDGEPX_MAIN --jobs 8 \
  --out output/freereg_edgepx/dev24_EDGEPX_MAIN.json
PYTHONPATH=. conda run --no-capture-output -n return-freereg python \
  experiments/freereg_edgepx/eval_edgepx.py \
  --sealed output/freereg_edgepx/dev24_EDGEPX_MAIN.json \
  --manifest output/freereg_arch/manifests/scannet_dev24.json \
  --out output/freereg_edgepx/dev24_EDGEPX_MAIN_metrics.json
```
- 计时口径：`pair_total_time_s` 包含输入加载（RGB/DA3/raw/meta/masks）+ target base
  提取 + 源结构/边点提取 + witness + 匹配/RANSAC/精化 + 门控观测；SAM3 与 DA3 深度
  离线预计算不计入（与历史口径一致，属“预计算输入下的在线 FPS”）；硬件/线程与
  摊销成本需在结果说明。单 pair 约 10–22s（dev 试点 0.059 pairs/s）。
- `experiments/freereg_edgepx/pipeline/` 为项目 pipeline 的只读拷贝，运行时不启用
  FreeReg 分支/特征/缓存。
