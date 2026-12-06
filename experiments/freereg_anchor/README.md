# FreeReg 冻结前馈配准

`freereg_anchor` 从 `pipeline/` 复制；原方法未改。新入口 `cli.py` 实际调用 `model.py`、`features.py`、`matching.py`、`pose.py` 和 `benchmark.py`；保留的 `gen_*.py` 是原始参考，不在新入口的推理链里。

## 模型和输入

- 一张 RGB 和内参，加米制实测点。 `.ply` / `.npy` 不要求有深度投影；也可直接提供原始传感器深度 PNG 和该传感器内参，先反投影并保留原始点索引。不输入目标相机外参。
- 冻结原 FreeReg 的 ZoeDepth、FCGF、Stable Diffusion、深度 ControlNet。深度分支读取**固定噪声、固定时刻**下的一次中间特征，不调用原 FreeReg 的 DDIM 生成过程，不能称为等价复用原深度特征。无原生投影时用两侧同一冻结 FCGF。不生成虚构三维点参与位姿求解。
- 参考源码：FlashVGGT `flashvggt/layers/attention.py` 的紧凑键值；WovenAnchorMatcher `src/woven_anchor/woven_anchor_module/{window_ops,anchor_attention}.py` 的带掩码窗口；RePack-then-Refine `stage1/repack/modules/repack_blocks.py` 的冻结原特征入口；COG `core/COG/model/oneref_predator_fine_point_matching.py` 的对应可信度与拒配思路；SFA-DIFT 参考已保存的全文，不需要其源码或权重。实现是固定池化、双向区域候选并集、局部原特征互选与分差拒配，不加载上述项目。
- 求解一次归一化线性像素–三维点位姿，投影旋转到合法旋转矩阵并线性解平移。没有 RANSAC、回退随机位姿、位姿迭代或后修正。成功输出点云→相机矩阵；失败 `transform` 为空。线性求解对错配和近共面情形敏感，拒绝率要用真实评测核实。

## 本地启动

从 FreeReg 根目录运行，使用已有 `return-freereg` 环境。ZoeDepth 会执行本地 MiDaS 的 `hubconf.py` 构造模型；只在确认这个源码目录可以执行后运行。默认 MiDaS 为同级 `../MiDaS`，可用 `--midas-dir` 指定。使用现有 FreeReg 权重，默认可发现现有本地 CLIP 快照，也可用 `--clip-dir` 指定；不自动下载。

```bash
# 先用 nvidia-smi 确认所选卡仍然空闲。
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python -m experiments.freereg_anchor.cli --dataset demo register \
  --rgb data/demo/source_rgb.png --cloud data/demo/target_pc.ply \
  --out output/freereg_anchor/demo-v1.npz
python -m experiments.freereg_anchor.cli --dataset 3dmatch benchmark \
  --out output/freereg_anchor/smoke-3dmatch-v1 --limit 2 --warmup 1
python -m experiments.freereg_anchor.cli --dataset 3dmatch score \
  --out output/freereg_anchor/smoke-3dmatch-v1
```

将数据集替换为 `kitti` 或 `scannet`；正式运行去掉 `--limit`，输出目录不能已存在。`benchmark` 不读取位姿或 RGB 标注深度；`score` 独立加载保存的预测，在评分时才读取数据集真值。三套基准提供目标帧原始深度，不是完整独立的激光扫描；原版 KITTI-DC / ScanNet 用补密输入，不能不加说明就比较。没有可评分匹配时内点率记零；失败进入配准召回分母，旋转和平移误差另报有效输出数。延迟统计含模型内预处理、编码、匹配和求解，不含磁盘读写、原始深度转点云、加载权重或真值评分。旧结果缓存不能用于计时。

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m unittest freereg_anchor.test_pipeline -v
```

上面的单元检查验证程序约定，不是对冻结权重的配准效果测试。
