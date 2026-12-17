# 自适应阈值/非线性特征子调研（5 方向，2026-12-16）

## D1 局部噪声尺度与不确定性归一化
**问题抽象**：深度/法向来自含噪观测，固定米制/角度阈值无法区分“真实结构跳变”与“噪声波动”；需要从数据本身估计局部观测不确定性，并把残差变成无量纲统计量。
**别人怎么做**：
- 鲁棒统计：Huber (1964) robust estimation；Rousseeuw & Croux (1993) MAD；Tukey biweight；局部残差 MAD/IQR 估计噪声尺度。
- 局部表面分析：Hoppe et al. (1992) PCA 法向；Pauly et al. (2002) 点云局部微分属性；Mitra & Nguyen (2003) 噪声下法向估计偏差分析；Boulch & Marlet (2012, CVPR) Fast Normal Estimation；法向不确定性可由局部协方差特征值/拟合残差估计。
- 深度相机噪声模型：Kinect/结构光噪声随深度平方增长（Khoshelham & Elberink 2012）；因此应使用 z/σ_d 归一化而不是固定深度差。
- 自适应尺度：Mean Shift (Comaniciu & Meer 2002)、Felzenszwalb & Huttenlocher 2004 图割能量、SLIC 局部自适应距离（Achanta et al. 2012）；RANSAC 系列用内点阈值相对噪声尺度（RANSAC Fischler & Bolles 1981; MSAC/MLESAC Torr & Zisserman 2000; LO-RANSAC Chum et al. 2003）。
**可迁移**：σ_d(x) 由局部切平面残差鲁棒尺度（MAD/IQR）估计；法向不确定性由区域 PCA 特征值 + 局部法向离散度估计；所有后续残差/角度除了绝对量再计算归一化 z-score，阈值只作为分位数/显著性参数。

## D2 区域分割、合并与碎片包含的鲁棒统计替代
**问题抽象**：平面区域生长/合并/包含本质是“点/区域是否来自同一平面”的模型选择问题；固定 RMS/距离/比例阈值对噪声、斜面和遮挡分布敏感。
**别人怎么做**：
- 点云平面分割：RANSAC/序列 RANSAC（Fischler & Bolles 1981; Schnabel et al. 2007 Efficient RANSAC）；区域生长（Besl & Jain 1988; Rabbani et al. 2006）；法向/曲率驱动分割（Boulch & Marlet 2012; Limberger & Döllner 2016）。
- 模型选择/合并：MDL/BIC/AIC 与 F-test 比较分开/联合拟合残差方差；图割/层次合并能量（Felzenszwalb & Huttenlocher 2004）；Vegas 等区域合并。
- 鲁棒拟合：LMedS/Rousseeuw；MAD 归一化残差；鲁棒 PCA（加权迭代重加权）。
- 深度平面/边缘联合：DepthCut (Taylor et al. 2017)；RGB-D 平面分割/结构化 SLAM（2010.07997）；超像素/分水岭避免固定面积阈值。
**可迁移**：用鲁棒残差尺度（MAD）和 F-test/MDL 替代 `max_rms/merge_rms/merge_dist`；用局部噪声归一化边概率替代 `jump_thr/plane_tol`；区域邻接图上的主导邻接比/包含层级/平面后验替代 `frag_ratio/contain_ratio` 固定拍数；碎片合并用多尺度持续性/图能量而非固定面积数。

## D3 关键结构边缘 B/C/P 软分类
**问题抽象**：深度不连续（B）、平面折线（C）、弱接缝（P）不是绝对 0.085m/22° 能分开的；需要相对几何量 + 不确定性 + 软概率。
**别人怎么做**：
- 概率边缘：Martin et al. 2004 Pb（亮度/颜色/纹理梯度）；Dollar & Zitnick 2014 Structured Edge；HED (Xie & Tu 2015)、RCF (Liu et al. 2017)；不确定性感知边缘 UAED (2303.11828) 已入库。
- RGB-D/深度边缘：DepthCut (1705.07844)；遮挡边界检测与双表面外推（MoDOT 2505.21231; TwinSurface 2104.02253）；法向折痕/平面边界（Weber et al. 2010; Limberger & Döllner 2016）。
- 概率模型比较：两侧点集分别拟合平面 vs 单平面/多平面的残差比（GLRT/F-test）；二面角用余弦距离相对于法向估计方差归一化。
**可迁移**：B 特征 = 一侧平面外推到另一像素的预测深度残差 z-score + log 深度比；C 特征 = normal geodesic distance / 法向不确定性；输出 `(p_B,p_C,p_P)` 连续分数供匹配使用（替代离散 hard type + `type_compat_cost`）。

## D4 描述子、方向、尺度自归一化匹配与自适应 RANSAC
**问题抽象**：匹配阈值（3D 距离、方向角、尺度范围、特征距离）都是绝对或手调量；真实匹配应通过相对名次/比值/循环一致性/统计显著性筛选。
**别人怎么做**：
- 比值检验/互近邻：SIFT (Lowe 2004) ratio test；mutual nearest neighbor；GMS (Bian et al. 2017) 网格运动统计；SuperGlue（学习式，仅作对照）。
- 方向统计：圆形均值 resultant length / von Mises（Fisher 1993）；切向不确定性加权。
- 鲁棒估计与自适应预算：RANSAC/MSAC/LO-RANSAC/PROSAC (Chum & Matas 2005)；GNC (Yang et al. 2020 TEASER) 渐进非凸；anytime RANSAC 用支持度饱和/置信上界停止。
- 尺度：log-scale 参数化使尺度比变为平移；以深度比/局部几何尺度构造软先验。
**可迁移**：每帧 kNN 描述子距离的比值检验 + z-score/rank 替代 `max_feat_dist`；3D 残差按局部噪声尺度归一化；方向用 circular resultant/归一化夹角；尺度用 log-scale 软先验；RANSAC 预算按支持度饱和停止。

## D5 每 pair 零假设/置换校准与非线性验证门控
**问题抽象**：验证门控本质是显著性检验和模型选择问题；固定阈值硬 AND 无法适应每对视角/场景/点数，且线性手调权重不可解释。
**别人怎么做**：
- 置换/随机化检验：Good (2005) Permutation Tests；统计重采样/零分布校准 p-value；交叉验证/cycle consistency（Zhou et al. 2016）。
- 配准验证/离群过滤：RANSAC 内点支持；overlap/inlier ratio + 唯一像素；TEASER++ (Yang et al. 2020) GNC；图一致性谱匹配（Leordeanu & Hebert 2005）。
- 多特征融合：ROC/似然比校准、秩聚合、Pareto 支配、isotonic/概率校准；避免不可解释的固定阈值 AND。
**可迁移**：对每 pair 构造随机/置乱对应或随机位姿零分布，计算残差/边对齐/唯一投影/循环一致性的基于置换的 z-score 与 p-value；用非线性特征聚合/秩显著性替代 12 个硬阈值和固定权重；保留可行时独立几何验证/弃权。
