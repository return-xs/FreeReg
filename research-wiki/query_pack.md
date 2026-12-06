# Research Wiki Query Pack

_Auto-generated. Do not edit._

## Failed Ideas (avoid repeating)
- **FreeReg 逐点深度校正（评估后不立项）**: 
- **FreeReg 目标深度一步取特征**: 
- **FreeReg 局部仿射匹配精修（评估后不立项）**: 
- **FreeReg 多分辨率源侧几何描述子（Ex-Sim3 尺度假设的候选生成层迁移）**: 
- **FreeReg 剪枝回退与分支仲裁（评估后不立项）**: 
## Key Papers (141 total)
- [paper:al2025_rare_refine_any] RARE: Refine Any Registration of Pairwise Point Clouds via Zero-Shot Learning: 任意点云配准方法给出一个初始变换后，可以用它把两片点云投到同一视角的"小视差"深度图；冻结的 ControlNet 在这对小视差深度图上提取的扩散特征更可区分，于是把扩散特征与 3D 特征融合、再用一套无训练的"多候选 + 加权 SVD + 选内点最多"流程重估位姿，就能零样本地把原方法的 RR/R
- [paper:al2026_rayi2p_learning_rays] RayI2P: Learning Rays for Image-to-Point Cloud Registration: 把"这个图像块对应哪个 3D 点"换成一个监督信号更干净的问题——"这个图像块对应哪条 3D 射线"：每条射线用 Plücker 六维坐标（方向 + 矩）表示，先由跨模态注意力稠密回归出来，再由一个可微回归头直接从射线束解出相机位姿，于是绕开了 2D-3D 匹配固有的"一条视线穿过多点"歧义和"固定
- [paper:amrani2026_manifold_embedding_deep] Manifold Embedding of Deep Image Features for Image Matching via Neural Adjoint Maps: 把每个像素的深度特征当成高维顶点坐标，用有限元 Galerkin 法在图像网格上算出一个 Laplace-Beltrami 算子，再在这个谱空间里用神经伴随映射做非线性对齐——这样就把 3D 形状匹配里的函数映射框架搬到了 2D 图像匹配上，且不需要调核宽。
- [paper:an2025_enhance_imagetopointcloud_registration] Enhance Image-to-Point-Cloud Registration with Beltrami Flow: 把 image-to-point-cloud 配准重新解释成信息几何里的"流形对齐"问题：图像特征和点云特征各是一张流形，两者交集的质量决定对应质量；于是用 Beltrami flow（图上的热扩散）做一个可堆叠的特征交互层，让两张流形逐层"流"到一起，从而在训练样本很少时也能保持精度。
- [paper:an2026_exsim3_2d3d_pruning] Ex-Sim(3)-Reg: 2D-3D Correspondence Pruning via Extended Sim(3) Registration: 把带单目深度先验的 2D-3D 对应剪枝写成“逐对应尺度扰动”的扩展 Sim(3)：距离比投票估粗尺度、尺度参数化兼容图、最大团、稳健 SE(3)、P3P 细化；方法本身无学习参数，外围用预训练 2D3D-MATR。
- [paper:an2026_hgi2p_bridging_modalities] Hg-I2P: Bridging Modalities for Generalizable Image-to-Point-Cloud Registration via Heterogeneous Graphs: 把图像和点云各自用 SAM 切成区域，建一张“2D 区域—3D 区域”的异构图，用图上的多跳边同时做两件事：沿着跨模态边做特征交互来缩小模态鸿沟，用图上的投影一致性来剔除错误对应；这样在没见过的场景/数据集上比现有 I2P 方法更稳。
- [paper:an2026_learning_compact_representations] Learning Compact 3D Representations from Feed-Forward Novel View Synthesis: 与其给每个像素都预测一个三维高斯，不如用一小撮可学习的查询 token 通过自注意力去"认领"场景里真正必要的区域，只解出约 2K 个高斯；而这些 token 学到的注意力图本身就可以当作跨视角对应关系，直接拿来把任意二维特征抬到三维。
- [paper:an2026_oca_odedriv
## Recent Relationships (8 total)
  idea:freereg-direct-depth-latent --inspired_by--> paper:tang2023_emergent_correspondence_from
  idea:freereg-direct-depth-latent --inspired_by--> paper:wang2023_freereg_imagetopoint_cloud
  idea:freereg-missing-geometry-mask --inspired_by--> paper:wang2023_freereg_imagetopoint_cloud
  idea:freereg-sc2-compatibility-control --inspired_by--> paper:chen2022_sc2pcr_second_order
  idea:freereg-sc2-compatibility-control --inspired_by--> paper:yu2026_sparsegraphi2p_consistencyguided_hypothesis
  idea:freereg-handcrafted-local-geometry --inspired_by--> paper:drost2010_model_globally_match
  idea:freereg-handcrafted-local-geometry --inspired_by--> paper:guo2013_rotational_projection_statistics
  idea:freereg-multires-source-descriptor --tested_by--> exp:freereg-loststage-20261205
