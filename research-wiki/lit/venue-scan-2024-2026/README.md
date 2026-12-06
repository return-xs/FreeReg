# 2024–2026 期刊/会议补扫（光学 / 数学 / 交叉）

检索日期：2026-12-04。检索源：OpenAlex（按 `AGENTS.md` 列出的期刊/会议来源限定），辅以 Semantic Scholar + arXiv 找开放全文。

## 检索范围与查询词

| 方向 | 来源 | 查询词 |
|---|---|---|
| 光学 | Optics Express, Applied Optics, Nature Photonics, Light: Science & Applications | LiDAR、depth estimation、structured light、time-of-flight、single-photon 3D imaging、3D measurement、metrology |
| 交叉 | ISPRS J. Photogrammetry and Remote Sensing | point cloud registration、image matching、LiDAR odometry、3D reconstruction、depth completion、bundle adjustment |
| 交叉 | SIAM J. Imaging Sciences, Inverse Problems and Imaging, JMIV, SGP | registration、optimal transport、uncertainty quantification、plug-and-play、diffusion prior、pose estimation |
| 数学 | Annals of Mathematics, Inventiones Mathematicae, JAMS, Acta Mathematica | optimal transport、Wasserstein、geometry、inverse problem |

筛选标准：2024-01-01 之后发表；标题/摘要与三维视觉、深度/点云、配准、位姿、逆问题、不确定性、扩散先验之一相关；优先有开放全文。纯光学器件/材料/通信论文不入选。

## 入选与处理结果

| # | 来源 | 日期 | 标题 | 全文 | 笔记 |
|---|---|---|---|---|---|
| 1 | OE | 2024-01-16 | Depth estimation in SPAD-based LIDAR sensors | 仅摘要 | `papers/chen2024_depth_estimation_spadbased.md` |
| 2 | OE | 2026-09-21 | Physics-aware depth estimation network for dense, accurate, and fast metasurface-based structur | 仅摘要 | `papers/sun2026_physicsaware_depth_estimation.md` |
| 3 | OE | 2025-06-17 | Temporal line-shifting structured light for robust high-precision 3D reconstruction | 仅摘要 | `papers/zeng2025_temporal_lineshifting_structured.md` |
| 4 | OE | 2025-09-03 | High-quality polarization 3D reconstruction of weakly textured objects by fusing multi-view ima | 仅摘要 | `papers/zhu2025_highquality_polarization_reconstruction.md` |
| 5 | AO | 2026-04-30 | CAR-LOAM: color-assisted robust LiDAR odometry and mapping for solid-state LiDARs | 已下载 | `papers/lu2026_carloam_colorassisted_robust.md` |
| 6 | AO | 2025-07-03 | Detail-aware multi-view stereo network for depth estimation | 已下载 | `papers/tian2025_detailaware_multiview_stereo.md` |
| 7 | LSA | 2024-09-05 | Aberration-robust monocular passive depth sensing using a meta-imaging camera | 已下载 | `papers/cao2024_aberrationrobust_monocular_passive.md` |
| 8 | ISPRS | 2025-06-05 | Cross-modal feature fusion for robust point cloud registration with ambiguous geometry | 已下载 | `papers/wang2025_crossmodal_feature_fusion.md` |
| 9 | ISPRS | 2025-06-27 | Piecewise-ICP: Efficient and robust registration for 4D point clouds in permanent laser scannin | 仅摘要 | `papers/yang2025_piecewiseicp_efficient_robust.md` |
| 10 | ISPRS | 2026-02-06 | L2M-Reg: Building-level uncertainty-aware registration of outdoor LiDAR point clouds and semant | 已下载 | `papers/xu2026_l2mreg_buildinglevel_uncertaintyaware.md` |
| 11 | ISPRS | 2026-02-06 | Multimodal remote sensing change detection: An image matching perspective | 仅摘要 | `papers/chen2026_multimodal_remote_sensing.md` |
| 12 | ISPRS | 2024-04-26 | Bundle adjustment with motion constraints for uncalibrated multi-camera systems at the ground l | 仅摘要 | `papers/huang2024_bundle_adjustment_motion.md` |
| 13 | SIAM | 2024-02-07 | Posterior-Variance–Based Error Quantification for Inverse Problems in Imaging | 已下载 | `papers/narnhofer2024_posteriorvariancebased_error_quantification.md` |
| 14 | SIAM | 2024-04-02 | Provably Convergent Plug-and-Play Quasi-Newton Methods | 已下载 | `papers/tan2024_provably_convergent_plugandplay.md` |
| 15 | SIAM | 2026-09-10 | Plug-and-Play Image Restoration with Flow Matching: A Continuous Viewpoint | 已下载 | `papers/jia2026_plugandplay_image_restoration.md` |
| 16 | IPI | 2025-11-26 | Estimating and using information in inverse problems | 已下载 | `papers/bangerth2025_estimating_using_information.md` |
| 17 | IPI | 2025-08-29 | Neural Shrödinger bridge matching for pansharpening | 已下载 | `papers/cao2025_neural_shrödinger_bridge.md` |
| 18 | JMIV | 2026-08-01 | HOT-POT: Optimal Transport for Sparse Stereo Matching | 已下载 | `papers/clerc2026_hotpot_optimal_transport.md` |
| 19 | JMIV | 2024-06-03 | A Stochastic-Geometrical Framework for Object Pose Estimation Based on Mixture Models Avoiding  | 已下载 | `papers/hoegele2024_stochasticgeometrical_framework_object.md` |
| 20 | JMIV | 2024-03-15 | Product of Gaussian Mixture Diffusion Models | 已下载 | `papers/zach2024_product_gaussian_mixture.md` |
| 21 | INV | 2026-09-24 | Free probability via entropic optimal transport | 已下载 | `papers/arizmendi2026_free_probability_entropic.md` |
| 22 | INV | 2025-07-30 | Regularity of singular set in optimal transportation | 已下载 | `papers/chen2025_regularity_singular_set.md` |

## 说明

- 共检索入选 22 篇；15 篇取得全文并写完整精读笔记，7 篇仅取得摘要，写了摘要级笔记并在文首标注“仅摘要”。
- SGP（Symposium on Geometry Processing）在 OpenAlex 无稳定来源记录，按标题检索未命中，本轮未纳入。
- CLEO/OFC/ECOC 为 proceedings，OpenAlex 收录与期刊重叠，且多为器件/通信主题，本轮未单独纳入。
- Defense + Commercial Sensing、CITA 在 OpenAlex 无独立可检索来源，本轮未纳入。
- 未取到全文的条目没有编造方法细节；所有“摘要未说明”的位置都如实标注。
