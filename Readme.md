<h2> 
<a href="https://whu-usi3dv.github.io/FreeReg/" target="_blank">FreeReg: Image-to-Point Cloud Registration Leveraging Pretrained Diffusion Models and Monocular Depth Estimators</a>
</h2>

This is the official PyTorch implementation of the following publication:

> **FreeReg: Image-to-Point Cloud Registration Leveraging Pretrained Diffusion Models and Monocular Depth Estimators**<br/>
> [Haiping Wang](https://hpwang-whu.github.io/), [Yuan Liu](https://liuyuan-pal.github.io/), [Bing Wang](https://www.polyu.edu.hk/aae/people/academic-staff/dr-wang-bing/), [Yujing Sun](https://yujingsun.github.io/), [Zhen Dong](https://dongzhenwhu.github.io/index.html), [Wenping Wang](https://www.cs.hku.hk/people/academic-staff/wenping), [Bisheng Yang](https://3s.whu.edu.cn/info/1025/1415.htm)<br/>
> *ICLR 2024*<br/>
> [**Paper**](https://arxiv.org/abs/2310.03420) | [**Project-page**](https://whu-usi3dv.github.io/FreeReg/) | [**Video**](https://www.youtube.com/watch?v=N_M5Zsfo1U8)


## 🔭 Introduction
<p align="center">
<strong>TL;DR: FreeReg extracts cross-modality features from pretrained diffusion models and monocular depth estimators for accurate zero-shot image-to-point cloud registration.</strong>
</p>
<img src="utils/media/teaser.png" alt="Network" style="zoom:50%;">

<p align="justify">
<strong>Abstract:</strong> Matching cross-modality features between images and point clouds is a fundamental problem for image-to-point cloud registration. However, due to the modality difference between images and points, it is difficult to learn robust and discriminative cross-modality features by existing metric learning methods for feature matching. Instead of applying metric learning on cross-modality data, we propose to unify the modality between images and point clouds by pretrained large-scale models first, and then establish robust correspondence within the same modality. We show that the intermediate features, called diffusion features, extracted by depth-to-image diffusion models are semantically consistent between images and point clouds, which enables the building of coarse but robust cross-modality correspondences. We further extract geometric features on depth maps produced by the monocular depth estimator. By matching such geometric features, we significantly improve the accuracy of the coarse correspondences produced by diffusion features. Extensive experiments demonstrate that <strong>without any task-specific training</strong>, direct utilization of both features produces accurate image-to-point cloud registration. On three public indoor and outdoor benchmarks, the proposed method averagely achieves a 20.6 percent improvement in Inlier Ratio, a three-fold higher Inlier Number, and a 48.6 percent improvement in Registration Recall than existing state-of-the-arts.
</p>

## 🆕 News
- 2024-11-08: OpenSource [Free-FreeReg](https://github.com/WHU-USI3DV/FreeReg/tree/FFreeReg), an improved version of FreeReg-G, faster and easy-to-use!
- 2024-01-16: Accepted by ICLR 2024! 🎉🎉🎉
- 2023-10-06: Code, [[project page]](https://whu-usi3dv.github.io/FreeReg/), [[Youtube video]](https://www.youtube.com/watch?v=N_M5Zsfo1U8), and [[Preprint paper]](https://arxiv.org/abs/2310.03420) are aviliable! 🎉

## 💻 Requirements
The code has been tested on:
- Ubuntu 20.04
- CUDA 11.7
- Python 3.8.5
- Pytorch 1.12.1
- GeForce RTX 4090.

## 🔧 Installation
- First, create the conda environment:
  ```
  conda env create -f environment.yaml
  conda activate freereg
  ```
- Second, fetch the latest [MiDaS](https://github.com/isl-org/MiDaS) repo via torch hub for Zoe:
  ```
  import torch
  torch.hub.help("intel-isl/MiDaS", "DPT_BEiT_L_384", force_reload=True)  # Triggers fresh download of MiDaS repo
  ```
- Third, install [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) for FCGF:
  ```
  conda install openblas-devel -c anaconda
  git clone https://github.com/NVIDIA/MinkowskiEngine.git
  cd MinkowskiEngine
  python setup.py install --blas_include_dirs=${CONDA_PREFIX}/include --blas=openblas
  ```

## 🚅 Pretrained model

*********** NOTE [2024.11.08] ************

If you just want to use FreeReg to register your own data or have a try, we suggest to use [Free-FreeReg](https://github.com/WHU-USI3DV/FreeReg/tree/FFreeReg), which is much faster and easy-to-use.

If you are interested in the Diffusion Features and **Full Power** of FreeReg, Keep Going!

******************************************

FreeReg does not need any training but utilizes pretrained models of existing projects:

- Diffusion Feature related, download them and place them in ```tools/controlnet/models``` directory: 
  - Stable Diffusion v1.5 [[ckpt]](https://huggingface.co/runwayml/stable-diffusion-v1-5/blob/main/v1-5-pruned.ckpt);
  <!-- - ControlNet(SDv1.5) conditioning on depth images [[ckpt]](https://huggingface.co/lllyasviel/ControlNet-v1-1/blob/main/control_v11f1p_sd15_depth.pth); -->
  - ControlNet(SDv1.5) conditioning on depth images [[ckpt-ft]](https://drive.google.com/file/d/1YSYXHZtg4Mvdh_twOK_FIc8kao3sA3z2/view?usp=drive_link); **[23/11/23 Update: We fine-tune ControlNet with real RGB-D data for better performances.]**

- Depth Estimation related, download them and place them in ```tools/zoe/models``` directory:
  - Zoe-depth-n [[ckpt]](https://github.com/isl-org/ZoeDepth/releases/download/v1.0/ZoeD_M12_N.pt) for indoor datasets such as 3dmatch/scannet;
  - Zoe-depth-nk [[ckpt]](https://github.com/isl-org/ZoeDepth/releases/download/v1.0/ZoeD_M12_NK.pt) for outdoor datasets such as kitti;

- Geometric Feature related, download them and place them in ```tools/fcgf/models``` directory:
  - FCGF-indoor [[ckpt]](https://drive.google.com/file/d/1cLFlKC_novdwFbxk6dtLlqOUlmynV7jc/view?usp=sharing);
  - FCGF-outdoor [[ckpt]](https://drive.google.com/file/d/1D6mKqzGqg9seeU3s2QJ7MEgHJPKxNo8F/view?usp=sharing)；
  - Or download FCGF models from [[Baidu-Disk]](https://pan.baidu.com/s/16-6osDbN8EaWRgT1dvUiQg)(code:35h9).

## 🔦 Demo
You can try FreeReg with the following command:
```
python demo.py
```
Then, you should obtain a ```demo.png``` that looks like:

<img src="utils/media/demo.png" alt="demo" style="zoom:50%;">

## 💾 Dataset 
The datasets are accessible in [[Baidu-Disk]](https://pan.baidu.com/s/16-6osDbN8EaWRgT1dvUiQg)(code:35h9) and Google Cloud:

- [[3DMatch]](https://drive.google.com/file/d/1tSTlYFou6UEKR_UJa0Qm0Dy6foW4ubIs/view?usp=sharing);
- [[ScanNet]](https://drive.google.com/file/d/1wSoPzuAIZ3DFU1Gk2wcREXQG3jd9PW7s/view?usp=sharing);
- [[Kitti-DC]](https://drive.google.com/file/d/1c1TcUV2fMmXKK_vyZstVLD9J4-pCVCRu/view?usp=sharing).

Please place the data to ```./data```.

## ✏️ Test
To eval FreeReg on three benchmarks, you can use the following commands:
```
python run.py --dataset 3dmatch --type dg
python run.py --dataset scannet --type dg
python run.py --dataset kitti --type dg
```
you can replace ```--type dg``` that uses fused features and Kabsch solver with ```--type d``` for only using diffusion features and pnp solver or ```--type g``` for only using geometric features and Kabsch solver.

## 💡 Citation
If you find this repo helpful, please give us a 😍 star 😍.
Please consider citing FreeReg if this program benefits your project
```
@article{wang2023freereg,
  title={FreeReg: Image-to-Point Cloud Registration Leveraging Pretrained Diffusion Models and Monocular Depth Estimators},
  author={Haiping Wang and Yuan Liu and Bing Wang and Yujing Sun and Zhen Dong and Wenping Wang and Bisheng Yang},
  journal={arXiv preprint arXiv:2310.03420},
  year={2023}
}
```

## 🔗 Related Projects
We sincerely thank the excellent projects:
- [ControlNet](https://github.com/lllyasviel/ControlNet) for Diffusion Feature extraction;
- [Zoe-Depth](https://github.com/isl-org/ZoeDepth) for metric depth estimation on rgb images;
- [FCGF](https://github.com/chrischoy/FCGF) for Geometric Feature extraction;
- [IDC-DC](https://github.com/kujason/ip_basic) for depth completion.

# 一些想法

1. 即然3D-3D可以做尺度一致性剪枝，那么Roma的2D-2D关系，是否也能做某种剪枝？并且剪枝的方式不一定就只局限于图像领域，甚至可以用扩散模型剪枝？
2. 当前改动主要集中在特征匹配后的手工规则优化，后续考虑哪种特征可以被采纳、如何做特征融合与匹配。
3. 参考 FSI2P: A Hierarchical Focus–Sweep Registration Network with Dynamically Allocated Depth，它的核心思路是仿照人眼做配准的思路。那我们是不是可以把这个过程，用前馈式配准的方式来实现？

我先提出我的意见：
1、我们在手工配准时，也根本不需要深度。我举个例子，不代表所有：假设图像中有两个垃圾桶并排，它们左右两侧是墙壁，我就会考虑也在点云中找到这两个垃圾桶，然后把垃圾桶的各个顶点与图像中的垃圾桶的各个顶点一一对应，这几个关键的对应关系，就足以确定位姿了，哪怕垃圾桶本身像素/点云不完整，只要能找到几个顶点对应也足够。
2、旋转点云，更多的时候是为了试图找到一个合适的角度，让他看起来像图像平面。
3、我认为还是要先做好实例/语意分割，否则怎么方便定位到共同元素？人眼也是识别出一个个实例之后，才去另一个模态中找对应的。
4、/home/data/return/paper_exam/UniCorrn/research/curated_eval/metadata/matchable_20261021 是我针对 7scenes 做的人工筛查，筛选出来的 pair 都是做到人工配准的。相反的是，/home/data/return/paper_exam/datasets/7Scenes/metadata 里还包含无法配准的 pair。如果有需要，你可以从中选出一些可配准的、不可配准的 pair 来做测试。

请你继续评估/修订研究方案。

---

可以做 D0。另外我继续提出我的意见：
1、每一步之后的结果，最好都能可视化出来。比如图像、点云中展示实例分割结果；图像、点云上标识出哪些顶点作为候选；“实例匹配 + 布局图”做完后把哪些实例是对应的可视化出来。
2、实例发现这一步，区域生长来剔除平面，能否考虑把平面相交的点留下来，这样比如相交的3面墙就会留下一个点+3条线，就算是一个关键元素了。
3、我提供几个例子，都比较难，因为点云很稀疏（甚至到了可以考虑通过一些什么方法，比如扩散模型，来尝试补充点云），你可以在这几个pair上尝试一下：
- datasets/sun3d_gen/data/mit_76_studyroom/color_295.png + datasets/sun3d_gen/data/mit_76_studyroom/cloud_305.npy。两个垃圾桶。
- datasets/sun3d_gen/data/hotel_umd/color_435.png + datasets/sun3d_gen/data/hotel_umd/cloud_472.npy。毛巾、灯管、天花板和背景墙的交点。
- datasets/sun3d_gen/data/brown_cogsci_1/color_264.png + datasets/sun3d_gen/data/brown_cogsci_1/cloud_265.npy。四个不完整椅背。
- datasets/sun3d_gen/data/brown_cs_2/color_395.png + datasets/sun3d_gen/data/brown_cs_2/cloud_396.npy。桌角 + 显示器 + 椅背 + 墙角。
- datasets/sun3d_gen/data/hotel_umd/color_409.png + datasets/sun3d_gen/data/hotel_umd/cloud_410.npy。不同深度、角度的墙面与地面形成了多个交点。
- datasets/scannet_gen/data/scene0457_01/color_023.png + datasets/scannet_gen/data/scene0457_01/cloud_025.npy。床角 + 三面墙与地面的两个交点。（这个组合保持怀疑，因为只有3个点，我不确定是否真的能用pnp解出来）
- datasets/scannet_gen/data/scene0457_01/color_022.png + datasets/scannet_gen/data/scene0457_01/cloud_023.npy。柜子和墙的交点、线段；墙和地面的交点。

请你继续评估/修订研究方案。

---

我继续提出我的意见：
1、这个 primitives 图我看不懂，你应该把每一步的可视化拆开了，而不是叠加到一起。每个pair你建一个子目录存放不就好了。
2、这个垃圾桶专图，右侧的垃圾桶，mask 看上去没有覆盖到上方的黑色塑料袋。
3、idea-stage/pilots/primitives_filtered/mit76_ivr_steps.png 也没看懂，你做图的时候，最好不要把点云覆盖到图像上，不然我看不出对应关系。
4、SAM 在 /home/data/return/paper_exam/FreeReg/research/sam3，我刚放到这的，你看看合适吗，不合适再跟我说。
5、3D 分割你需要什么模型，先告诉我仓库地址和权重，等我下载好再试。

请你继续评估/修订研究方案。

---

我继续提出我的意见：
1、有些场景的锚点还是不太够，比如 FreeReg/idea-stage/pilots/viz_steps/scannet_gen_scene0457_01_color_022/05_image_vertices.png 这个图里，3个点居然都在床单上，而实际上更关键的点在柜子与地面、墙面的交点上，以及右侧两面夹角为钝角的墙面与地面的交点上。
2、FreeReg/idea-stage/pilots/viz_steps/scannet_gen_scene0457_01_color_022/04_cloud_instances.png 点云实例这个步骤的图，还是展示多个视角吧，毕竟不是 ipynb，只有一个视角不好看。

请你继续评估/修订研究方案。

---

可以做 A。我继续提出我的意见：
1、Mask3D 和 val 权重我已经拉取到 /home/data/return/paper_exam/Mask3D 了。当然我认为使用一个像 SAM3 这样能提供 prompt 的模型会更好。
2、当前搜索关键点，靠 SAM3 按照固定词表（如 trash can / door / wall / floor / cabinet / bed）进行分割。这个效果如何？是否可以考虑使用 LLM 来生成实例词表？

请你继续评估/修订研究方案。

---

我继续提出我的意见：
1、点云大多数都是稀疏的、不完整的，所以我们在做点云的实例分割时，才会出现这么多的问题，我非常建议你考虑使用一些什么方法，比如扩散模型，来尝试补充点云。
2、即然当前用实例分割模型定位实例，然后寻找关键点的方法不太有效。是否可以考虑使用 Transformer 来定位关键点？我们需要参考像 VGGT 那样的思路，针对图像、点云来回观察的这个过程，设计不同的 Attention，来关注不同的特征，从而找到更准确的关键点，替代原本“实例->实例匹配布局图”的这个过程。

请你继续评估/修订研究方案。

---

我继续提出我的意见：
1、我没让你就非要用 VGGT 交替注意力，我只是举个例子说 transformer 可能这么设计。而且你这个 IVR-R 也根本没有设计出用在灰度图和rgb上的网络结构，我没看到任何关于 attention 的内容。
2、人眼匹配时，首先在图像中搜索可以用来参考的关键内容，比如实例的边界、关键点等，然后根据这些关键内容，才去点云中定位出对应的关键元素。这里面有一个隐含的过程，就是我们本身能对 rgb 图像产生空间感（比如单目深度），知道关键内容在 rgb 内的空间关系，才能肯定在点云中找到的关键元素具体是对应rgb的哪个关键元素。
3、gsf、ivr 都不是完全失败，各自有合理的地方，只是我们还没想到如何把人工定位的各个关键步骤用机器认识的数据、结构、特征表达出来。

请你继续在网络中调研，继续评估/修订研究方案。


---

可以做E4，但是我要继续提出我的意见：
1、zoe 可以换成 depthanythingv3（/home/data/return/paper_exam/FreeReg/research/da3），会可靠一点，但不是银弹。
2、我也没说过一定要让 attention 找点，我说的是关键元素，拐点、夹角、线段等等都算。
3、只根据重力轴提供候选位姿是不是太局限了，我们人工匹配时，用的是全自由旋转、缩放的观察方式。而且 mit_76 我认为就不应该存在对称这个问题，两个垃圾桶明显在地板、墙面上遮挡的面积不一样。

请你继续在网络中调研，继续评估/修订研究方案。

---

我要继续提出我的意见：
1、点/线失败，那如果做边缘提取呢？在图像和点云中都做边缘提取应该都很好做吧，你调研一下这方面工作。提取出边缘后，还要知道某个边缘，具体属于哪些实例，还要知道边缘之间的空间、几何关系。图像做个单目深度估计，也可以帮助模型获取这些关系。
2、如果把匹配这个工作用其他模型做，那我们的人工匹配思路就没意义了，我们要做的就是想办法把这个思路做出来。而且重点不是不能用，而是你用这个匹配器的意义是什么，你没有用它的动机。

请你继续在网络中调研，继续评估/修订研究方案。

---

我要继续提出我的意见：
1、边缘提取有问题，比如 mit 这一对，图像边缘提取的时候，把门上的磨砂玻璃那块也提取出来了，但是这个门整体应当当作一个整体实例做边缘提取。所以图像做边缘提取的时候，要在实例分割基础上。而点云中整个门就是一个平面，因此可以直接做边缘提取。
2、还有这个点云边缘提取，根本不对啊，为什么会出现分布在一个平面上的点？点云边缘提取的时候，不要去关注哪些发散到空间中的边缘点，要关注表面有连接的部分。

你需要继续调整边缘提取，甚至考虑搜索有没有人做了这种模型可以直接用，继续评估/修订研究方案。

【已搜索到模型：EdgeFormer、SuperLine3D】

---

我要继续提出我的意见：
1、你可以写一个网页，就处理 mit_76 这一对，给我一个画边缘的功能，我在网页上画出点+边缘，然后你再看看能否理解。
2、我当前看 FreeReg/idea-stage/pilots/e5v2/notebooks/pair_00.ipynb 的点云边缘提取结果，还是太多杂点了。还有就是图像边缘提取，垃圾桶的上方只提取出了靠墙那一侧的边缘，但实际上垃圾桶的上表面应该是个矩形吧，少了靠墙那一侧的对侧那条边。

你需要继续调整边缘提取，继续评估/修订研究方案。

---
我要继续提出我的意见：
1、我已经画好了边缘，但是你这个点云不能旋转，注意不要认错位置了。json 也已经放到 pilots 目录下了。
2、我认为 yaw、pitch 不好，能否用 orbital rotation 来旋转？
3、如果mask只能切实例，分不出垃圾桶顶部矩形，你可以尝试“区域生长后按法向聚类，拟合二次曲面，再取曲面边界；”；或者我下载了 EdgeFormer 但是没有开源（论文在FreeReg/research-wiki/pdf-library/EdgeFormer- Local Patch-based Edge Detection  Transformer on Point Clouds.pdf）；另外就是 EDTER 也是一个边缘检测模型，代码在/home/data/return/paper_exam/EDTER，如果你需要权重再跟我说。这些内容都可以参考。

你需要继续调整边缘提取，继续评估/修订研究方案。

---

我要继续提出我的意见：
1、我们要做的边缘提取更偏向于结构性边缘提取，目的不是为了描绘出实例结构，更像是为了锚定这个空间位置。
2、FreeReg/idea-stage/pilots/e5v3/notebooks/pair_00.ipynb 为什么图像的边缘检测，又只剩两个垃圾桶的边缘了？其他墙面的呢？
3、也许不能只靠几何关系，尝试再借助一些模型提取的特征，我认为 freereg 提取 controlnet 中间特征的操作，就非常好。我们能否也尝试不使用模型输出结果，而是使用中间过程。我想到一个就是 matchanything，他是否也有中间特征可以给我们使用？
4、不要想着做什么诊断类型的论文，用心思考如何做好我们这个前馈式配准。
5、FreeReg/idea-stage/pilots/annotate_mit76_orbit.html 点击到点云就卡住了。
6、更新系统提示词，详细内容在 FreeReg/AGENTS.md。

你需要继续调整边缘提取，继续评估/修订研究方案。

---

我要继续提出我的意见：
1、我不是要你更新 AGENTS.md，而是要你使用新的 AGENTS.md 里的人设来作为提示词。
2、我看了 FreeReg/idea-stage/pilots/e5v4/notebooks/pair_00.ipynb，现在点云侧的边缘提取做的不错。图像侧也基本也可以提取出来了，就差哪个黑色塑料袋套住的垃圾桶，它的顶部矩形还是没有提取出来，当然这个问题是否严重还需要你做实验判断一下。
3、MatchAnything 的中间特征实验，当前结论是互注意力之后的特征较为有效，能否尝试综合考虑几种特征？让特征之间互相帮助。或者说它们能参与不同的位置。另外你可以直接做第 2 道门的 2×2 消融（原生输出 vs 中间特征、有/无结构限制）。

你需要继续调整边缘提取，继续评估/修订研究方案。

---

我要继续提出我的意见：
1、那就先不管这个图像侧这个顶面边界。但是图像侧还有个问题，它把那个墙面的黑色踢脚线区域，和上方的白色墙面也画出了一条边缘，这个问题是否严重也需要你做实验判断一下。
2、拼接肯定是不对的。至于为什么 freereg 的扩散中间特征能直接拼接还得调研，不能直接照搬。我也建议做角色分工。

你继续完成“ 2×2 ” 实验，然后继续评估/修订研究方案。

---

我要继续提出我的意见：
1、我看了 FreeReg/idea-stage/pilots/e5v4/notebooks/pair_00.ipynb，图像边缘（DA3 lift）这里，相机视角是朝向右边墙角的，右边垃圾桶的顶部还是很关键的，不能忽略。当前完整的缺失了右边垃圾桶的顶部的左下角边缘（就是垃圾桶口这个位置，没有画出来对应的矩形）。这个部分点云侧是提取出来的，也许本来能对上的，结果在图像中找不到，就失败了。还是要想想这是为什么会忽略掉这个顶角，只是因为垃圾袋的问题吗，但是图像中的这个部分也是棱角分明啊。
2、FreeReg/idea-stage/pilots/e5v4/notebooks/pair_02.ipynb 的点云侧边缘提取效果非常差，出现了很多点分布在墙面上，这是为什么？图像侧的投影到点云后，也是出现了桌面上的一堆乱分布的点。我不明白为什么做的是边缘提取，结果会在平面上出现一堆杂乱的点。
3、FreeReg/idea-stage/pilots/e5v4/notebooks/pair_03.ipynb也是一样的问题，平面上一堆杂乱的点被算作了边缘。
4、FreeReg/idea-stage/pilots/e5v4/notebooks/pair_05/06.ipynb 有三个问题，一是居然把 rgb 图像周围的黑边当做了边缘。二是图像侧的投影到点云后，，在床单与地面之间那块看不见的地方，居然被投影出了一堆点。三是同样的很多杂乱的点分布在墙面上。
5、我发现你对结构性边缘还是理解的不到位，拿FreeReg/idea-stage/pilots/e5v4/notebooks/pair_05.ipynb这个例子来说，两扇门的边缘你提取出来我都能容忍，为什么墙上一块蓝色的区域和一条粉色的区域都能被提取出来，这个东西你分割出来有什么用，在点云中能看出区别吗，在点云中就是一面墙。

你需要继续调整边缘提取，单单补充规则是不够的，必须要在某个确定的框架下做，我希望能找到这种结构性边缘的共性，我最容易想到的一点就是，当面对点云、图像时，拿出一条条直线去匹配各个平面边缘，这样多条直线就会有交点，这些有交点的直线就是结构性边缘。我的意思不是只保留平面与平面的交线，是尝试用一根根线段，放到实例上。一个相似的东西是 3D 视觉定位，它是用了一个六面体框住目标物体，但我们是尝试用线段尽可能拟合实例边缘。

要注意的是，除了上面这些问题外，当前的边缘提取已经做的不错了，可以在此基础上进行优化。继续评估/修订研究方案。

---

我要继续提出我的意见：
1、本次调整你添加了很多固定数值的规则，但是要考虑到我们的场景纵深不一致，而且有室内室外之分，后续要分析哪些能通用、哪些要区分，然后优化这部分内容。
2、我已经说过了，上一版的边缘提取已经做的不错了，在那个基础上进行优化，你现在 FreeReg/idea-stage/pilots/e5v5/notebooks/pair_00.ipynb 这个垃圾桶也做不好，墙角也做不好。其他的也都不如上一版做得好。
3、其实我还是认为你没有理解我所说的这个线段尝试匹配的含义，你可以说出几种你理解的方案，我看看有什么问题。或者说你这个“几何验证过的线段加交点”框架，是要作为基础，还是说要用来补充。

继续评估/修订研究方案，多评审、多讨论。

---

我要继续提出我的意见：
1、这个深度 bug 是代码实现错误吗？修复之后效果有变好吗？如果没有，那不就意味着原来的代码也是合理的吗？也许这样利用深度、灰度反而能起到意想不到的效果呢？
2、我不太看得懂当前 ipynb。首先是这个 crease、junction 是什么意思？拿FreeReg/idea-stage/pilots/e10_sparse_notebooks/pair_02.ipynb来说，我看到有大量的点分布在墙面上。接下里就是对应关系图。gt 是啥意思？red=LoFTR、cyan=RoMa 又是啥意思？还有 rotx5、roty5、t0_0.1。还有这个 edge-anchor，为什么FreeReg/idea-stage/pilots/e10_sparse_notebooks/pair_02.ipynb是一大片蓝色的点，这代表什么意思？
3、关于“用点云与 DA3 的平面/法向（而不是点对应）约束平移”和“多候选的深度一致性做尺度自校准”，你先调研，不要开始试验。

继续评估/修订研究方案，多评审、多讨论。

---

允许下一步只做那四个最小诊断（A1/A2/A3/B1），跑之前先把 ZIL 式归一化和 H 的秩检查加进去。

但是我要继续提出我的意见：
1、我理解 crease 了，所以你希望如何解决这个问题，还是说这个问题并不严重？按道理说平面上怎么会出现大量的法向量噪声？
2、候选位姿使用 gt/rotx5/roty5/t0_0.1 有什么意义吗？你只在这几个接近真值的条件下实验，却不尝试使用其他的位姿条件，能发现的问题一定只局限在一个狭小的范围内。

继续评估/修订研究方案，多评审、多讨论。

---

我要继续提出我的意见：
1、可以用元素 3D 矩形模型预测四角，修复该角。尝试解决你说的 3D 表面归属问题。
2、我更建议调研一下，有没有处理相关问题的文献，物体遮挡，恢复原本物体大致形状的工作。

继续评估/修订研究方案，多评审、多讨论。

---


我要继续提出我的意见：
1、FreeReg/idea-stage/pilots/e14_elements_notebooks/mit76_e14.ipynb的“可见性门控”这一步，我看那个 RW cond=0.7 的 4 个绿点，似乎和右垃圾桶的底部位置对不上啊。
2、元素的定义扩展我认为是不能到”门框/窗/整墙“的，图像中它们就是一个平面，或者是因为透明、外部的光线，导致这一块地方的点云缺失。
3、这个正视面元素怎么理解？你为何认为需要这个元素？
4、角点深度你是要用来干什么呢？角点不可能单独起作用，一定是配合线段等等其他信息，组成结构性元素之后，一起发挥作用。

继续评估/修订研究方案，多评审、多讨论，评审专家会非常保守，经常提出“降级、简化、错误”之类的提案，你要做的是提出质疑，而不是全盘接受或直接放弃。

---

1、我还是之前的想法，地面、墙、天花板在点云中都是平面，所以图像中如果能把这几个平面的交线，也作为结构边缘提取的一种，也是能为结构性关键元素做贡献的。如果你有证据证明，这个元素无用，才能放弃。而且你在 mit76 这个 pair 中，是无法验证这一点的，因为图像、点云重叠区域，没有同时包含左右两侧的墙角。
2、在说回FreeReg/idea-stage/pilots/e14_elements_notebooks/e32_pipeline.ipynb，我看了当前图像侧的结构边缘，你既然能把顶部、底部内的点连接起来，为什么不能把顶部和底部间的点连接起来？

继续评估/修订研究方案，多评审、多讨论，评审专家会非常保守，经常提出“降级、简化、错误”之类的提案，你要做的是提出质疑，而不是全盘接受或直接放弃。

---

1、我们当前的工作，已经证明了如果能定位到关键结构性元素，就能构建跨模态粗对应，并且解出的位姿已经比较好了。正如报告中所说，要再进一步，需要”整条墙-地交线”这类不被遮挡偏置且跨度大的结构对应，而不是单个角点（墙角像点在画面边缘（2,370），加进去反而没改善）。
2、下一步可以先补双向无标注元素检测。

继续评估/修订研究方案，多评审、多讨论，评审专家会非常保守，经常提出“降级、简化、错误”之类的提案，你要做的是提出质疑，而不是全盘接受或直接放弃。

---

1、为什么FreeReg/idea-stage/pilots/e14_elements_notebooks/e50_detect.ipynb图像边缘检测，画的边缘，没有一个对的上图像中的物体？
2、点云侧也有一个检测到墙面的小矩形，这也有问题。
3、现在重要的不是研究做什么因果对照，而是在没有标注、GT的情况下，关键结构性边缘根本就没做好

---

1、右侧垃圾桶的塑料袋是黑色的，你说是白色，这个问题非常严重。你必须找到问题所在，没准这就是成功的关键。
2、你不能只靠深度驱动啊，左边的垃圾桶盖识别出的都不是一个矩形。而且当前为什么只有垃圾桶盖上有识别出边缘结构，其他位置呢？墙面、地面、天花板、物体竖直侧面也就是你说的跨高度结构。

---

1、RGB刚体分割，也就是你做的竖直侧棱，与真值稍微有点偏差，可以继续优化。
2、“3 匹配” 这一步，图像元素#0，不是一个规范的矩形，甚至不是一个斜矩形，这里没做好。

继续评估/修订研究方案，多评审、多讨论，评审专家会非常保守，经常提出“降级、简化、错误”之类的提案，你要做的是提出质疑，而不是全盘接受或直接放弃。

---

1、“对边长度比 > 1.30 或角点离掩码 > 12 px ” 这种设置我认为不合理，能保证其他场景也有用吗？
2、可以，你尝试利用line-PnP。
3、我之前就说过，这个边缘提取，不是单方面的选择就能做到的，选择出来的东西，要能做到互相帮助。比如矩形歪了，看到其他矩形是规整的，那么就要多考虑一种矫正的情况，而不是靠设置什么阈值就判定做什么处理。我想说的其实就是，你做了这么多关键结构边缘的提取实验，但是都是在单打独斗，我认为提取出来的多种元素，可以尝试做出不同的组合。
4、我举个例子，比如我发现图像、点云的法向图，可以用来提取边缘；图像、点云的深度图，可以用来提取边缘；图像、点云的什么什么特征图等等，也可以用来提取边缘。都提取出来之后，要做的不是择一，而是想办法取其精华，组合起来构建鲁棒的关键结构边缘。

继续评估/修订研究方案，多评审、多讨论，

---

接着会话 0cd7567e-6c1b-4167-9108-eece47288141 的工作，先完成路线 A（最高优先）：多通道边证据 + 分类型融合
- 边要分类型：刚性折棱 / 遮挡剪影 / 颜色边界，三类的跨模态成立条件不同（评审给的对照表）；
- 先测三件事：逐边有符号误差、通道误差相关性 ρ、单通道失败而另一通道正确的比例；
- 融合的统计预测：两个等方差无偏估计的 RMS 比 = √((1+ρ)/2)——独立时 −29.3%，ρ=0.9 只 −2.5%；
- 比较融合与单通道时固定误检预算（否则"全图设成边"就赢）。

另外，你检索的几篇文献，我移动到FreeReg/research-wiki/papers了。FreeReg/idea-stage/PLANE_DEPTH_SCALE_PLAN.md也移动了。

完成实验验证后，继续评估/修订研究方案，多评审、多讨论。


---

我提出几个我的意见：
1、我没看到经过法向图的边缘提取结果。这个工作之前做过的，你为什么不参考之后继续改进？
2、DA3 25px 平面边界分数，这个结果非常符合我对关键结构性边缘的理解，就是我想要的关键结构性边缘。
3、除了利用深度图、法向图，还可以利用扩散特征图来提取关键结构性边缘。
4、画图像、点云对应关系时，点云没有投影到深度相机平面，请重新修改ipynb。
5、我建议先尝试能否在点云侧也做到类似“DA3 25px 平面边界”的效果，然后接上之前的对应、匹配工作，看看配准效果，再决定下一步要不要做融合或者换其他方法。

完成实验验证后，继续评估/修订研究方案，多评审、多讨论。

---

本次主要是写文档、重新做实验、重新可视化。

1、当前每个部分，你需要记录一份档案，说明该部分当前做的实验效果，给一个排序，方便后续实验挑选。比如匹配部分，记录了好几个实验，其中最好的是 E14 的实验，剩下的依次排序。
2、当前我们的处理流程，应该是分为：
- 图像、点云都去生成深度（灰度）图、法向图、特征图等等（点云要在自己的图像平面去做，不能用GT位姿转换）；
- 在这些图中提取关键结构性边缘；点云除了在自身图像平面提取，还要在 3D 空间提取。
- 利用“筛选/融合/剪枝/平均/多候选/...”等等方法，跨模态匹配关键元素（点、边、角等等）；
- 求解粗位姿；
- 精化位姿；
如果流程有写错的地方你要提醒我
3、你重启一下FreeReg/idea-stage/pilots/e56_pipeline.ipynb，有些地方的图没渲染出来。我在AGENTS。md里说的很清楚，“ipynb 绘制点云时，使用 `import plotly.graph_objects as go`。画对应关系时，左边是图像（rgb相机平面）、右边是点云（要投影到深度相机平面），然后用不同颜色的线连接像素、点。”

继续评估/修订研究方案，多评审、多讨论。


---

1、RGB 最终形成的骨架有点太粗，其实没必要强行把看不到的那一面、那一竖提取出来，你强行做的结果，在我观察下来，就是边缘不够清晰，形成了很多局部的小片。
2、与 RGB 相反的是，点云这一侧才应该把在深度相机平面看不到的面、线，尝试提取出来，因为点云本身是可以旋转的，这也是我们一开始“旋转点云用来确定关键结构对应到哪些像素”的核心思想。当前做的提取也还行，但是能用于与图像对应的结构少了点，我认为还是没有通过旋转点云进行观察的问题。因为我们主要是不断旋转点云，观察局部点云中的点线面，来判断一个局部点云大概长什么样，然后尝试与图像中的某个关键结构对应上。
3、不要在面片上做对应的尝试了，面只能帮助理解点云的结构，起到一部分定位关键结构的作用。
4、还是要把关键结构定位出来，否则你算出来的粗位姿，平移这一项会非常差。FreeReg/idea-stage/pilots/pipeline_flow.ipynb 的匹配这一步，关键结构就选错了，你选到了接近于边的一个中点，但我们实际要找出的，是桶的八个角点（注意图像中最多看到4～7个），这也是因为点云关键边缘结构没有做好的问题，点云侧没有提取出关键的几个角点，我认为是没有做好旋转、观察这一步。旋转观察这一步是需要不断优化、迭代的，所以我之前说想使用注意力，不止注意深度、法向变化，还要注意平面如果延伸，是否可能与其他平面交汇，交汇处是否有可能形成新的边缘结构。

请你继续调研，评估/修订研究方案，多评审、多讨论。

实验完成后重新绘制 FreeReg/idea-stage/pilots/pipeline_flow.ipynb。

---

1、首先是图像侧的角点你没有展示出来。要把“关键结构到角点”这个过程可视化出来。另外你不要单独使用关键结构，检测出来的角点，最好能经过其他的关键结构验证。
2、角点对应只是一部分，有些你不确定的地方，只能对应上质心。或者尝试在同一个局部小区域，检测多个角点候选，至于你要取平均还是多候选，你可以实验看看哪种更有优化潜力。
3、另外就是平移，按道理说如果角点对应得上，平移不会那么差，我怀疑是全局尺度的问题，比如归一化什么的，你再调研一下。然后就是你说的底角瓶颈、竖直约束，如果角点都没做好，那么偏差很大的数值约束就没有意义，连接的竖线就是会偏差很大。因此我认为，要先做好关键结构跨模态匹配，得到粗位姿后，才考虑使用其他关键结构部分做精细优化。举个例子：具体到mit76这个场景，就是先匹配好几个角点，得到粗位姿，然后再利用其他的边、面、点线面组合，来做精位姿优化。

请你继续调研，评估/修订研究方案，多评审、多讨论。

实验完成后重新绘制 FreeReg/idea-stage/pilots/pipeline_flow.ipynb。

---

1、FreeReg/idea-stage/pilots/pipeline_flow.ipynb 的 new: label-boundary 这个图，从 25 px 骨架化，这里有点问题。原本 25px 还画出了左桶桶盖的左右短边大致位置，但是骨架化后没有了，这里要实验一下是什么原因。
2、这个 detected patches 有什么用吗，我看不出来。如果没有必要就删除这个操作吧。它对桶的面识别的还可以，但是其他地方就很杂乱了。
3、cleaned label-boundary edges 就是第 1 个问题，骨架化后，桶盖的左右两边没了，然后也不确定是不是这个原因导致的桶盖上一个角点都没检测出来。而第二张图 detected corners，四个角点居然都挤到了桶顶边缘左侧，这里也是桶顶的右边边缘没有检测出来。
4、然后还是点云8角点检测，问题比较明显，左桶的几个角点，检测到了墙面、地面上。
5、匹配这一环节，角点匹配的对应图你也没给我画出来，还是之前的边中心对应。
6、除非你确定 E66 能帮助解决上面这些问题，否则先把前面这些问题解决完之后，再去做 E66。

请你继续调研，评估/修订研究方案，多评审、多讨论。

实验完成后重新绘制 FreeReg/idea-stage/pilots/pipeline_flow.ipynb。

---

1、可以，先做边界定义诊断（把图像角点压到 ≤5 px）与 2D/3D 互换归因，再按评审主线改成质心粗位姿 + 不确定度加权角点精化；底角做“仅顶角 / 固定 0.9 / 几何估计”三组对照。
2、如果25px 骨架化到 1px太乱，可以试试 5px。
3、image: lid-plane region -> rim rectangle 这里，没有都挤在桶顶边缘左侧了，但是定位的角点完全偏了，四个角点构成的矩形根本没有靠近桶顶。
4、咱们当前解出的粗位姿，我看了一下它在图像平面的覆盖情况，感觉还可以。因此精位姿优化阶段，其实要解决的平移问题，我想的是能否考虑在精位姿优化阶段，借鉴其他论文的“全局尺度归一化 + 局部patch精匹配”的方法，来缓解平移问题。

请你继续调研，评估/修订研究方案，多评审、多讨论。

实验完成后重新绘制 FreeReg/idea-stage/pilots/pipeline_flow_1.ipynb。

---

1、把 ipynb 从 git 中移除，不允许添加 ipynb 类型的文件
2、标注角点我从来没有说过是真值，只是用来观察提取出的角点大概在什么位置。
3、25px 法向图的优点是能把各个面尽量展示出来，缺点是把看不到的侧面也展示出来了，就像 mit76 这个 rgb，桶的背面、右侧是看不到的，但是法向图给右侧渲染出来了，或者说不是右侧，而是提示这里有法向突变。能否想办法优化这个缺点，它确实影响了关键结构边缘的提取。
4、还有依旧是结构边这个部分（结构边：旧骨架vs新标签边界），明明法向图哪里都这么明显的边界了，我不明白左桶顶盖这块边缘为什么还是断断续续的。
5、下一步（按评审优先级）：① 沿边法向的带符号残差，确认语义偏置；② 用 GT 投影 ann3D 对照 ann2D，定量语义错位；③ 精位姿 3×2×2 消融（先冻结 s）；④ 底角几何估计。E66 待这些完成后再做。

请你继续调研，评估/修订研究方案，多评审、多讨论。

实验完成后重新绘制 FreeReg/idea-stage/pilots/pipeline_flow_2.ipynb。

---

1、可能是我理解有误，法向图不是把右侧渲染出来，而是靠近右侧的那一小片区域，由于法向变化，渲染出了别的颜色。
2、下一步：
1. 定向 NMS 做对：silhouette 用深度梯度、crease 用法向变化张量主方向，方向场先平滑，再做滞后连接；
2. 13px 无门控 + 25px 门控法向并行；
3. 3×2×2 精位姿消融（patch 32/48/64 × ZNCC/ICP × 均匀/逆不确定度，先冻结 s）；
4. 底角几何估计（两侧面 ∩ 顶/地面）；
5. E66 等这四项完成后再做。

请你继续调研，评估/修订研究方案，多评审、多讨论。

实验完成后重新绘制 FreeReg/idea-stage/pilots/pipeline_flow_3.ipynb。

---

1、虽然没达到 0.10cm，但是我认为效果已经很好了。这个最佳链路处理流程要重点留档标记。
2、可以继续研究新约束，做E66 的物体尺寸/角点几何：顶/底截面拟合、OBB 尺寸、角点协方差。

实验完成后重新绘制 FreeReg/idea-stage/pilots/pipeline_flow_4.ipynb。

---
会话 cd352e31-c5d9-4ae8-b620-ab4780f5f861 做了一部分实验，但是大量使用了真值和标注，需要推倒重来：

1、我才知道粗位姿阶段居然是用了真值和标注，这是不能接受的，整个流程都不允许使用真值和标注，后续实验不允许再计算什么 oracle 上界。
2、重新核查以前做的所有实验，思考在做完关键结构边缘提取后，到底如何做粗位姿估计、精位姿优化。

请你继续调研，评估/修订研究方案，多评审、多讨论。

---

1、必须要研究关键结构边缘，这是整个流程的基础，你为了偷懒，一直想着修改之前 RoMa 比较好的那个基线，但是又说不出改动的意义在哪，只是一味的修复、优化、刷点。
2、看一下这篇One-Shot Refiner: Boosting Feed-forwardNovel View Synthesis via One-Step Diffusion。把两个不同位姿的 rgb 图，转换到同一位姿。
3、把处理流程可视化出来，不要每次只是你自己在那看一堆数据。

请你继续调研，评估/修订研究方案，多评审、多讨论。

---

1、允许下载 NVS 权重。
2、我在你画的 jpg 里没有看到关键结构边缘的提取结果。
3、可视化要用 ipynb。

继续调研，评估/修订研究方案，多评审、多讨论。

---

1、One-Shot Refiner 不是前馈式的吗？还需要训练？我也只是让你学习一下他的思想。
2、之前的研究都废了吗？就是FreeReg/idea-stage/pilots/e14_elements_notebooks这些工作，它们只是从粗位姿这里做的不对，前面的关键结构边缘提取做的还可以啊，为什么完全放弃了？

请你继续调研，评估/修订研究方案，多评审、多讨论。

---

1、我不是要只用“结构边”来做粗位姿选择啊，当我们提取出了关键结构边缘，就要用整体的、系统的信息，来做跨模态对应，我不知道你能否理解。如何提取、如何对应，就是我们要研究的东西。
2、你现在做的 A、B、C、D、E 我都不知道完整的推理流程是什么，写个文档给我看看。
3、GT-free 这也有必要说吗？做前馈式配准你能用 GT？

先回答我的问题，不要进行实验

---

1、是的，先把两侧的结构表示提取出来，再做结构元素之间的跨模态对应，由对应关系（整体、联合地）解位姿。这个思路后续我们要写论文，能非常自然的写出来，而不是像你这样在 freereg 上一通乱改，即没有机制，又没有故事。
2、你可以先调研先定义两侧的结构元素表示（尽量从交叉学科的角度入手，你在计算机视觉领域很难找到），当然我认为比较难找到，因为这个思路没有人做过。
3、FreeReg/idea-stage/IDEA_REPORT_20261206_ivr.md 相关实验做了 e1～e五十多，也积累了很多数据了。

请你继续调研，评估/修订研究方案，多评审、多讨论。

---

1、（RRE<5° 且 RTE<0.20 m）这个指标范围你从哪里来的？跟其他论文工作一样吗？
2、我同你先把模型架构图画出来，然后做 E0。但是我另外提醒一些，关键结构不一定局限于角点、边，只是我以一个人类视角来看，我要做定位，肯定就是把图像中的关键角点与点云中的关键角点对应起来。你可以继续研究哪些东西可以更好的跨模态对应，有时不一定是从第一层数据看出来的，比如法向图、深度图都是第一层数据，而从一些二次进阶的数据，假设从深度图、法向图中又提取出了什么图，也可能可以更好的帮助构建关键结构、跨模态对应。

---

1、5°/0.2 是在 E56 里引入的严格内部口径，这个确实不应该使用，只需要评测 IR、RR（配准召回率）、RRE（旋转误差）、RTE（平移误差） 这几个指标就行了， IN、FMR（特征匹配率）看情况计算，因为我们的流程不一定是靠特征相似度做对应的。
2、因此pair 2、3、4、5、6、8 不能说是失败，只是误差比较大。
3、先加关键点图（三面交点+折棱端点，最贴人眼“角点”），实验完成后，把 pair1/6/7 的处理流程ipynb可视化给我看看

请你继续调研，评估/修订研究方案

--- 

接着会话 139d2f33-79b1-4212-87aa-dafa4446ca14 的工作，我要补充一些意见：
1、你现在这个流程，提取的是关键点，我要的不是关键点，是关键结构边缘之间的交点，这个才是关键角点。
2、另外注意上个会话中的一些实验规章制度和实验目标

请你继续调研，评估/修订研究方案

---

你先不要做下一步了，先把完整处理流程给我讲一遍，说清楚每一步你要做什么，为什么这么做。

---

1、“不假装尺度未知” 是有问题的，即然有两个不同的深度图，完全可以尝试计算两者之间相同实例的大小比例，计算多个比例之后，求一个尺度分布，选一个集合内比例数量最多的集合，那个尺度就是 D_s 与 D_t 的缩放比例。
2、先把这个流程，你挑一个 pair，完整可视化出来，用一个 ipynb 展示。不急做下一步实验。

---

1、虽然已经有边缘贴着墙/桌沿/显示器/椅背的真实结构边缘，但是都是断断续续的。我想了一下，RGB 中存在太多的信息，比如纹理、光照、阴影等，这些信息都可能影响到我们的定位。我建议以target深度图、点云为主，帮助 RGB 进行关键结构边缘提取；然后再以 RGB、DAv3深度图为主，帮助target深度图进行关键结构边缘提取。
2、也就是所，我们要做两条跨模态的关键结构边缘提取分支，并研究如何合并。

你需要继续调研，然后调整研究方案。

先给出最终的研究方案，不要开始做实验。

---


假设当前关键结构边缘做的比较好了，那么接下来我们要怎么做呢？我认为大概率是这么一种情况，RGB的关键边缘做的比较好，而深度图/点云的关键边缘可能稍差，或者情况相反。那么这就有一个问题，接下来的流程，有这两种方式：
- 1、双分支，一条以 RGB 为主，帮助 深度图 优化关键边缘结构，并提取跨模态对应的信息/特征/描述子；一条以深度图/点云为主，帮助 RGB 提取跨模态对应的信息/特征/描述子。
- 2、跨模态循环优化，一个 block 就是一次跨模态对应（但是以谁为主，还需要根据实际情况来判断），每次对应后，都要更新关键结构边缘，再进行下一次迭代。（架构上有点像 VGGT 的交替注意力）
- 3、也或许双分支可能只是跨模态循环优化中的一个 block。

这3种架构，都有实验的必要。

---

1、不对啊,你在干什么啊？图像侧哪来的稠密深度图啊我问你,图像侧只有DA3预测出的深度图。
2、不要再做你这个东西了，回到FreeReg/idea-stage/pilots/pipeline_flow.ipynb的方法，先把粗位姿计算这一块做好。注意，不要再使用 GT 位姿和人工标注了，做好直接推理就行。
3、图像侧的关键结构边缘提取，使用FreeReg/idea-stage/figures/sam3_keyedges_pair1_target.png的方法。点云侧则使用原本FreeReg/idea-stage/pilots/pipeline_flow.ipynb的方法。

你先不要做实验，先把完整处理流程给我讲一遍，防止你又搞错了。

1、点云侧可以使用dense深度图，也可以使用目标帧原生点云/稀疏深度。
2、“1. 关键结构提示词表”这里没说清楚，提示词表需要使用 gpt（/home/data/return/paper_exam/llm.py+/home/data/return/paper_exam/openai.sh） 再做一次视觉判断（问图中有哪些关键结构边缘），用来补充开放词表。也就是之前做的子实验「GPT“关键结构边缘”提示词+SAM3重绘：物体轮廓B+Wall/floor区域边界C候选+角点J」。

再把完整处理流程给我讲一遍，防止你又搞错了。

---

1、挑几对 pair 的结构点云 ipynb 可视化给我看
2、说说为什么分别设计 D1～D5，是在结构点云上发现了什么问题，然后要怎么优化。优化前后能不能做出可视化对比图。

---

我觉得是不是你对我的想法理解的不够彻底，我再给你讲一遍：
首先为什么提出这个关键结构边缘的思路。我在审查数据集的时候，做的一个工作，就是人工看RGB和pcd能不能配准。方法就是，在图像中找关键结构A（可能是一个点、也可能是一个面），然后在点云中也找到很可能是同一个位置的关键结构B（这里肯定涉及到人类脑中的一个场景全局上下文，不然很难认定点云的那个位置就是对应图像中的那个A）。然后观察它们周围是否是大致相同的结构，如果是，就认为“A像素/块”对应上“B点/块”，以此类推，尽量找更多的对应关系。举个例子，一个桌面上放有一罐可乐，RGB中能看到两个桌角和可乐、pcd中也能看到两个桌角和可乐，并且通过周围背景环境，能确认这两侧视角看到的两个桌角，是同一个方向的，那么就可以开始配对了，首先是rgb左桌角对应上了pcd左桌角、rgb右桌角对应上了pcd右桌角

---

/goal /experiment-bridge 1、尺度自由度做过相关实验吗？如果收益不大可以不开。
2、目标深度渲染/结构场改进、D4 搜索预算与加速（粗到细/候选筛选）可以直接继续优化。
3、无输出对应关系不急，后续会进行精位姿优化阶段，那时会输出对应关系。
4、我看了FreeReg/output/freereg_coarsepose/thresholdfree/pair_diagnostics/TF_Global_pairs.ipynb，里面有一个pair scene0197_01, early global比TF global 更好，是什么原因呢？

---

 /goal /idea-discovery 我提出几点我的看法：1、我发现了一个共性，这些失败的 pair，关键结构难以提取。比如 c91d和55d5，是存在很多的物体；而6980则是结构突变不明显，其实说白了，就是规则的可靠结构太少。另外一个问题就是DA3的尺度偏差。2、或者这两个问题，能否放在精位姿阶段处理？获取粗位姿是阶段一，这样阶段二就相当为阶段一做不好的pair进行兜底，然后再做个阶段三做最后的细小偏移优化。但是这些pair本身没有一个可靠的粗位姿可用，也是个麻烦。我不是说一定要做成好几个阶段，只是提出一种想法，还需要你调研。3、一开始我们做的是把关键元素/实例对应上，来构建粗位姿，但是泛化性很差，从 dev->test 集都不行，然后优化成了 D1～D5。现在又遇到了一些场景是物体实例太多，只有结构性的边缘反而无法做"点云旋转贴合"了。还是说要设计两路分支？一路是我们当前的 D1～D5，针对结构多的场景；一路针对物体实例多、线段结构少（只有几个平面结构）的场景，然后两路同时输出一个best T，然后再设计几个分数进行对比？ 请你调研并给出研究方案，与评审专家进行讨论，然后做点试验尝试。


 ---


  /goal /idea-discovery 那还是不要考虑 RoMa 了，回到我们的 TF-Global v2 流程，重新思考，如何解决FreeReg/idea-stage/pilots/7scenes_failure_diag_20261218.ipynb中这种 pair 存在的问题。这也是我们的配准流程没有考虑到的一点，当前流程仅考虑到通过比对、贴合一些比较明显的结构，比如桌面、墙面、桶面、规则物体表面等等来做"人眼观察对应，手动旋转匹配点云"的思路。但是确实存在一些即便重叠率不低，但仍然由于视角差异大，导致相同的实例在两侧提取出来的关键结构边缘存在差异，无法被D4优化的情况。我想到的一个方案就是，能否在点云侧，用 RGB 位姿做一次关键边缘结构提取；在RGB侧，用 深度相机/雷达 位姿做一次关键结构边缘提取，做一个互换视角的观察对比。
  同时，我发现 scannet 的视角更多能保持在同一个水平角度，而 7scenes 则经常变动水平角度。

  /experiment-bridge 可以，你先验证。我的主要目的也不是一定要两侧都用上，能有判别信号就是好事。还有要注意的是不要像之前那样搞各种阈值了，依旧是考虑连续变化。另外我也再思考了一遍问题，这些pair都没有足够明显的平面能够给D4用来贴合，所以很容易丢失锚点。

接下来的流程，有这两种方式：
- 1、双分支，一条以 RGB 为主，帮助 深度图 优化关键边缘结构，并提取跨模态对应的信息/特征/描述子；一条以深度图/点云为主，帮助 RGB 提取跨模态对应的信息/特征/描述子。
- 2、跨模态循环优化，一个 block 就是一次跨模态对应（但是以谁为主，还需要根据实际情况来判断），每次对应后，都要更新关键结构边缘，再进行下一次迭代。（架构上有点像 VGGT 的交替注意力）
- 3、也或许双分支可能只是跨模态循环优化中的一个 block。

这3种架构，都有实验的必要。

首先我们的粗位姿，会把两侧点云扭转到差不多的角度，接下来我认为就可以在局部进行精细匹配，多个局部区域还能共同构建图结构，但是要注意的是，这是 RRE 不大的情况才能这么做。当前看 7scenes 全量评测结果，RRE 相比于 TF-Global V2 baseline 并没有下降太多，你给的几个例子的 RRE 确实不少都降低了，那么是不是又出现了之前设置一堆阈值导致泛化性不够的问题。

---

1、不止pair_6980、pair_cf3b，还有其他 pair 也存在类似的问题，FreeReg/idea-stage/pilots/7scenes_failure_diag_20261218.ipynb 里都还有好几对，而且只看这几对也是不合理的，你不能仅看这几对就总结出一个结果，没有用。
2、下一步继续验证，看是否需要调整研究方案。

---

1、我说的从来不是 overlap，是关键结构overlap，谁跟你说是场景 overlap 了？本身筛选出来的就是 50% 以上的重叠度，这种问题还用你去验证？
2、所以主要问题是：大错姿、共同结构少且目标模糊、单侧不完整/遮挡。
3、近正确旋转但平移错，我认为当前问题不大，可以留到后续精位姿优化阶段处理。

继续验证，然后根据验证结果，调整研究方案或直接开始实现。

