"""Build the E17-E21 process notebook (cross-modal element features + fusion tests)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
c = []

c.append(md("""# E17–E21 · 跨模态元素特征与融合判定

本 notebook 把最近几轮实验的处理流程串起来，每一步都有图：

1. 两侧法向图（共同几何通道）——为什么外观特征失败
2. 元素 mask 与 token 网格
3. 法向 token 的元素混淆矩阵（4/4）
4. 可观测性权重：两次失败
5. 平面级 oracle 差距（gap 0.021）
6. 物体级 oracle 差距（gap 0.000）→ 融合路线结束
"""))

c.append(code("""import os, sys, json
ROOT = '/home/data/return/paper_exam/FreeReg'
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, 'idea-stage/pilots')
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import Image as IMG, display
os.makedirs('idea-stage/figures', exist_ok=True)
import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.e14_mit76 as D
import experiments.freereg_elemgraph.e17e_normal as NF

img, cloud, K, T = N.load_pair(0)
H, W = img.shape[:2]
P2 = N.ann_image()
print('pair 0:', img.shape, cloud.shape)
"""))

c.append(md("""## 1. 两侧法向图

点云没有颜色，所以外观特征（ControlNet 条件/深度分支、DINOv2 外观）两侧不在同一空间。
法向是两侧都真实存在的通道：图像侧用 DA3 深度求法向，点云侧用局部 PCA。
"""))
c.append(code("""da3 = np.load('idea-stage/pilots/da3_depth/0.npy').astype(float)
NI = NF.normals_from_depth(da3)
NC = NF.normals_from_cloud(cloud, K, T, H, W)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
ax[0].imshow(img); ax[0].set_title('RGB'); ax[0].axis('off')
ax[1].imshow(NI); ax[1].set_title('image normals (DA3)'); ax[1].axis('off')
ax[2].imshow(NC); ax[2].set_title('cloud normals (GT-pose render)'); ax[2].axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/e21_normals.png', dpi=130, bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e21_normals.png'))
"""))

c.append(md("""## 2. 元素 mask 与 token 网格

元素 = 5 个标注四边形（LB/RB 桶顶、LW/RW 桶底、WC 墙角）。DINOv2 token 网格 37×37，2× 上采样到 74×74。
"""))
c.append(code("""G = 74
fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
for k, (name, IM) in enumerate((('image normals', NI), ('cloud normals', NC))):
    ax[k].imshow(IM)
    for code, e in N.ELEMENTS.items():
        if e['type'] != 'quad': continue
        Q = P2[e['img']]
        if len(Q) == 3: Q = np.vstack([Q, Q[1] + Q[2] - Q[0]])
        ax[k].plot(np.r_[Q[:,0], Q[0,0]], np.r_[Q[:,1], Q[0,1]], '-', lw=2)
        ax[k].text(Q[:,0].mean(), Q[:,1].mean(), code, color='white', fontsize=10,
                   bbox=dict(fc='black', alpha=.6, ec='none'))
    ax[k].set_title(name); ax[k].axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/e21_masks.png', dpi=130, bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e21_masks.png'))
"""))

c.append(md("""## 3. 法向 token 的元素混淆矩阵

DINOv2 patch token（两侧同一编码器）→ 每元素 token 均值 → 最近邻分配。**4/4，离对角全 0**。
"""))
c.append(code("""d17 = json.load(open('experiments/freereg_elemgraph/e17e_normal.json'))
C = np.array(d17['centred']['conf']); codes = ['LB','RB','LW','RW']
fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(C, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(4)); ax.set_xticklabels(codes); ax.set_yticks(range(4)); ax.set_yticklabels(codes)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{C[i,j]:.2f}', ha='center', va='center',
                color='white' if C[i,j] > .5 else 'black')
ax.set_xlabel('cloud element'); ax.set_ylabel('image element')
ax.set_title(f"normal-token confusion, identity {d17['centred']['identity']}")
plt.colorbar(im, fraction=.046); plt.tight_layout()
plt.savefig('idea-stage/figures/e21_confusion.png', dpi=130, bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e21_confusion.png'))
print('patches', d17['patches'])
"""))

c.append(md("""## 4. 可观测性权重：两次失败

想按"物体用表面、平面用形状"自动加权。两种 `w_s` 定义都分不开物体与平面。
"""))
c.append(code("""d19 = json.load(open('experiments/freereg_elemgraph/e19_weights.json'))
d19b = json.load(open('experiments/freereg_elemgraph/e19b_ws_image.json'))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for k, (name, d, key) in enumerate((('w_s from point normals (k-means modes)', d19, 'w_s'),
                                    ('w_s from image normal entropy', d19b, 'w_s'))):
    o = [v[key] for v in d['objects'].values() if v.get(key) is not None]
    p = [v[key] for v in d['planes'].values() if v.get(key) is not None]
    ax[k].bar(['objects'] * len(o), o, color='#0f766e', label='objects')
    ax[k].bar(['planes'] * len(p), p, color='#94a3b8', label='planes')
    ax[k].set_title(name); ax[k].set_ylim(0, 1); ax[k].legend()
plt.tight_layout(); plt.savefig('idea-stage/figures/e21_weights.png', dpi=130, bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e21_weights.png'))
print('E19  objects mean %.2f  planes mean %.2f' % (d19['summary']['objects_w_s_mean'], d19['summary']['planes_w_s_mean']))
print('E19b objects mean %.3f  planes mean %.3f  separation %.3f' % (
    d19b['summary']['objects_mean'], d19b['summary']['planes_mean'], d19b['summary']['separation']))
"""))

c.append(md("""## 5–6. oracle 差距：平面 vs 物体

判据：oracle（逐元素选对通道）与 best_single 的差距。差距接近 0 → 融合没有空间。
"""))
c.append(code("""d20 = json.load(open('experiments/freereg_elemgraph/e20_oracle.json'))
d21 = json.load(open('experiments/freereg_elemgraph/e21_objects.json'))
rows = [('planes (n=%d)' % d20['n'], d20), ('objects (n=%d)' % d21['n'], d21)]
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(rows)); w = .2
for k, key in enumerate(('acc_g', 'acc_s', 'best_single', 'oracle')):
    ax.bar(x + (k - 1.5) * w, [r[1][key] for r in rows], w, label=key)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylim(0, 1.05)
ax.legend(ncol=4, fontsize=8); ax.set_title('channel accuracy: contour g vs normal tokens s')
plt.tight_layout(); plt.savefig('idea-stage/figures/e21_oracle.png', dpi=130, bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e21_oracle.png'))
for name, d in rows:
    print(f"{name}: acc_g {d['acc_g']}  acc_s {d['acc_s']}  best {d['best_single']}  oracle {d['oracle']}  GAP {d['gap']}")
print('E20 gate: accuracy %.3f, trusts s %.2f, after shuffling trusts %.2f' % (
    d20['gate_accuracy'], d20['gate_trusts_s_frac'], d20['gate_trusts_shuffled_frac']))
"""))

c.append(md("""## 结论

- 两个总体 `gap` 都 ≈0 → **融合路线结束**（不做加权/RRF/门控）。
- 元素表示 = 轮廓形状描述子；法向 token 降为**验证信号**。
- 唯一还开着的门：`g` 目前是 3D 轮廓投影；换成真实图像侧轮廓（LSD）后若 `gap` 仍为 0，元素表示这条线收束。
"""))

nb['cells'] = c
nbf.write(nb, '/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e14_elements_notebooks/e21_pipeline.ipynb')
print('written')
