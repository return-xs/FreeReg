import nbformat as nbf
nb = nbf.v4.new_notebook(); c = []
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
c.append(md("""# E32 · 结构关键点 → 位姿（处理流程）

1. 图像侧：拟合 4 条结构侧线 → 线交会 = 结构关键点
2. 点云侧：真实 3D 角点（部分可见 → 开放链）
3. 对应：元素身份 + 环序（边由关键点诱导）
4. 位姿：米制深度 + 尺度固定为 1 的 Umeyama
5. 结果与扰动
"""))
c.append(code("""import os, sys, json
ROOT='/home/data/return/paper_exam/FreeReg'; os.chdir(ROOT)
sys.path.insert(0,ROOT); sys.path.insert(0,'idea-stage/pilots')
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from IPython.display import Image as IMG, display
import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.e14_mit76 as D
import experiments.freereg_elemgraph.e14_match as M
import experiments.freereg_elemgraph.e31_lines as L
import experiments.freereg_elemgraph.e22b_dense as DB
img, cloud, K, T = N.load_pair(0); H,W = img.shape[:2]
P2 = N.ann_image(); A = N.ann_cloud()
CODES=['LB','RB','LW','RW']
"""))
c.append(md("""## 1. 图像侧结构边 → 关键点"""))
c.append(code("""fig, ax = plt.subplots(figsize=(10,7)); ax.imshow(img); ax.axis('off')
keep={}
for code in CODES:
    lines, corners, n_obs = L.fit_lines(P2, N.ELEMENTS[code]['img'], img)
    keep[code]=(corners[:n_obs], n_obs)
    for k in range(n_obs):
        A_,B_ = corners[k], corners[(k+1)%n_obs]
        ax.plot([A_[0],B_[0]],[A_[1],B_[1]],'-',lw=2)
    ax.plot(corners[:n_obs,0],corners[:n_obs,1],'o',ms=6)
    ax.text(corners[:n_obs,0].mean(),corners[:n_obs,1].mean(),code,color='w',
            bbox=dict(fc='k',alpha=.6,ec='none'))
ax.set_title('image structural edges -> keypoints (%d total)' % sum(v[1] for v in keep.values()))
plt.tight_layout(); plt.savefig('idea-stage/figures/e32_step1.png',dpi=130,bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e32_step1.png'))
"""))
c.append(md("""## 2. 对应关系图（按 AGENTS 规范）

左边是图像（RGB 相机平面），右边是点云（**自身深度相机平面**），彩色线连接对应的像素与点；点云侧关键点不再投影到 RGB 视角。
"""))
c.append(code("""import experiments.freereg_elemgraph.e33_corrfig as C33
C33.main()
display(IMG('idea-stage/figures/e33_corr.png'))
"""))

c.append(md("""## 3. 对应：元素身份 + 环序（边由关键点诱导）"""))
c.append(code("""depth = D.dense_depth(cloud,K,T,H,W)
pairs=[]
for code in CODES:
    corners,n_obs = keep[code]; C = A[N.ELEMENTS[code]['cld']]
    z=np.array([np.nanmin(depth[max(0,int(round(v))-1):int(round(v))+2,
                                 max(0,int(round(u))-1):int(round(u))+2]) for u,v in corners])
    Yi=np.stack([(corners[:,0]-K[0,2])/K[0,0]*z,(corners[:,1]-K[1,2])/K[1,1]*z,z],1)
    idx,_ = M.cyclic_corner_pairs(C, Yi, np.eye(3), np.zeros(3), 1.0)
    for k in range(len(idx)):
        pairs.append((code, idx[k], k))
print('correspondences (element, cloud_idx, image_order):'); print(pairs)
"""))
c.append(md("""## 4. 位姿（尺度固定为 1）与可视化"""))
c.append(code("""X=[A[N.ELEMENTS[c_]['cld']][i] for c_,i,_ in pairs]
Y=[]
for c_,i_,k_ in pairs:
    corners,n_obs=keep[c_]; C=A[N.ELEMENTS[c_]['cld']]
    z=np.array([np.nanmin(depth[max(0,int(round(v))-1):int(round(v))+2,
                                 max(0,int(round(u))-1):int(round(u))+2]) for u,v in corners])
    Yi=np.stack([(corners[:,0]-K[0,2])/K[0,0]*z,(corners[:,1]-K[1,2])/K[1,1]*z,z],1)
    Y.append(Yi[k_])
s,R,t = M.umeyama(np.array(X),np.array(Y),with_scale=False)
re,rte,rce = M.pose_err(R,t,T,1.0)
fig,axs=plt.subplots(1,2,figsize=(16,5.2))
for k_,(name,Rc_,tc_) in enumerate((('GT',T[:3,:3],T[:3,3]),('estimated',R,t))):
    axs[k_].imshow(img)
    Yw = cloud[::max(1,len(cloud)//4000)]@Rc_.T+tc_
    ok=Yw[:,2]>0.1
    u=K[0,0]*Yw[ok,0]/Yw[ok,2]+K[0,2]; v=K[1,1]*Yw[ok,1]/Yw[ok,2]+K[1,2]
    axs[k_].scatter(u,v,s=.5,c='#94a3b8',alpha=.45)
    axs[k_].set_title('%s  RRE %.2f  RTE %.3f' % (name,re if k_ else 0, rte if k_ else 0))
    axs[k_].set_xlim(0, W); axs[k_].set_ylim(H, 0); axs[k_].axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/e32_step3.png',dpi=130,bbox_inches='tight')
plt.close(); display(IMG('idea-stage/figures/e32_step3.png'))
print('scale fixed = 1 | RRE %.2f  RTE %.3f  RCE %.3f' % (re,rte,rce))
"""))
c.append(md("""## 5. 结果汇总"""))
c.append(code("""d=json.load(open('experiments/freereg_elemgraph/e32_struct_kp.json'))
print(json.dumps(d,indent=1))
"""))
nb['cells']=c
nbf.write(nb,'/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e14_elements_notebooks/e32_pipeline.ipynb')
print('written')
