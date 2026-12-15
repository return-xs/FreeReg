"""E51-E54 notebook: RGB+depth structural edges, cloud elements, plane/line
verification, the bag finding."""
import nbformat as nbf

nb = nbf.v4.new_notebook(); md = nbf.v4.new_markdown_cell; code = nbf.v4.new_code_cell; c = []

c.append(md("""# E51–E54 · 结构面 / 结构边 / 袋与盖

这条链路回答三个问题，并且**全部不用标注、不用 GT**（GT 只在最后打分）：

1. **结构边在哪**：不是只有桶盖。图像侧 = 平面标签边界（墙-地、墙角、物体轮廓）+ RGB 刚体边界的竖直侧棱；
2. **哪个面能做刚性对应**：左盖是**圆顶盖**（无矩形），右桶顶是**黑色袋口**（可变形的软塑料）——
   两个顶面都不是刚性结构面；
3. **怎么定姿**：顶面对应本身有交换歧义，用**平面一致率**（地面/墙）把 173.8° 的交换解排除，得到 17.4°；
   竖侧棱的检测与关联正确（真值下 6–16 px），但目前还不能驱动位姿（候选集里没有足够近的初值）。
"""))

c.append(code("""import os, sys, json, itertools, time
ROOT='/home/data/return/paper_exam/FreeReg'
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, 'idea-stage/pilots')
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif']=['Noto Sans CJK JP','AR PL UMing CN','DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus']=False
import matplotlib.pyplot as plt
from IPython.display import Image as IMG, display
import plotly.graph_objects as go
import experiments.freereg_elemgraph.e14_nodes as N
import experiments.freereg_elemgraph.detect_elements as DE
import experiments.freereg_elemgraph.e53_vertical as V
from experiments.freereg_elemgraph.e54_joint_score import _run
os.makedirs('idea-stage/figures', exist_ok=True)
PI=0
img,cloud,K,T=N.load_pair(PI); H,W=img.shape[:2]; R,t=T[:3,:3],T[:3,3]
depth=np.load('idea-stage/pilots/da3_depth/%d.npy'%PI).astype(float)
depth=np.where(np.isfinite(depth)&(depth>1e-3),depth,0)
nf,df,nin=DE.floor_plane(cloud)
print('image',img.shape,'cloud',cloud.shape,'floor inliers',nin)
"""))

c.append(md("""## 1. 图像侧的两种结构边

**(a) RGB 刚体分割**：hue∈[95,135] & sat>80，按亮度分亮蓝（盖）与深蓝（桶身）；
桶身的左右边界逐行取极值 → TLS → **竖直侧棱**（跨高度结构）。

**(b) 深度平面分割**：地面 RANSAC → 法向 → 迭代平面 → 用地面法向分类；**平面标签的边界 = 结构边**。
"""))

c.append(code("""edges=[e for e in V.body_edges(img) if e['span']<240]
print('body vertical edges',len(edges))
for e in edges: print('   %-5s x=%.0f span=%.0f area=%d'%(e['side'],e['c'][0],e['span'],e['area']))
fig,ax=plt.subplots(figsize=(11,6)); ax.imshow(img)
for e in edges:
    u=e['u']; c0=e['c']; tt=np.linspace(-0.45,0.55,2)*e['span']
    ax.plot(c0[0]+tt*u[0],c0[1]+tt*u[1],'-',lw=2.2,
            color='#22c55e' if e['side']=='left' else '#f59e0b')
ax.set_title('RGB：桶身分割 → 竖直侧棱（绿=左棱，橙=右棱）'); ax.axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/nb_vsides.png',dpi=130,bbox_inches='tight'); plt.close()
display(IMG('idea-stage/figures/nb_vsides.png'))
"""))

c.append(code("""import proto_planes as PP
z=np.load('experiments/freereg_elemgraph/_imgplane_%d.npz.npy'%PI,allow_pickle=True).item()
L,cls=z['L'],z['cls']
print('planes',len(cls),cls)
pix=np.argwhere(L>=0)
cols=['#ff7800','#00ff00','#00c8ff','#ff00c8','#7878ff','#c8c800']
fig,ax=plt.subplots(figsize=(11,6)); ax.imshow(img)
ov=np.zeros((H,W,3),np.float32)
for j,cl in enumerate(cls):
    m=L==j; ov[m]=np.array(matplotlib.colors.to_rgb(cols[j%len(cols)]))
ax.imshow(ov,alpha=0.35)
bd=np.zeros((H,W),np.uint8)
bd[:,1:]|=(L[:,1:]!=L[:,:-1]).astype(np.uint8); bd[1:,:]|=(L[1:,:]!=L[:-1,:]).astype(np.uint8)
bd=cv2.dilate(bd,np.ones((3,3),np.uint8))
ys,xs=np.nonzero(bd); ax.plot(xs,ys,'.',ms=1,color='cyan')
ax.set_title('深度平面分割（颜色）+ 结构边（青色 = 平面边界）'); ax.axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/nb_planes.png',dpi=130,bbox_inches='tight'); plt.close()
display(IMG('idea-stage/figures/nb_planes.png'))
"""))

c.append(md("""## 2. 点云侧：地面 → 底环 → 柱 → 顶面 + 足迹凸包

底环的**最小外接矩形**定义竖直柱；柱顶 8 cm 拟合平面得到顶面；
柱体（不含盖沿，h<0.55）在水平面的**凸包**给出与视角无关的竖棱。
"""))
c.append(code("""ce,_=DE.cloud_elements(cloud)
CE=[x for x in ce if 0.35<x['height']<1.15 and min(x['size'])>0.12]
print('cloud elements',len(CE))
fig=go.Figure()
h=cloud@nf-df
fl=cloud[np.abs(h)<0.02][::6]
fig.add_trace(go.Scatter3d(x=fl[:,0],y=fl[:,1],z=fl[:,2],mode='markers',
                           marker=dict(size=1.2,color='#cbd5e1'),name='地面'))
for j,e in enumerate(CE):
    C=np.vstack([e['corners'],e['corners'][:1]])
    fig.add_trace(go.Scatter3d(x=C[:,0],y=C[:,1],z=C[:,2],mode='lines+markers',
                               line=dict(width=6,color='#b45309'),marker=dict(size=4),name='顶面 #%d'%j))
    Hc=e['hull_corners']; Hc=np.vstack([Hc,Hc[:1]])
    fig.add_trace(go.Scatter3d(x=Hc[:,0],y=Hc[:,1],z=Hc[:,2],mode='lines+markers',
                               line=dict(width=4,color='#0ea5e9'),marker=dict(size=4),name='足迹凸包 #%d'%j))
fig.update_layout(title='点云：地面 / 顶面 / 足迹凸包（点云坐标系）',height=520,
                  scene=dict(xaxis_title='x',yaxis_title='y',zaxis_title='z'))
fig.show(renderer='plotly_mimetype')
"""))

c.append(md("""## 3. 匹配 + 平面验证选位姿

128 个候选（2 种元素配对 × 各 8 种环序）。按重投影选会拿到 **173.8° 的交换解**；
用"点云地面/墙面投影到图像平面标签的一致率"来选，得到 **17.4°**，且它是候选集里的最优。
"""))
c.append(code("""Th,info=_run(PI)
print(json.dumps(info,indent=1,default=str))
iq=DE.image_elements(depth,K)
fig,ax=plt.subplots(figsize=(11,6)); ax.imshow(img)
cols2=['#ef4444','#22c55e']
for k,(qi_,ci_) in enumerate(info['asg']):
    Q=np.vstack([iq[qi_]['Q'],iq[qi_]['Q'][0]])
    ax.plot(Q[:,0],Q[:,1],'-o',lw=2.4,ms=6,color=cols2[k],label='图像元素 #%d -> 点云 #%d'%(qi_,ci_))
    if Th is not None:
        X=CE[ci_]['corners']; Y=X@Th[:3,:3].T+Th[:3,3]
        uv=np.stack([K[0,0]*Y[:,0]/Y[:,2]+K[0,2],K[1,1]*Y[:,1]/Y[:,2]+K[1,2]],1)
        uv=np.vstack([uv,uv[0]]); ax.plot(uv[:,0],uv[:,1],':',lw=2,color=cols2[k],label='点云 #%d 重投影'%ci_)
ax.legend(fontsize=8); ax.set_title('选中配对与位姿（实线=检测，虚线=点云重投影）'); ax.axis('off')
plt.tight_layout(); plt.savefig('idea-stage/figures/nb_pose.png',dpi=130,bbox_inches='tight'); plt.close()
display(IMG('idea-stage/figures/nb_pose.png'))
"""))

c.append(md("""## 4. 关键事实：两个"顶面"都不是刚性面

| 元素 | 顶部平均 RGB | 暗像素占比 | 是什么 |
|---|---|---|---|
| 左桶顶 | [69,103,228] 蓝 | 0.20 | 圆顶塑料盖（有手柄凹槽，**无矩形**） |
| 右桶顶 | [44,51,69] 近黑 | 0.71 | **黑色垃圾袋**（可变形的软塑料） |

真值外参下每个元素的重投影残差（px）：LB 3.1/6.6/20.3/6.4，**RB 7.6/6.2/9.9/26.6**，RW 11.1/7.6/3.8。
即袋口即使位姿正确也有 26.6 px ≈ 10 cm 的角点残差——**把袋子当结构面等于注入 10 cm 不可消除误差**。
"""))
c.append(code("""from scipy.optimize import linear_sum_assignment
P2=N.ann_image(); A=N.ann_cloud()
for code_ in ('LB','RB'):
    Q=P2[N.ELEMENTS[code_]['img']]
    m=np.zeros((H,W),np.uint8); cv2.fillConvexPoly(m,np.round(Q).astype(np.int32),1)
    px=img[m>0]; g=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)[m>0]
    print('%s: mean RGB %s  dark(<60) %.2f'%(code_,np.round(px.mean(0),0),(g<60).mean()))
    P=A[N.ELEMENTS[code_]['cld']]; Y=P@R.T+t
    uv=np.stack([K[0,0]*Y[:,0]/Y[:,2]+K[0,2],K[1,1]*Y[:,1]/Y[:,2]+K[1,2]],1)
    D=np.linalg.norm(uv[:,None]-Q[None],axis=2); r_,c_=linear_sum_assignment(D)
    print('   TRUE-T reprojection residual per corner',np.round(D[r_,c_],1))
"""))

c.append(md("""## 结论

1. **结构边**：平面标签边界给出墙-地线、墙角线、物体轮廓；RGB 刚体边界给出桶的 4 条竖直侧棱。两者都不依赖深度单独使用。
2. **顶面不是刚性结构**：左盖圆顶、右桶黑袋。之前所有以"桶盖四角"为对应的实验都受这个影响（袋口 26.6 px 残差）。
3. **位姿**：平面一致率破交换歧义（173.8° → 17.4°）；竖侧棱检测与关联正确（真值下 6–16 px），但候选集里没有足够近的初值让它驱动位姿。
4. **下一步**：把竖侧棱做成 **line-PnP 约束**（线与线对应进入求解，而不是事后精化），并用桶身（v≤150）而不是整柱做凸包。
"""))

nb['cells']=c
nbf.write(nb,'/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e14_elements_notebooks/e54_structure.ipynb')
print('written')
