"""E50 notebook: annotation-free element detection on both sides -> matching ->
pose, with the failure mode shown explicitly."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
c = []

c.append(md("""# E50 · 双向无标注元素检测 → 匹配 → 位姿

这一步把 E37–E49 的机制从"标注播种"换成**两侧都自动检测**：

| 侧 | 方法 | 产物 |
|---|---|---|
| 图像 | DA3 单目深度 → 地面平面 → 朝上表面 → 连通域 → 边界四条拟合边 → 角点 | 桶盖四边形 |
| 点云 | 地面 RANSAC → 离地 3–13 cm 的**底部环** → 最小外接矩形 → 竖直柱 → **顶面四边形** | 顶面四边形 + 高度 |
| 匹配 | 图像四边形两两 × 点云元素两两 × 分配 × 环序，SQPNP | 位姿 |

**GT 只用于打分**。下面逐对跑，先看检测质量，再看待估位姿。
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
from experiments.freereg_elemgraph.e50_detect_pipeline import solve, pose_err, main as run_all
os.makedirs('idea-stage/figures', exist_ok=True)
print('ready')
"""))

c.append(md("""## 1. 图像侧：深度驱动的结构检测（无标注）

**LSD 四元组拼四边形已废弃**：它只要求"四条边都有 Canny 支撑"，四条边可以来自不同物体，
于是出现了浮在墙上的、切过桶身的四边形（用户指出的问题）。现在改为：
单目深度反投影 → 地面平面 RANSAC → 朝上表面掩码 → 连通域（一个桶盖一个）→ 轮廓 → 四条拟合边 → 角点，
并且要求四边形内部被掩码填充 ≥55%（排除"框住别的物体"）。
"""))
c.append(code("""img,cloud,K,T=N.load_pair(0); H,W=img.shape[:2]; P2=N.ann_image()
dep=np.load('idea-stage/pilots/da3_depth/0.npy')
t0=time.time(); iq=DE.image_elements(dep,K); tq=time.time()-t0
print('detected %d quads in %.2fs'%(len(iq),tq))
fig,ax=plt.subplots(figsize=(10,6))
ax.imshow(img)
for j,q in enumerate(iq):
    Q=np.vstack([q['Q'],q['Q'][0]])
    ax.plot(Q[:,0],Q[:,1],'-o',lw=2.4,ms=6,label='#%d a%.0f fill %.2f'%(j,q['area'],q['support']))
for code_,ids in (('LB',N.ELEMENTS['LB']['img']),('RB',N.ELEMENTS['RB']['img'])):
    Q=P2[ids]; Q=np.vstack([Q,Q[0]])
    ax.plot(Q[:,0],Q[:,1],'--',lw=1.2,color='w',alpha=.8,label=code_+' (标注, 仅参考)')
ax.legend(fontsize=7,loc='lower left'); ax.set_title('图像侧：单目深度驱动的结构检测（实线）vs 标注（白虚线）')
ax.axis('off'); plt.tight_layout()
plt.savefig('idea-stage/figures/e50_img_quads.png',dpi=130,bbox_inches='tight'); plt.close()
display(IMG('idea-stage/figures/e50_img_quads.png'))
"""))

c.append(md("""## 2. 点云侧：底环 → 柱 → 顶面

地面 RANSAC 后，离地 3–13 cm 的底环用 2D 聚类；环的**最小外接矩形**（有朝向）定义竖直柱，
柱顶 8 cm 的点拟合平面，再用**有朝向的最小外接矩形**给出顶面四角（用轴对齐包围盒会差 2–16 cm，并造成 177° 翻转）。
"""))
c.append(code("""t0=time.time(); ce,_=DE.cloud_elements(cloud); tc=time.time()-t0
print('detected %d cloud elements in %.2fs'%(len(ce),tc))
A=N.ann_cloud()
for e in ce:
    dm=min((float(np.linalg.norm(e['center']-A[N.ELEMENTS[k]['cld']].mean(0))), k) for k in ('LB','RB'))
    print('  %-7s n%4d ring%3d size %s h %.2f  (nearest ann %s %.3f)'%(
        e['src'],e['n'],e['ring_n'],np.round(e['size'],2),e['height'],dm[1],dm[0]))
"""))

c.append(code("""import experiments.freereg_elemgraph.detect_elements as DE2
n,d,nin=DE.floor_plane(cloud); h=cloud@n-d
sgn=-1.0 if np.median(h[np.abs(h)>0.05])<0 else 1.0
R,t=T[:3,:3],T[:3,3]
fig=go.Figure()
# floor inliers
fl=cloud[np.abs(h)<0.02][::5]
fig.add_trace(go.Scatter3d(x=fl[:,0],y=fl[:,1],z=fl[:,2],mode='markers',
                           marker=dict(size=1.2,color='#cbd5e1'),name='地面'))
band=np.nonzero((h*sgn>0.03)&(h*sgn<0.13))[0]
fig.add_trace(go.Scatter3d(x=cloud[band,0],y=cloud[band,1],z=cloud[band,2],mode='markers',
                           marker=dict(size=1.5,color='#0ea5e9'),name='底环带 3-13cm'))
for j,e in enumerate(ce):
    C=np.vstack([e['corners'],e['corners'][:1]])
    fig.add_trace(go.Scatter3d(x=C[:,0],y=C[:,1],z=C[:,2],mode='lines+markers',
                               line=dict(width=6,color='#b45309'),marker=dict(size=4),
                               name='顶面 #%d'%j))
fig.update_layout(title='点云侧：地面 / 底环带 / 检测到的顶面（点云坐标系）',height=560,
                  scene=dict(xaxis_title='x',yaxis_title='y',zaxis_title='z'))
fig.show(renderer='plotly_mimetype')
"""))

c.append(md("""## 3. 匹配 + 位姿（无标注）

图像四边形两两、点云元素两两、两种分配、各 8 种环序，SQPNP；按重投影选最优。
"""))
c.append(code("""nf_,fd_,_=DE.floor_plane(cloud)
r,cands=solve(iq,ce,K,nf_,fd_)
print('candidates',cands)
if r is None:
    print('no solution: either fewer than 2 elements on one side, or no candidate')
    print('  passed the physical gates (floor normal / lid height 0.2-1.3 m / depth).')
else:
    e,Th,assign,shifts=r
    rre,rte,rce=pose_err(T,Th)
    print('reproj %.2f px  RRE %.2f deg  RTE ||dt|| %.3f m  camera-centre %.3f m'%(e,rre,rte,rce))
    print('assignment',assign,'shifts',shifts)
"""))

c.append(md("""## 4. 失败模式：图像侧选中的面不是顶面

把选中的图像四边形与标注的桶盖四角画在一起。可以看到它是桶盖的**下沿**（约低 15–19 px），
而点云侧是**顶面**——同一个元素、不同的面。这就是端到端 0/7 的直接原因。
"""))
c.append(code("""if r is not None:
    e,Th,assign,shifts=r
    # solve() indexes the FILTERED lists, so map back to the same lists here
    IQf=[q for q in iq if 1200<q['area']<12000 and q['aspect']<0.55]
    CEf=[e_ for e_ in ce if 0.35<e_['height']<1.15 and min(e_['size'])>0.12]
    fig,ax=plt.subplots(figsize=(10,6)); ax.imshow(img)
    cols=['#ef4444','#22c55e']
    for k,(qi_,ci_) in enumerate(assign):
        Q=np.vstack([IQf[qi_]['Q'],IQf[qi_]['Q'][0]])
        ax.plot(Q[:,0],Q[:,1],'-o',lw=2.5,ms=6,color=cols[k],
                label='img quad -> cloud elem #%d (h %.2f)'%(ci_,CEf[ci_]['height']))
    # re-project the matched cloud quads with the estimated pose
    for k,(qi_,ci_) in enumerate(assign):
        X=CEf[ci_]['corners']; Y=X@Th[:3,:3].T+Th[:3,3]
        uv=np.stack([K[0,0]*Y[:,0]/Y[:,2]+K[0,2],K[1,1]*Y[:,1]/Y[:,2]+K[1,2]],1)
        uv=np.vstack([uv,uv[0]])
        ax.plot(uv[:,0],uv[:,1],':',lw=2,color=cols[k],label='cloud elem #%d re-projected'%ci_)
    for code_ in ('LB','RB'):
        Q=P2[N.ELEMENTS[code_]['img']]; Q=np.vstack([Q,Q[0]])
        ax.plot(Q[:,0],Q[:,1],'--',lw=1.5,color='w',label=code_+' 标注')
    ax.legend(fontsize=8); ax.set_title('选中的图像四边形（实线）vs 标注桶盖（白虚线）')
    ax.axis('off'); plt.tight_layout()
    plt.savefig('idea-stage/figures/e50_selected.png',dpi=130,bbox_inches='tight'); plt.close()
    display(IMG('idea-stage/figures/e50_selected.png'))
"""))

c.append(md("""## 5. 7 对全跑（无标注）

每对：检测两侧 → 匹配 → 位姿，与 GT 比较。只报告能解出位姿的对。
"""))
c.append(code("""rows=json.load(open('experiments/freereg_elemgraph/e50_detect_pipeline.json'))
for x in rows:
    print(x)
ok=[x for x in rows if x.get('ok')]
print('\\nsolved %d/%d'%(len(ok),len(rows)))
"""))

c.append(md("""## 结论

1. **点云侧检测成立**：底环 → 有朝向柱 → 顶面，顶面中心距标注 3–4 cm（pair 0），四角 1.5–8.5 cm。
2. **两侧现在都只给出"顶面"**：图像是桶盖、点云是柱顶，对应的物理面一致了（右侧 5.3 px、云侧 3.2 cm）。
3. **但位姿仍错（175°）**：两个桶盖在空间里几乎共面（高度 0.73/0.78 m），
   两平面 PnP 出现**翻转歧义**。要破这个歧义，必须加入**非共面的结构**——桶底/竖侧面。
   用户第 3 点说的"关键结构性边缘没做好"，在这一步的具体含义就是：**只做了顶面，没做跨高度的结构**。
4. 图像侧的桶底检测目前不可靠：桶口白色塑料袋会让轮廓外扩（左桶底左角偏 48 px），
   所以"桶底接触角"暂时不能直接用。
4. 下一步要做的不是"更多四边形"，而是**元素级的面模型**：每个元素同时检测顶面 + 一个竖直侧面，
   由"顶面 + 侧面"共同确定 3D 朝向，再用两侧同名的面建立对应。这正是用户第 1 点说的"跨度大的结构对应"的同一件事。
"""))
nb['cells']=c
nbf.write(nb,'/home/data/return/paper_exam/FreeReg/idea-stage/pilots/e14_elements_notebooks/e50_detect.ipynb')
print('written')
