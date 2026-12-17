from pathlib import Path
import nbformat as nbf

ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/cross_modal_loop_result.ipynb'
nb = nbf.v4.new_notebook(); cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# 双向跨模态结构边相互优化 v1（pair1 条件模式）

**研究动机**：单侧深度图路线（深度图优先两层平面重建）木桌/椅背轮廓已恢复，但仍有背景平面碎片导致的 C/P 杂线，且重建深度背景存在不准确区域。按用户意见进入两条跨模态分支相互优化环节：
- **Branch T→S**：target 重建几何投影到 source 视角，验证/定位 source SAM3 轮廓（target 观测支撑 + source RGB 梯度 `r_loc`），无目标支撑的 source 物体（如只在一侧可见的 bottle / whiteboard 深度不可区分）标为 unsupported。
- **Branch R→T**：verified source 物体 mask/DA3 深度经 A 臂粗位姿 H 投影到 target 视角，提供 source prior boundary；target 深度侧近层保留 raw 平面重建、背景用上游 dense 平滑（`completed_upstream`）；target C/P 杂线要求 source prior boundary 支撑，B 边主要由 target 观测保留；最终重建角点 J。
- 固定 2 轮；条件模式 H 来自缓存 FreeReg 对应 + weighted RANSAC + hierarchical PnP（训练-free，无 GT；GT 只离线诊断）。
- 注意：本轮仅 pair1 条件模式机制验证，不得当论文主结果。"""))

cells.append(nbf.v4.new_code_cell(r"""import json, sys, cv2
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
ROOT=Path('/home/data/return/paper_exam/FreeReg')
OUT=ROOT/'output/freereg_biedge/cross_modal_loop_pair1'
R=json.load(open(OUT/'cross_modal_result.json'))
A=np.load(OUT/'cross_modal_arrays.npz')
Ks,Kt=A['Ks'],A['Kt']; fx,fy,cx,cy=Kt[0,0],Kt[1,1],Kt[0,2],Kt[1,2]
trgb=np.array(Image.open(ROOT/'data/scannet/scene0578_01/query/10.color.png').resize((640,480)))
srgb=np.array(Image.open(ROOT/'data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
meta=json.load(open(ROOT/'output/freereg_biedge/sam3_pair1_keyedges/sam3_meta.json'))
masks=np.load(ROOT/'output/freereg_biedge/sam3_pair1_keyedges/sam3_masks.npz')['masks']
BASE=json.load(open(ROOT/'output/freereg_biedge/depth_plane_target_pair1/target_depth_plane_result.json'))
def proj(p):
    x,y,z=float(p[0]),float(p[1]),float(p[2]); return fx*x/z+cx, fy*y/z+cy
def draw_edges(ax, edges, corners, lw=1.0, alpha=1.0):
    B='#ff2d55'; C='#00e5ff'; P='#ffd60a'; J='#ffe600'
    for e in edges:
        x0,y0=proj(e['p0']); x1,y1=proj(e['p1'])
        if e['type']=='B': ax.plot([x0,x1],[y0,y1],color=B,lw=2.6*lw,alpha=alpha,solid_capstyle='round',zorder=6)
        elif e['type']=='C': ax.plot([x0,x1],[y0,y1],color=C,lw=2.0*lw,alpha=alpha,solid_capstyle='round',zorder=5)
        else: ax.plot([x0,x1],[y0,y1],color=P,lw=1.5*lw,alpha=alpha,ls=(0,(3,2)),zorder=4)
    xs,ys=[],[]
    for c in corners:
        u,v=proj(c['x'])
        if 0<=u<640 and 0<=v<480: xs.append(u); ys.append(v)
    if xs: ax.scatter(xs,ys,s=34*lw,c=J,edgecolors='black',linewidths=0.7,zorder=9)
handles=[Line2D([0],[0],color='#ff2d55',lw=3,label='B 深度跳变/遮挡边'),
         Line2D([0],[0],color='#00e5ff',lw=2.4,label='C 折痕边'),
         Line2D([0],[0],color='#ffd60a',lw=1.6,ls=(0,(3,2)),label='P 平面内弱边'),
         Line2D([0],[0],marker='o',lw=0,color='#ffe600',markeredgecolor='black',markersize=7,label='J 角点')]
print('rounds:', R['rounds'])
print('verified prompts:', R['verified_prompts'])
print('source verify:', {k:(v.get('status'),round(v['target_supported_frac'],3),round(v.get('depth_agree_frac',0),3),v['verified']) for k,v in R['source_verify'].items()})
print('ablation:', R.get('ablation'))
print('self-built pose:', {k:v for k,v in R['pose'].items() if k not in ('T','hypotheses')}, 'pose_solve_s', round(R['pose'].get('pose_solve_s',0),2))
print('merge:', R['merge_final']['n_before'],'->',R['merge_final']['n_after'],'merged_pairs',R['merge_final'].get('n_merged_pairs'))
print('edge counts before: 111 (B38/C56/P17); ablation B1 75/B2 92; after:', len(R['edges']), {t:sum(1 for e in R['edges'] if e['type']==t) for t in 'BCP'}, 'corners', len(R['corners']))
print('times total', round(R['total_time'],2))
"""))

cells.append(nbf.v4.new_code_cell(r"""# Source RGB with verified/unsupported SAM3 key object contours
best={}
for i,d in enumerate(meta['detections']):
    k=d['prompt']
    if k not in best or d['score']>best[k]['score']: best[k]={'score':d['score'],'idx':i}
verified=set(R['verified_prompts'])
show=['table','chair','whiteboard','computer desk','monitor','water bottle']
fig,ax=plt.subplots(1,1,figsize=(10,7))
ax.imshow(srgb); ax.axis('off')
for k in show:
    m=masks[best[k]['idx']].astype(np.uint8)*255
    cnts,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    col='#2ecc71' if k in verified else '#ff4d4d'
    for c in cnts: ax.plot(c[:,0,0],c[:,0,1],color=col,lw=1.8)
    x0,y0=np.nonzero(m)[1].mean(),np.nonzero(m)[0].mean()
    ax.text(x0,y0,k+(' ✓' if k in verified else ' ✗'),color='white',fontsize=9,
            bbox=dict(facecolor=col,alpha=.75,pad=1.5))
ax.set_title('A. source RGB：SAM3 物体轮廓 T→S 验证（绿=target几何支持，红=不支持/不可见）',fontsize=11)
plt.tight_layout(); fig.savefig(ROOT/'idea-stage/figures/cross_modal_t2s_source.png',dpi=150,bbox_inches='tight'); plt.show()
"""))

cells.append(nbf.v4.new_code_cell(r"""# Main 2x3 result figure
prior=A['source_prior_boundary']
fig,ax=plt.subplots(2,3,figsize=(19,10.5))
ax[0,0].imshow(srgb); ax[0,0].axis('off')
for k in show:
    m=masks[best[k]['idx']].astype(np.uint8)*255
    cnts,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    col='#2ecc71' if k in verified else '#ff4d4d'
    for c in cnts: ax[0,0].plot(c[:,0,0],c[:,0,1],color=col,lw=1.4)
ax[0,0].set_title('(a) T→S：source 轮廓验证（绿 verified / 红 unsupported）',fontsize=10.5)

ax[0,1].imshow(trgb,extent=[0,640,480,0]); ax[0,1].axis('off')
by,bx=np.nonzero(prior)
ax[0,1].scatter(bx,by,s=0.6,c='#ffe600',alpha=0.8)
ax[0,1].set_title('(b) R→T：verified source prior boundary 投影到 target',fontsize=10.5)

ax[0,2].imshow(trgb,extent=[0,640,480,0]); ax[0,2].axis('off')
draw_edges(ax[0,2], BASE['edges'], BASE['corners'], lw=0.75)
ax[0,2].set_title(f"(c) before 单侧 target：{len(BASE['edges'])} 边 / {len(BASE['corners'])} 角点（背景杂线多）",fontsize=10.5)

ax[1,0].imshow(trgb,extent=[0,640,480,0]); ax[1,0].axis('off')
draw_edges(ax[1,0], R['edges'], R['corners'], lw=1.0)
ax[1,0].set_title(f"(d) after 跨模态 R→T：{len(R['edges'])} 边 / {len(R['corners'])} 角点（B/C/P 过滤）",fontsize=10.5)
ax[1,0].legend(handles=handles,loc='upper left',fontsize=8,framealpha=.72,facecolor='black',labelcolor='white',edgecolor='white')

ax[1,1].imshow(trgb,extent=[0,640,480,0]); ax[1,1].set_xlim(120,480); ax[1,1].set_ylim(430,250); ax[1,1].axis('off')
draw_edges(ax[1,1], R['edges'], R['corners'], lw=1.25)
ax[1,1].set_title('(e) 木桌/椅背局部放大：after 跨模态边 + J',fontsize=10.5)

im=ax[1,2].imshow(np.where(A['D_final']>0,A['D_final'],np.nan),cmap='turbo',vmin=.8,vmax=2.8,extent=[0,640,480,0])
draw_edges(ax[1,2], R['edges'], R['corners'], lw=0.7)
ax[1,2].axis('off'); ax[1,2].set_title('(f) D_final（近层 raw 平面 + 背景 dense 平滑）+ 边',fontsize=10.5)
plt.colorbar(im,ax=ax[1,2],fraction=0.035,pad=0.02)
plt.tight_layout(); fig.savefig(ROOT/'idea-stage/figures/cross_modal_loop_result.png',dpi=155,bbox_inches='tight'); plt.show()
"""))

cells.append(nbf.v4.new_code_cell(r"""# Depth comparison + source prior alignment diagnostic
fig,ax=plt.subplots(1,3,figsize=(17,4.8))
ax[0].imshow(np.where(A['D_rec']>0,A['D_rec'],np.nan),cmap='turbo',vmin=.8,vmax=2.8); ax[0].axis('off'); ax[0].set_title('D_rec baseline（raw 两层平面）')
ax[1].imshow(np.where(A['D_final']>0,A['D_final'],np.nan),cmap='turbo',vmin=.8,vmax=2.8); ax[1].axis('off'); ax[1].set_title('D_final（近层平面 + 背景 dense 平滑）')
ax[2].imshow(np.where(A['src_depth_rendered']>0,A['src_depth_rendered'],np.nan),cmap='turbo',vmin=.8,vmax=2.8); ax[2].axis('off'); ax[2].set_title('source DA3 rendered depth（H 投影）')
plt.tight_layout(); fig.savefig(ROOT/'idea-stage/figures/cross_modal_depth_compare.png',dpi=150,bbox_inches='tight'); plt.show()
"""))

nb['cells']=cells; nb['metadata']={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
nbf.write(nb,NB); print('written',NB)
