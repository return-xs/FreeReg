from pathlib import Path
import nbformat as nbf
ROOT=Path('/home/data/return/paper_exam/FreeReg')
NB=ROOT/'idea-stage/key_structure_edges_result.ipynb'
nb=nbf.v4.new_notebook(); cells=[]
cells.append(nbf.v4.new_markdown_cell(r"""# 关键结构边缘结果图（source SAM3 + target SNAP 文本提示 + depth dihedral）

- Source：SAM3 + GPT“关键结构边缘”提示词 + 开放词表（红色 B 轮廓；青色虚线 wall/floor 区域边界 C 候选；黄色主顶点 J）
- Target：dense depth 按 `dpt_intrinsic` 反投影点云 → SNAP_C 分割；用 GPT 关键边缘词表 + 开放词表通过 CLIP 文本匹配选 mask → B 轮廓；depth plane-label dihedral ≥8° 有限段 → C 折棱候选；SNAP mask 主顶点 → J
- 注意：target 为无色点云/深度，未使用 target RGB（右图仅为可视化背景）；SNAP 在无色 dense depth 点云上文本语义匹配较弱，mask 存在碎片化，结果图反映当前真实输出而非 cherry-pick。
"""))
cells.append(nbf.v4.new_code_cell(r"""import json, numpy as np, cv2
from pathlib import Path
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
ROOT=Path('/home/data/return/paper_exam/FreeReg')
B='#ff2d55'; C='#00d4ff'; J='#ffd60a'
# ---- source SAM3 key-edge masks ----
out=ROOT/'output/freereg_biedge/sam3_pair1_keyedges'
meta=json.load(open(out/'sam3_meta.json')); masks_all=np.load(out/'sam3_masks.npz')['masks']; det=meta['detections']
order=np.argsort([-d['score'] for d in det]); keep=[]
for i in order:
    mi=masks_all[i]
    if mi.sum()==0: continue
    dup=False
    for j in keep:
        mj=masks_all[j]; inter=(mi&mj).sum(); union=(mi|mj).sum()
        if inter/max(union,1)>0.6: dup=True; break
    if not dup: keep.append(int(i))
keep=sorted(keep); masks=masks_all[keep]; det=[det[i] for i in keep]
rgb=np.array(Image.open(ROOT/'data/scannet/scene0578_01/query/9.color.png').convert('RGB'))
objs=[]; regs=[]
for m,d in zip(masks,det):
    u8=(m.astype(np.uint8)*255); cnts,_=cv2.findContours(u8,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not cnts: continue
    c=max(cnts,key=cv2.contourArea); per=cv2.arcLength(c,True); ap=cv2.approxPolyDP(c,max(3,0.025*per),True).reshape(-1,2)
    (regs if d['prompt'] in ('wall','floor') else objs).append((c.reshape(-1,2),ap,d['prompt']))
# ---- target saved arrays: STABLE SNAP masks + depth C + raw validation ----
import json as _json
z=np.load(ROOT/'output/freereg_biedge/snap_planeseed_pair1/planeseed_result_arrays.npz')
b=z['b_mask']; cs=z['c_segs']; corn=z['corners']; Dt=z['Dt']
sel=json.load(open(ROOT/'output/freereg_biedge/snap_planeseed_pair1/planeseed_selection.json'))
print('stable planeseed point-prompt masks:', len(sel['selected']), '| C segments:', sel['n_c_segs'], '| corners:', sel['n_corners'])
print(json.dumps(sel['selected'], indent=1))
# prompt sampler comparison summary
cmp=json.load(open(ROOT/'output/freereg_biedge/snap_prompt_nms_pair1/prompt_nms_compare.json'))
print('prompt sampler comparison:')
for k,v in cmp.items():
    print(' ', k, 'prompts', v['n_prompts'], 'clusters', v['n_clusters'], 'NMS', v['n_nms'], 'stable', v['n_stable'], 'time', v['t_seg'])
trgb=np.array(Image.open(ROOT/'data/scannet/scene0578_01/query/10.color.png').convert('RGB')); Ht,Wt=Dt.shape
fig,ax=plt.subplots(1,2,figsize=(18,8))
ax[0].imshow(rgb); ax[0].axis('off'); ax[0].set_title('A. source RGB：SAM3 + GPT关键结构边缘词表（B 轮廓 / 区域 C 候选 / J）',fontsize=10)
for cont,ap,t in regs:
    ax[0].plot(cont[:,0],cont[:,1],ls=(0,(5,3)),color=C,lw=1.5,zorder=4)
for cont,ap,t in objs:
    ax[0].plot(cont[:,0],cont[:,1],color=B,lw=2.0,zorder=5)
    ax[0].scatter(ap[:,0],ap[:,1],s=45,c=J,edgecolors='black',linewidths=0.6,zorder=8)
ax[1].imshow(trgb,extent=[0,Wt,Ht,0]); ax[1].axis('off')
ax[1].set_title('B. target：plane-seed 点提示 SNAP masks（NMS+深度不连续+raw验证）→ B 轮廓 + C 有限段 + J',fontsize=10)
ysb,xsb=np.nonzero(b); ax[1].scatter(xsb,ysb,s=0.45,c=B,alpha=0.85,zorder=4)
for seg in cs:
    ax[1].plot([seg[0],seg[2]],[seg[1],seg[3]],color=C,lw=2.5,zorder=5)
if len(corn):
    ax[1].scatter(corn[:,0],corn[:,1],s=24,c=J,edgecolors='black',linewidths=0.5,zorder=8)
handles=[
    Line2D([0],[0],color=B,lw=2.5,label='stable SNAP point-prompt mask 轮廓（plane seeds, NMS, jump/raw validated）'),
    Line2D([0],[0],color=C,lw=2.0,ls='--',label='source wall/floor 区域边界（C 候选）'),
    Line2D([0],[0],color=C,lw=2.5,label='target depth plane dihedral ≥8° → C 折棱有限段'),
    Line2D([0],[0],marker='o',color=J,markerfacecolor=J,markeredgecolor='black',markersize=8,lw=0,label='候选角点 J')]
ax[1].legend(handles=handles,loc='upper left',fontsize=8.2,framealpha=0.7,facecolor='black',labelcolor='white',edgecolor='white')
plt.tight_layout()
fig.savefig(ROOT/'idea-stage/figures/key_structure_edges_result.png',dpi=150,bbox_inches='tight')
# save target-only figure too
fig2, ax2 = plt.subplots(1, 2, figsize=(18, 8))
ax2[0].imshow(Dt, cmap='turbo'); ax2[0].axis('off'); ax2[0].set_title('target dense depth：plane-seed point-prompt SNAP masks B + depth C + J', fontsize=10)
ax2[1].imshow(trgb, extent=[0, Wt, Ht, 0]); ax2[1].axis('off'); ax2[1].set_title('target RGB（仅可视化）', fontsize=10)
ysb2, xsb2 = np.nonzero(b)
for a in ax2:
    a.scatter(xsb2, ysb2, s=0.45, c=B, alpha=0.9, zorder=4)
    for seg in cs: a.plot([seg[0], seg[2]], [seg[1], seg[3]], color=C, lw=2.5, zorder=5)
    if len(corn): a.scatter(corn[:, 0], corn[:, 1], s=28, c=J, edgecolors='black', linewidths=0.5, zorder=8)
ax2[1].legend(handles=handles[1:], loc='upper left', fontsize=8.5, framealpha=0.7, facecolor='black', labelcolor='white', edgecolor='white')
plt.tight_layout(); fig2.savefig(ROOT/'idea-stage/figures/snap_pointprompt_target_edges.png', dpi=150, bbox_inches='tight')
fig2.savefig(ROOT/'idea-stage/figures/snap_stable_target_edges.png', dpi=150, bbox_inches='tight')
plt.show()
"""))
nb['cells']=cells; nb['metadata']={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
nbf.write(nb,NB); print('written',NB)
