import nbformat as nbf
from pathlib import Path
ROOT=Path('/home/data/return/paper_exam/FreeReg')
nb=nbf.v4.new_notebook()
cells=[]
cells.append(nbf.v4.new_markdown_cell('''# 7Scenes TF_GLOBAL RR 低于 FreeReg raw：失败模式与结构差异诊断（2026-12-18）

**目标**：定位 7Scenes 上 TF_GLOBAL（V2 target + base D4/D5）RR `.3286` 低于 FreeReg raw `.3978` 的原因；检验假设“7Scenes 点云平面更完整、破碎更少导致 D4/D5 失败”，并挑选几个严重失败 pair 观察。
**口径**：离线诊断；GT 位姿/GT 深度仅在评测与归因可视化中使用，不进入任何方法推理。预测来自已保存的 `TF_GLOBAL_CONF_ADAP_V2.json`；FreeReg raw 位姿按统一 v2 协议从保存的 pps + PnP-RANSAC 复原。
**结论摘要（详见末尾）**：
1. 712/2629 raw-only 失败对（raw RR=1, ours RR=0）；其中 359/712（50.4%）旋转误差 <5°（RRE 中位 4.98°，全组 RTE 中位 0.241m），是“低旋转误差、平移错位”组；平移差的 67% 落在目标法向协方差前两个主方向张成子空间，不能简单命名为沿表面滑移。
2. 7Scenes 目标表面比 ScanNet 仅略平滑（tr50 .00443 vs .00557）；在 7S 内部，所选 target 结构摘要对 raw-only vs both 几乎不区分（w_mean AUC 0.505、lam_top 0.461、dir_ratio 0.483；tr_med 0.611 反向略粗糙）。这些标量摘要不足以排除平面连通/重复结构退化或交互，“完整平面是错姿放大器”仍是待验证机制（加权 overlap 与目标耦合，wfrac10 不是独立因果证据；无权重最近邻中位距离 GT AUC 0.860/反向 0.857 支持存在几何失配）。
3. 最强相关信号是源 DA3 相对 GT 的深度误差（MedAE AUC 0.865、meanAE 0.875、相对 MedAE AUC 0.843；raw-only 中位 ratio 0.939/MedAE 0.143m vs both 1.001/0.053m），尤其 fire/redkitchen scene 内 AUC 0.883/0.935；但这是条件于 raw 成功的相关性，且 113/507 source 同时出现在 raw-only 与 both，尚不能单独证明因果主因；相机/深度坐标链也未闭环。
4. 最终错误姿态的 D5 composite 在 696/712（97.8%）raw-only 对中高于精确 GT（精确 GT 压过最终姿态仅 16/712=2.2%，sel 11/712=1.5%）；这不能外推成搜索遗漏占比。此前的 search 分用了默认 sg=.15（Stage1 实际 .20/.12），未做各阶段完整搜索审计。FreeReg raw 的位姿由 2D-3D 对应 + PnP-RANSAC 求解，不直接把源单目深度当 3D 点云对齐；其匹配特征本身来自 ZoeDepth 派生的 FCGF，不能泛称整个 raw 流程不依赖单目深度。
'''))
cells.append(nbf.v4.new_code_cell('''import json,sys,pickle,cv2
import numpy as np
from pathlib import Path
import plotly.graph_objects as go
import plotly.io as pio
pio.renderers.default='plotly_mimetype'
from PIL import Image
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
man={p['pair_id']:p for p in json.load(open(ROOT/'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))['pairs']}
cmp={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_coarsepose/7scenes/compare_7scenes_test_overlap50_agreement_v2_conf_adap_v2.json'))['pairs']}
fm={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_coarsepose/7scenes/failure_modes_diag.json')) if not r.get('err')}
da={r['pair_id']:r for r in json.load(open(ROOT/'output/freereg_coarsepose/7scenes/diag_da3_vs_gtdepth_pairs.json'))}
sel_struct=json.load(open(ROOT/'output/freereg_coarsepose/7scenes/diag_selected_structure_20261218.json'))
sel_pose=json.load(open(ROOT/'output/freereg_coarsepose/7scenes/diag_selected_pairs_poses_20261218.json'))
SEL=['pair_c91d4984432b707a10e2ba56','pair_55d58e2b3d7148e951dbb0a9','pair_698034788292ca6efe14467b','pair_be727188231b449cb025af91','pair_cf3b829139d15150eaf92128']
print('loaded',len(cmp),'pairs; selected',len(SEL))
'''))
cells.append(nbf.v4.new_markdown_cell('''## 1. 全体 7Scenes 失败统计（2629 对，统一 v2 宏平均）

raw RR `.3978`，ours RR `.3286`，逐对四象限：both 595，raw-only 712，ours-only 356，neither 966。下面表格按 raw/ours RR 分组给出误差、DA3 深度偏差、GT-重叠与目标分数关系。'''))
cells.append(nbf.v4.new_code_cell('''rows=[]
for pid,f in fm.items():
 d=da[pid]; r={k:f.get(k) for k in ['pair_id','scene','overlap','ours_RR','raw_RR','ours_RRE','ours_RTE','ours_rmse','raw_RRE','raw_RTE','ov','score','td','tgt','src']}
 r.update({k:d[k] for k in ['ratio_med','logratio_med','logratio_iqr','mae','mean_ae','mae_rel','affine_s','affine_t','affine_res_med','corr','valid_frac']})
 a=r['ours_RR']; b=r['raw_RR']; r['cat']='rawonly' if b==1 and a==0 else 'both' if b==1 and a==1 else 'oursonly' if b==0 and a==1 else 'neither'
 rows.append(r)
import numpy as np
def med(sub,k1,k2=None):
 v=[]
 for r in sub:
  x=r[k1]
  if k2 is not None: x=x.get(k2)
  if x is not None: v.append(x)
 return float(np.median(v)) if v else float('nan')
print(f"{'cat':8s} {'n':>4s} {'oursRR':>6s} {'RREmed':>6s} {'RTEmed':>6s} {'RMSEmed':>7s} {'DA3ratio':>8s} {'DA3MedAErel':>9s} {'GTov_wf10':>9s} {'oursOv_wf10':>10s} {'gtScore':>8s} {'oursScore':>9s} {'frac_ours>gt':>12s}")
for cat in ['rawonly','both','oursonly','neither']:
 sub=[r for r in rows if r['cat']==cat]
 print(f"{cat:8s} {len(sub):4d} {np.mean([r['ours_RR'] for r in sub]):6.3f} {med(sub,'ours_RRE'):6.2f} {med(sub,'ours_RTE'):6.3f} {med(sub,'ours_rmse'):7.3f} {med(sub,'ratio_med'):8.3f} {med(sub,'mae_rel'):9.4f} {med(sub,'ov','gt') if False else np.median([r['ov']['gt']['wfrac10'] for r in sub]):9.3f} {np.median([r['ov']['ours']['wfrac10'] for r in sub]):10.3f} {np.median([r['score']['gt']['sel'] for r in sub]):8.4f} {np.median([r['score']['ours']['sel'] for r in sub]):9.4f} {np.mean([r['score']['ours']['comp']>r['score']['gt']['comp'] for r in sub]):12.3f}")
# error bins rawonly
ro=[r for r in rows if r['cat']=='rawonly']
print('\\nrawonly RRE bins:')
for lo,hi in [(0,5),(5,15),(15,45),(45,180)]:
 s=[r for r in ro if lo<=r['ours_RRE']<hi]
 print(f'  RRE [{lo},{hi}) n={len(s):3d} frac={len(s)/len(ro):.3f} RTE_med={np.median([r["ours_RTE"] for r in s]):.3f} rmse_med={np.median([r["ours_rmse"] for r in s]):.3f} GTscore>ours_score={np.mean([r["score"]["gt"]["sel"]>r["score"]["ours"]["sel"] for r in s]):.3f}')
print('\\nGT SEL score > ours SEL:',int(sum(r['score']['gt']['sel']>r['score']['ours']['sel'] for r in ro)),'/',len(ro))
print('rawonly GT comp > ours comp:',int(sum(r['score']['gt']['comp']>r['score']['ours']['comp'] for r in ro)),'/',len(ro))
const=float(rows[0]['df'] if False else np.nan)
'''))
cells.append(nbf.v4.new_code_cell('''# per-scene ranks + AUC-like discrimination
scenes=sorted(set(r['scene'] for r in rows))
raw_by=[np.mean([r['raw_RR'] for r in rows if r['scene']==sc]) for sc in scenes]
our_by=[np.mean([r['ours_RR'] for r in rows if r['scene']==sc]) for sc in scenes]
fig=go.Figure(data=[
 go.Bar(name='FreeReg raw RR',x=scenes,y=raw_by,marker_color='#4C78A8'),
 go.Bar(name='TF_GLOBAL ours RR',x=scenes,y=our_by,marker_color='#F58518')])
fig.update_layout(barmode='group',title='7Scenes per-scene macro RR: FreeReg raw vs TF_GLOBAL (V2)',yaxis_range=[0,0.7],height=380)
fig.show()
# feature AUC rawonly vs both
from sklearn.metrics import roc_auc_score
sel=[r for r in rows if r['cat'] in ('rawonly','both')]; y=np.array([r['cat']=='rawonly' for r in sel],int)
features=[
 ('DA3 depth MedAE',lambda r:r['mae']),('DA3 meanAE',lambda r:r['mean_ae']),('DA3 rel MedAE',lambda r:r['mae_rel']),('|DA3 log-ratio|',lambda r:abs(r['logratio_med'])),
 ('GT overlap wfrac10',lambda r:r['ov']['gt']['wfrac10']),('GT NN med_d',lambda r:r['ov']['gt']['med_d']),('GT rev NN med_d',lambda r:r['ov']['gt']['rev_med_d']),
 ('our-pose overlap wfrac10',lambda r:r['ov']['ours']['wfrac10']),
 ('target w_mean',lambda r:r['tgt']['w_mean']),('target tr_med',lambda r:r['tgt']['tr_med']),
 ('target normal lam_top',lambda r:r['tgt']['lam_top']),('target normal dir_ratio',lambda r:r['tgt']['dir_ratio']),
 ('pair overlap',lambda r:r['overlap']),
]
names=[]; aucs=[]
for n,f in features:
 x=np.array([f(r) for r in sel],float); names.append(n); aucs.append(roc_auc_score(y,x))
fig=go.Figure(go.Bar(x=aucs,y=names,orientation='h',marker_color=['#54A24B' if a>0.7 or a<0.3 else '#BAB0AC' for a in aucs]))
fig.add_vline(x=0.5,line_dash='dash',line_color='gray')
fig.update_layout(title='raw-only vs both-success discrimination (AUC; >0.5 predicts raw-only; <0.5 inverse)',xaxis_range=[0,1],height=450)
fig.show()
'''))
cells.append(nbf.v4.new_markdown_cell('''## 2. 选中 pair 的位姿/结构观察

选中 5 个 raw 成功而 ours 失败 pair：`c91d` redkitchen（约 165°/2.65m）、`55d` office（118°/1.45m）、`698` fire（59°/0.66m）、`be727` fire（1.17°/0.55m，旋转对但平移错）、`cf3b` chess（43°/0.40m）。下面对每对展示：
- 源 RGB + 目标结构点投影：绿色 GT、橙色 ours、蓝色 raw PnP；
- 目标相机系 3D：灰色 target structure Q，绿色 source P under GT，红色 source P under ours，蓝色 source P under raw；
- 数值：目标函数分数、结构重叠、DA3 深度偏差与平面混合 K。'''))
cells.append(nbf.v4.new_code_cell('''K7=np.array([[585.,0,320.],[0,585.,240.],[0,0,1.]])
def project_cloud(T_c2i,Q,K=K7):
 X=Q@T_c2i[:3,:3].T+T_c2i[:3,3]; z=X[:,2]; ok=z>0.05
 u=K[0,0]*X[:,0]/np.maximum(z,1e-6)+K[0,2]; v=K[1,1]*X[:,1]/np.maximum(z,1e-6)+K[1,2]
 ok&=(u>=0)&(u<640)&(v>=0)&(v<480); return u,v,ok
def get_struct(row):
 zs=np.load(ROOT/'output/freereg_coarsepose/7scenes/structural_cache/src'/row['image_file'].replace('.png','.npz'))
 zt=np.load(ROOT/'output/freereg_coarsepose/7scenes/structural_cache/tgt_conf_adap_v2'/row['cloud_file'].replace('.npy','.npz'))
 return zs['P'].astype(float),zs['NP'].astype(float),zs['wP'].astype(float),zt['P'].astype(float),zt['NP'].astype(float),zt['wP'].astype(float)
def plot_pair(pid):
 row=man[pid]; rgb=np.array(Image.open(row['source_rgb']).convert('RGB'))
 P,NP,wP,Q,NQ,wQ=get_struct(row)
 d=sel_pose[pid]; Tgt=np.array(d['T_gt_cloud2img'],float); Tr=np.array(d['T_raw_cloud2img'],float); Tous_est=np.linalg.inv(np.array(d['T_ours_img2cloud'],float))
 fig=go.Figure()
 fig.add_trace(go.Image(z=rgb[::2,::2]))
 for T,col,name in [(Tgt,'lime','GT cloud→img'),(Tous_est,'red','ours cloud→img'),(Tr,'deepskyblue','FreeReg raw cloud→img')]:
  u,v,ok=project_cloud(T,Q)
  idx=np.where(ok)[0][::6]
  fig.add_trace(go.Scatter(x=u[idx]/2,y=v[idx]/2,mode='markers',marker=dict(size=2.5,color=col,opacity=0.55),name=name))
 fig.update_layout(title=f"{pid} [{d['scene']}] — source RGB + target structure projected (GT green / ours red / raw blue); ours RRE={d['ours_metrics'].get('RRE',float('nan')):.1f}°, RTE={d['ours_metrics'].get('RTE',float('nan')):.3f}m",width=820,height=600,margin=dict(l=10,r=10,t=40,b=10))
 fig.update_xaxes(range=[0,320],showgrid=False); fig.update_yaxes(range=[240,0],scaleanchor='x',showgrid=False); fig.show()
 # 3D cloud alignment in target camera frame
 sub=np.arange(0,len(P),10); subq=np.arange(0,len(Q),6)
 Ts2t_gt=np.linalg.inv(Tgt); Ts2t_ours=np.linalg.inv(Tous_est); Ts2t_raw=np.linalg.inv(Tr)
 Pfgs=[]
 for T,col,name in [(Ts2t_gt,'lime','source under GT'),(Ts2t_ours,'red','source under ours'),(Ts2t_raw,'deepskyblue','source under raw')]:
  Pp=P@T[:3,:3].T+T[:3,3]; Pfgs.append(go.Scatter3d(x=Pp[sub,0],y=Pp[sub,1],z=Pp[sub,2],mode='markers',marker=dict(size=1.8,color=col,opacity=0.45),name=name))
 fig3=go.Figure(data=[go.Scatter3d(x=Q[subq,0],y=Q[subq,1],z=Q[subq,2],mode='markers',marker=dict(size=1.6,color='gray',opacity=0.35),name='target structure Q')]+Pfgs)
 fig3.update_layout(title=f"{pid} [{d['scene']}] — target camera frame structure alignment (GT score {d['score_gt'][0]:.4f}, ours {d['score_ours'][0]:.4f}; GT overlap wf10 {d['ov_gt']['wfrac10']:.3f}, ours {d['ov_ours']['wfrac10']:.3f})",height=520,scene=dict(xaxis_title='x',yaxis_title='y',zaxis_title='z',aspectmode='data'))
 fig3.show()
'''))
for pid in ['pair_c91d4984432b707a10e2ba56','pair_55d58e2b3d7148e951dbb0a9','pair_698034788292ca6efe14467b','pair_be727188231b449cb025af91','pair_cf3b829139d15150eaf92128']:
 cells.append(nbf.v4.new_code_cell(f'''# {pid}
d=sel_struct.get('{pid}',{{}}); p=sel_pose['{pid}']
print("scene",p['scene'],"overlap",p['overlap'])
print("ours:",{{k:round(v,4) if isinstance(v,(int,float)) else v for k,v in p['ours_metrics'].items() if k in ('RR','RRE','RTE','rmse')}})
print("raw:",{{k:round(v,4) if isinstance(v,(int,float)) else v for k,v in p['raw_metrics'].items() if k in ('RR','RRE','RTE','rmse','IR')}})
print("score (sel,search,comp) gt/ours/raw:",[round(x,5) for x in p['score_gt']], [round(x,5) for x in p['score_ours']], [round(x,5) for x in p['score_raw']])
print("ov gt/ours/raw wfrac10:", round(p['ov_gt']['wfrac10'],3), round(p['ov_ours']['wfrac10'],3), round(p['ov_raw']['wfrac10'],3))
dda=da['{pid}']
print("DA3 vs GT depth (mae=MedAE):", {{k:round(dda[k],4) for k in ['ratio_med','mae','mean_ae','mae_rel','affine_s','affine_res_med','corr','valid_frac']}})
print("target K/top3/entropy/tr_med:", d.get('target_field',{{}}).get('K'), round(d.get('target_field',{{}}).get('pi_top3',float('nan')),3), round(d.get('target_field',{{}}).get('entropy_mean',float('nan')),3), round(d.get('wQ_stat',{{}}).get('tr_med',float('nan')),4))
plot_pair('{pid}')'''))
cells.append(nbf.v4.new_markdown_cell('''## 3. 源 DA3 深度偏差示例（离线诊断用 GT 深度，不进入方法）

以 `pair_be727188231b449cb025af91`（fire，ours RRE 1.17° / RTE 0.554m，raw RR=1）为例：源 DA3 深度相对 GT 的中位比值 0.731，MedAE 0.512m、meanAE 0.499m，仿射尺度斜率 0.570、仿射残差中位 0.0252m，有效像素约 92%（GT sentinel 已过滤）。GT 位姿下 source/target 结构加权 wfrac10 仅 0.161，而 ours 错位姿升到 0.775，目标 sel 分数从 .0148 升到 .0271；无权重 GT 最近邻中位距离 .353m。这说明几何似然在该对偏好错平移；但与所有统计一样，这只是相关归因，未做受控深度替换。'''))
cells.append(nbf.v4.new_code_cell('''pid='pair_be727188231b449cb025af91'; row=man[pid]
Ds=np.load(ROOT/f'output/freereg_coarsepose/7scenes/da3/{row["image_file"].replace(".png",".npy")}').astype(float)
Dg=cv2.imread(row['source_depth_gt'],-1)
if Dg.ndim==3: Dg=Dg[:,:,0]
Dg=Dg.astype(float)/1000.0
m=np.isfinite(Ds)&(Ds>0)&np.isfinite(Dg)&(Dg>0)&(Dg<60.0)
ratio=np.zeros_like(Ds); ratio[m]=Ds[m]/np.maximum(Dg[m],1e-3)
figA=go.Figure(go.Heatmap(z=Ds[::4,::4],zmin=0,zmax=4,colorscale='Viridis',colorbar=dict(title='m')))
figA.update_layout(title=f'{pid} DA3 source depth (diagnostic only; median ratio {np.median(ratio[m]):.3f}, MedAE {np.median(np.abs(Ds[m]-Dg[m])):.3f}m)',height=360); figA.show()
figG=go.Figure(go.Heatmap(z=Dg[::4,::4],zmin=0,zmax=4,colorscale='Viridis',colorbar=dict(title='m')))
figG.update_layout(title=f'{pid} GT source depth (diagnostic only; valid frac {m.mean():.3f})',height=360); figG.show()
fig2=go.Figure(go.Heatmap(z=np.where(m,ratio,0)[::4,::4],zmin=0.5,zmax=1.5,colorscale='RdBu_r'))
fig2.update_layout(title=f'{pid} DA3/GT depth ratio map (diagnostic only; invalid/out-of-range masked)',height=360)
fig2.show()
'''))
cells.append(nbf.v4.new_markdown_cell('''## 3.5 D1–D3 两侧结构边缘图（原有 5 个失败 pair）

对每个原有 pair，对**源侧 DA3 深度图**与**目标侧点云渲染深度图**独立执行同一套无阈值 D1–D3：
- **D1** 连续局部特征场（`local_features`，stride=2：法向、切平面残差、法向变化、log/inverse depth、局部 X）；
- **D2** 稳健概率平面混合（`plane_mixture`，BIC 选择 K，Student-t 几何似然 + 法向连续性）；
- **D3** 连续结构边缘场（`continuous_edge_field`：法向变化/深度 log 差/局部变化/平面后验余弦距离的 tie-aware 秩 × 连续幅度证据、4 邻域平均）。

图中左/右分别是源侧、目标侧的 D3 `edge_score` 热图（统一色标 0–1；越亮表示该像素越像连续结构边缘）；源侧使用 DA3 预测深度，目标侧使用目标 cloud 在目标相机系渲染的 depth（z-buffer + 最近填充）；离线诊断不读 GT pose/GT depth，不改方法。'''))
cells.append(nbf.v4.new_code_cell('''from plotly.subplots import make_subplots
from experiments.freereg_coarsepose.thresholdfree_features import local_features, plane_mixture, continuous_edge_field
K_EDGE=np.array([[585.,0,320.],[0,585.,240.],[0,0,1.]])
def compute_d3_edge(D, stride=2):
    D=np.asarray(D,dtype=np.float32)
    ft=local_features(D,K_EDGE,stride=stride)
    mix=plane_mixture(ft)
    edge=continuous_edge_field(ft,mix)['edge_score']
    return edge, ft['vc'], mix
def show_d1d3_edges(pid):
    row=man[pid]
    Ds=np.load(ROOT/f'output/freereg_coarsepose/7scenes/da3/{row["image_file"].replace(".png",".npy")}')
    Dt=np.load(ROOT/f'output/freereg_coarsepose/7scenes/target_depth/{row["cloud_file"].replace(".npy",".depth.npy")}')
    es,vs,ms=compute_d3_edge(Ds,stride=2)
    et,vt,mt=compute_d3_edge(Dt,stride=2)
    ss=float(ms['pi'].max()) if len(ms['pi']) else 0.0
    st=float(mt['pi'].max()) if len(mt['pi']) else 0.0
    print(f"{pid[:14]} [{row['scene']}] | source: K={ms['K']} pi_top3={np.sort(ms['pi'])[-3:].sum():.3f} pi_max={ss:.3f} edge mean={es[vs].mean():.3f} q90={np.quantile(es[vs],.9):.3f} | target: K={mt['K']} pi_top3={np.sort(mt['pi'])[-3:].sum():.3f} pi_max={st:.3f} edge mean={et[vt].mean():.3f} q90={np.quantile(et[vt],.9):.3f}")
    fig=make_subplots(rows=1, cols=2, subplot_titles=('Source D3 edge (DA3 depth)', 'Target D3 edge (cloud rendered depth)'))
    fig.add_trace(go.Heatmap(z=np.round(np.where(vs,es,np.nan),3), zmin=0, zmax=1, colorscale='Inferno',
                             x=np.arange(es.shape[1])*2, y=np.arange(es.shape[0])*2,
                             colorbar=dict(title='D3 edge [0-1]', x=0.46, len=0.9)), row=1, col=1)
    fig.add_trace(go.Heatmap(z=np.round(np.where(vt,et,np.nan),3), zmin=0, zmax=1, colorscale='Inferno',
                             x=np.arange(et.shape[1])*2, y=np.arange(et.shape[0])*2,
                             colorbar=dict(title='D3 edge [0-1]', x=1.0, len=0.9)), row=1, col=2)
    fig.update_xaxes(showgrid=False, title_text='x (px)')
    fig.update_yaxes(showgrid=False, autorange='reversed', title_text='y (px)')
    fig.update_layout(title=f"{pid} [{row['scene']}] D1-D3 structural edge maps (stride 2)", height=430, margin=dict(l=40,r=20,t=60,b=30))
    fig.show()
'''))
for pid in ['pair_c91d4984432b707a10e2ba56','pair_55d58e2b3d7148e951dbb0a9','pair_698034788292ca6efe14467b','pair_be727188231b449cb025af91','pair_cf3b829139d15150eaf92128']:
 cells.append(nbf.v4.new_code_cell(f"show_d1d3_edges('{pid}')"))
cells.append(nbf.v4.new_markdown_cell('''## 3.6 实际推理使用的 3D 结构边缘点云（原有 5 个失败 pair）

确认：实际 TF_GLOBAL 推理使用的是缓存中的 **3D 结构点云** `P, NP, wP, tr`（`structural_cache/src/<image>.npz` 与默认 `structural_cache/tgt_conf_adap_v2/<cloud>.npz`），不是上面 3.5 的 2D 深度网格热图；3.5 只是把 D3 边缘场可视化的诊断。下面左右两图分别展示同一 pair 的：
- **左：源侧 3D 结构边缘点云**（`P_s`，源相机系，源 DA3 深度经 D1–D3 采样）；点颜色按实际缓存的连续结构边缘权重 `wP`（`build_structural_cloud` 归一化后的 edge weight）；
- **右：目标侧 3D 结构边缘点云**（`Q_t`，目标相机系，目标点云渲染结构场 `tgt_conf_adap_v2`）；颜色按实际缓存 `wP`（含 fill-confidence 连续加权）；
- 色标统一 0–1，越亮表示该 3D 点在当前结构场中的权重越高。图标题同时给出实际缓存的 `wP` mean/q90/max 与 `tr` 中位。'''
))
cells.append(nbf.v4.new_code_cell('''def show_edge_pointcloud(pid):
    row=man[pid]
    zs=np.load(ROOT/f'output/freereg_coarsepose/7scenes/structural_cache/src/{row["image_file"].replace(".png",".npz")}')
    zt=np.load(ROOT/f'output/freereg_coarsepose/7scenes/structural_cache/tgt_conf_adap_v2/{row["cloud_file"].replace(".npy",".npz")}')
    P=zs['P'].astype(float); wP=zs['wP'].astype(float); trP=zs['tr'].astype(float)
    Q=zt['P'].astype(float); wQ=zt['wP'].astype(float); trQ=zt['tr'].astype(float)
    def hist(w):
        top10=np.sort(w)[-max(1,len(w)//10):].sum()/max(w.sum(),1e-12)
        return dict(n=len(w), mean=float(w.mean()), q90=float(np.quantile(w,.9)), max=float(w.max()), top10=float(top10))
    sp=hist(wP); st=hist(wQ)
    print(f"{pid[:14]} [{row['scene']}] | source P n={sp['n']} wP mean={sp['mean']:.3f} q90={sp['q90']:.3f} max={sp['max']:.3f} top10={sp['top10']:.3f} tr_med={np.median(trP):.4f} | target Q n={st['n']} wP mean={st['mean']:.3f} q90={st['q90']:.3f} max={st['max']:.3f} top10={st['top10']:.3f} tr_med={np.median(trQ):.4f}")
    fig=make_subplots(rows=1, cols=2, specs=[[{'type':'scene'},{'type':'scene'}]],
                      subplot_titles=(f'Source 3D edge cloud P (n={sp["n"]}, wP mean={sp["mean"]:.2f})',
                                      f'Target 3D edge cloud Q (n={st["n"]}, wP mean={st["mean"]:.2f})'))
    fig.add_trace(go.Scatter3d(x=P[:,0], y=P[:,1], z=P[:,2], mode='markers',
        marker=dict(size=2.5, color=wP, colorscale='Inferno', cmin=0, cmax=1, opacity=0.85,
                    colorbar=dict(title='wP (cache)', x=0.45, len=0.85)), name='source P'), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=Q[:,0], y=Q[:,1], z=Q[:,2], mode='markers',
        marker=dict(size=2.5, color=wQ, colorscale='Inferno', cmin=0, cmax=1, opacity=0.85,
                    colorbar=dict(title='wP (cache)', x=1.0, len=0.85)), name='target Q'), row=1, col=2)
    for sc in (1, 2):
        fig.update_layout(**{f'scene{"" if sc==1 else sc}': dict(xaxis_title='x (m)', yaxis_title='y (m)', zaxis_title='z (m)', aspectmode='data')})
    fig.update_layout(title=f"{pid} [{row['scene']}] actual 3D structural edge point clouds (inference cache, colored by edge weight wP)", height=560, margin=dict(l=10,r=10,t=65,b=10))
    fig.show()
'''))
for pid in ['pair_c91d4984432b707a10e2ba56','pair_55d58e2b3d7148e951dbb0a9','pair_698034788292ca6efe14467b','pair_be727188231b449cb025af91','pair_cf3b829139d15150eaf92128']:
 cells.append(nbf.v4.new_code_cell(f"show_edge_pointcloud('{pid}')"))
cells.append(nbf.v4.new_markdown_cell('''## 4. 诊断结论（严格按当前证据）

- **对“7Scenes 平面完整/少破碎”假设**：跨库 target `tr50` 7S 0.00443 vs SN 0.00557，7S 表面平均确实略平滑；但 `tr50` 只测局部表面变化，不等于平面连通/缺口/重复结构，且 target field 经 splat/nearest-fill/平滑和权重归一化。7S 内部 raw-only 与 both 的所选结构摘要几乎不区分（`w_mean` AUC 0.505、`lam_top` 0.461、`dir_ratio` 0.483、`tr_med` 0.611 反向略粗糙）；raw-only 的 target cloud 反而更密/更大（n 中位 18,395 vs 14,153；bbox 4.50 vs 3.82m）。因此本报告只能说所选摘要不能解释差距，**不能撤回结构/平面退化或交互的可能性**；“完整平面是错姿放大器”仍是待验证机制。
- **几何失配确实存在**：raw-only GT 加权 wfrac10 中位 0.394 vs both 0.685，但 wfrac10 随姿态变化且有目标权重耦合，不是独立因果证据；无权重/双向最近邻中位距离 AUC 0.860/0.857 更干净地支持 raw-only 的 GT 位姿下源-目标几何失配更大。
- **最强相关信号是源 DA3 深度误差**：raw-only vs both 的 MedAE .143 vs .053m（AUC 0.865）、meanAE .158 vs .073m（AUC 0.875）、相对误差 .070 vs .030（AUC 0.843）；fire/redkitchen scene 内 AUC .883/.935。但统计条件于 raw 成功、pair 加权、113/507 source 交叉，且相机/深度坐标链（RGB 525/depth 585/配准与 DA3 预处理）未闭环；只能定为优先验证机制，非已证唯一主因。
- **目标函数偏好错姿**：712 raw-only 中最终错误姿态 comp > 精确 GT 为 696/712（97.8%）；精确 GT > 最终错误姿态仅 16/712（2.2%）/ sel 11/712（1.5%）。不能说这是搜索失败占比；search 分用默认 sg=.15 而非 Stage1 .20/.12，未做全阶段搜索审计。`c91d` 是精确 GT 更高但被漏掉的例子，同时 raw 非 GT 姿态 comp .02815 也高于 ours .02519。
- **raw 机制**：raw 匹配特征来自 ZoeDepth 派生 FCGF（不是完全不用单目深度），但位姿用 2D-3D 对应 + PnP-RANSAC，不直接把源单目深度 3D 点云与 target 对齐；ours D4/D5 直接对齐源 DA3 3D 结构点云，对 DA3 尺度/形状误差更敏感。两者 RR 定义与阈值一致，不能归因于评测宽松。
**建议**（仅诊断，不在本轮改方法）：下一步先做相机链/统计口径闭环、搜索与候选审计、受控源深度替换及原始观测 cloud vs 填充结构场的几何机制检查；若重启分支，优先探索将源深度尺度作为待估计量（连续/无训练/无硬门控），并用对照拆开对应/候选新增与深度处理收益；不再在 D4 权重上盲调。
'''))
nb['cells']=cells
nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
nbf.write(nb,ROOT/'idea-stage/pilots/7scenes_failure_diag_20261218.ipynb')
print('notebook written')
