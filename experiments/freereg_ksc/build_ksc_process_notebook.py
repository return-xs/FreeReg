"""Build and execute KSC minimal pipeline visualization notebook (Plotly)."""
import json, sys
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
ROOT=Path('/home/data/return/paper_exam/FreeReg')
OUT=ROOT/'idea-stage/KSC_PROCESS_VIS.ipynb'
nb=nbf.v4.new_notebook(); cells=[]
cells.append(nbf.v4.new_markdown_cell("""# KSC-TF minimal pipeline visualization (2026-12-23)

Training-free minimal prototype on existing D1–D3 structural caches:
1. **Stage 0 KSF**: voxel-aggregated key-structure tokens with weight/normal/uncertainty, spatial relations; full 2629-pair token-overlap vs GT wfrac10 validation.
2. **Stage 1 D4-KSC → D5-KSC**: single constraint-growing hypothesis tree (triangle token invariants + Umeyama, legal SE(3), fixed beam) → unified fixed-denominator continuous MAP score (token + structural point factors).
3. Visuals per selected 7Scenes pair: source/target structure fields + tokens + relations; alignment after selected pose KSC vs GT (GT only offline visualization reference, never used in inference).

**Honest note**: this is a minimal feasibility prototype (voxel token budget 16, triangle seed beam 32), not tuned final method; full 2629 results reported below."""))
cells.append(nbf.v4.new_code_cell("""import json,sys,numpy as np
from pathlib import Path
import plotly.graph_objects as go
import plotly.io as pio
from PIL import Image
from plotly.subplots import make_subplots
pio.renderers.default='plotly_mimetype'
ROOT=Path('/home/data/return/paper_exam/FreeReg'); sys.path.insert(0,str(ROOT))
from experiments.freereg_ksc import ksc_common as K
from experiments.freereg_coarsepose.thresholdfree_features import local_features, plane_mixture, continuous_edge_field
K7=np.array([[585.,0,320.],[0,585.,240.],[0,0,1.]])
def d3_edges(D,stride=2):
    ft=local_features(np.asarray(D,dtype=np.float32),K7,stride=stride)
    mix=plane_mixture(ft); e=continuous_edge_field(ft,mix)['edge_score']
    return e, ft['vc']
def project_pts(X,T_c2i=K7):
    Z=X@T_c2i[:3,:3].T+T_c2i[:3,3] if T_c2i.shape==(4,4) else X
    z=Z[:,2]; ok=z>0.05
    u=np.full(len(Z),np.nan); v=np.full(len(Z),np.nan)
    u[ok]=K7[0,0]*Z[ok,0]/z[ok]+K7[0,2]; v[ok]=K7[1,1]*Z[ok,1]/z[ok]+K7[1,2]
    ok &= (u>=0)&(u<640)&(v>=0)&(v<480)
    return u,v,ok
from scipy.spatial.transform import Rotation as Rot
man={p['pair_id']:p for p in json.load(open(ROOT/'output/freereg_coarsepose/manifests/7scenes_test_matchable_overlap50.json'))['pairs']}
D=json.load(open(ROOT/'output/freereg_ksc/minimal_full2629_v5.json'))
S0=json.load(open(ROOT/'output/freereg_ksc/stage0_full2629.json'))
by={r['pair_id']:r for r in D['rows']}
print('minimal full2629 macro', {k:round(D['summary'][k],4) if isinstance(D['summary'].get(k),(int,float)) else D['summary'].get(k) for k in ['RR','RRE_mean','RTE_mean','bad_pose']})
print('stage0 n',S0['summary']['n'],'token_overlap vs GT wfrac corr',round(S0['summary']['corr_token_overlap_vs_gt_wfrac10'],3),'vs oursRR',round(S0['summary']['corr_token_overlap_vs_ours_RR'],3))
SEL=['pair_c91d4984432b707a10e2ba56','pair_55d58e2b3d7148e951dbb0a9','pair_698034788292ca6efe14467b','pair_be727188231b449cb025af91','pair_cf3b829139d15150eaf92128','pair_0b88beee9b95a9b70944da30']
SEL=[p for p in SEL if p in man]
print('selected',SEL)
"""))
cells.append(nbf.v4.new_code_cell("""def edges_from_rel(tok, max_edges=10):
    rel=K.token_relations(tok); order=np.argsort(rel['dist'])[:max_edges]
    xs=[];ys=[];zs=[]
    for q in order:
        i,j=rel['i'][q],rel['j'][q]
        a,b=tok['C'][i],tok['C'][j]
        xs += [a[0],b[0],None]; ys += [a[1],b[1],None]; zs += [a[2],b[2],None]
    return xs,ys,zs
def token_trace(tok,name,color):
    return go.Scatter3d(x=tok['C'][:,0],y=tok['C'][:,1],z=tok['C'][:,2],mode='markers',
        marker=dict(size=4+5*tok['mass']/max(tok['mass'].max(),1e-9),color=color,opacity=.9),
        name=name,hovertemplate='token %{text}<br>%{x:.2f},%{y:.2f},%{z:.2f}<extra></extra>',
        text=[f'{i} m={tok["mass"][i]:.2f}' for i in range(len(tok['C']))])
def field3d(name,P,N,w):
    Ps=P[::max(1,len(P)//500)]
    return go.Scatter3d(x=Ps[:,0],y=Ps[:,1],z=Ps[:,2],mode='markers',
        marker=dict(size=1.8,color=w[::max(1,len(w)//500)] if len(w)==len(P) else np.ones(len(Ps)),colorscale='Viridis',showscale=True,colorbar=dict(title='w')),
        name=name,hovertemplate='%{x:.2f},%{y:.2f},%{z:.2f}<extra></extra>')
def plane_traces(P,w,tok,color_prefix):
    K7=np.array([[585.,0,320.],[0,585.,240.],[0,0,1.]])
    z=P[:,2]; ok=z>0.05; P=P[ok]; w=w[ok]
    u=K7[0,0]*P[:,0]/P[:,2]+K7[0,2]; v=K7[1,1]*P[:,1]/P[:,2]+K7[1,2]
    step=max(1,len(P)//450)
    tr=[go.Scatter(x=u[::step],y=v[::step],mode='markers',
        marker=dict(size=4,color=w[::step],colorscale='Viridis',showscale=True,colorbar=dict(title='w',len=.45)),
        name=color_prefix+' structure field (image plane)',
        hovertemplate='u=%{x:.0f}, v=%{y:.0f}, w=%{marker.color:.2f}<extra></extra>')]
    C=tok['C']; zt=C[:,2]; okt=zt>0.05
    if okt.any():
        ut=K7[0,0]*C[okt,0]/C[okt,2]+K7[0,2]; vt=K7[1,1]*C[okt,1]/C[okt,2]+K7[1,2]
        tr.append(go.Scatter(x=ut,y=vt,mode='markers+text',
            marker=dict(size=7,color='red' if 'src' in color_prefix else 'blue',symbol='diamond'),
            text=[str(i) for i in np.where(okt)[0]],textposition='top center',
            name=color_prefix+' KSF tokens (image plane)'))
        rel=K.token_relations(tok); order=np.argsort(rel['dist'])[:10]
        xs=[];ys=[]
        for q in order:
            a,b=tok['C'][rel['i'][q]],tok['C'][rel['j'][q]]
            if a[2]>0.05 and b[2]>0.05:
                xs += [K7[0,0]*a[0]/a[2]+K7[0,2], K7[0,0]*b[0]/b[2]+K7[0,2], None]
                ys += [K7[1,1]*a[1]/a[2]+K7[1,2], K7[1,1]*b[1]/b[2]+K7[1,2], None]
        if xs:
            tr.append(go.Scatter(x=xs,y=ys,mode='lines',line=dict(color='rgba(180,50,50,.4)',width=1.5),
                                 name=color_prefix+' token relations (image plane)'))
    return tr

from plotly.subplots import make_subplots
for pid in SEL:
    r=by[pid]; row=man[pid]; sc,tc=K.load_pair_cache(row)
    ts=K.extract_ksf_tokens(sc); tt=K.extract_ksf_tokens(tc)
    T=np.asarray(r['T'],float)
    Rs=np.asarray(row['source_pose'],float); Rt=np.asarray(row['target_pose'],float)
    T_gt_img2cloud=np.linalg.inv(np.linalg.inv(Rs)@Rt)
    fig=go.Figure()
    fig.add_trace(field3d('source structure P_s (wP)',sc['P'],sc['NP'],sc['wP']))
    fig.add_trace(field3d('target structure Q (wP)',tc['P'],tc['NP'],tc['wP']))
    fig.add_trace(token_trace(ts,'source KSF tokens','red'))
    fig.add_trace(token_trace(tt,'target KSF tokens','blue'))
    xs,ys,zs=edges_from_rel(ts); fig.add_trace(go.Scatter3d(x=xs,y=ys,z=zs,mode='lines',line=dict(color='rgba(200,50,50,.35)',width=2),name='source token relations'))
    xs,ys,zs=edges_from_rel(tt); fig.add_trace(go.Scatter3d(x=xs,y=ys,z=zs,mode='lines',line=dict(color='rgba(50,100,200,.35)',width=2),name='target token relations'))
    fig.update_layout(title=f'{pid[:18]} {row["scene"]} — Stage0 KSF tokens/relations; token_n={r["token_n_src"]}/{r["token_n_tgt"]}',
        scene=dict(aspectmode='data'),legend=dict(x=0,y=1),height=560)
    fig.show()
    # Image-plane structural field + tokens/relations (source and target camera planes)
    fp=make_subplots(rows=1,cols=2,subplot_titles=['source camera image plane (RGB/DA3 grid)','target camera image plane (pcd grid)'])
    for tr in plane_traces(sc['P'],sc['wP'],ts,'src'):
        tr.showlegend=True; fp.add_trace(tr,row=1,col=1)
    for tr in plane_traces(tc['P'],tc['wP'],tt,'tgt'):
        tr.showlegend=True; fp.add_trace(tr,row=1,col=2)
    fp.update_xaxes(title_text='u (px)',row=1,col=1); fp.update_yaxes(title_text='v (px)',autorange='reversed',row=1,col=1)
    fp.update_xaxes(title_text='u (px)',row=1,col=2); fp.update_yaxes(title_text='v (px)',autorange='reversed',row=1,col=2)
    fp.update_layout(title=f'{pid[:18]} {row["scene"]} — KSF structure field in image plane',height=480)
    fp.show()
    # --- rendered image-plane format like 7scenes_failure_diag: RGB + projections, D3 heatmaps ---
    rgb=np.array(Image.open(row['source_rgb']).convert('RGB'))
    fr=go.Figure(); fr.add_trace(go.Image(z=rgb[::2,::2]))
    # source KSF field/tokens projected natively; target structure under GT/KSC cloud->img
    us,vs_,oks=project_pts(sc['P']); idxs=np.where(oks)[0][::5]
    fr.add_trace(go.Scatter(x=us[idxs]/2,y=vs_[idxs]/2,mode='markers',marker=dict(size=2,color=sc['wP'][idxs],colorscale='Viridis',opacity=.45,showscale=False),name='source KSF field (native projection)'))
    for Tci,col,name in [(T_gt_img2cloud,'lime','GT cloud→img'),(T,'red','KSC selected cloud→img')]:
        # Tci is image->cloud; inverse cloud->image
        uq,vq,okq=project_pts(tc['P'],np.linalg.inv(Tci)); iq=np.where(okq)[0][::6]
        fr.add_trace(go.Scatter(x=uq[iq]/2,y=vq[iq]/2,mode='markers',marker=dict(size=2.5,color=col,opacity=.55),name=name))
    fr.update_layout(title=f'{pid[:18]} {row["scene"]} — source RGB + KSF/source field + target structure projection (GT lime / KSC red); KSC RR={r["metrics_offline"].get("RR")}, RRE={r["metrics_offline"].get("RRE"):.1f}°, RTE={r["metrics_offline"].get("RTE"):.3f}m',width=820,height=600,margin=dict(l=10,r=10,t=45,b=10))
    fr.update_xaxes(range=[0,320],showgrid=False); fr.update_yaxes(range=[240,0],scaleanchor='x',showgrid=False)
    fr.show()
    # D3 continuous structure edge maps on source DA3 depth and target rendered depth + native KSF tokens
    Ds=np.load(ROOT/f'output/freereg_coarsepose/7scenes/da3/{row["image_file"].replace(".png",".npy")}')
    Dt=np.load(ROOT/f'output/freereg_coarsepose/7scenes/target_depth/{row["cloud_file"].replace(".npy",".depth.npy")}')
    es,vss=d3_edges(Ds,2); et,vtt=d3_edges(Dt,2)
    fe=make_subplots(rows=1,cols=2,subplot_titles=['Source D3 structure edge (DA3 depth, stride2)','Target D3 structure edge (rendered depth, stride2)'])
    fe.add_trace(go.Heatmap(z=np.round(np.where(vss,es,np.nan),3),zmin=0,zmax=1,colorscale='Inferno',x=np.arange(es.shape[1])*2,y=np.arange(es.shape[0])*2,colorbar=dict(title='D3 edge',x=.46,len=.9),name='source D3'),row=1,col=1)
    fe.add_trace(go.Heatmap(z=np.round(np.where(vtt,et,np.nan),3),zmin=0,zmax=1,colorscale='Inferno',x=np.arange(et.shape[1])*2,y=np.arange(et.shape[0])*2,colorbar=dict(title='D3 edge',x=1.0,len=.9),name='target D3'),row=1,col=2)
    for tok,col,rr,cc in [(ts,'white',1,1),(tt,'cyan',1,2)]:
        cu,cv,cko=project_pts(tok['C']); ii=np.where(cko)[0]
        fe.add_trace(go.Scatter(x=cu[ii],y=cv[ii],mode='markers+text',marker=dict(size=7,color=col,symbol='diamond',line=dict(color='black',width=.6)),text=[str(i) for i in ii],textposition='top center',textfont=dict(size=8,color=col),name='KSF tokens'),row=rr,col=cc)
    fe.update_xaxes(showgrid=False,title_text='x (px)'); fe.update_yaxes(showgrid=False,autorange='reversed',title_text='y (px)')
    fe.update_layout(title=f'{pid[:18]} {row["scene"]} — rendered D1–D3 structural edge field + KSF tokens (native source/target image planes)',height=430)
    fe.show()
    # alignment figure: in target camera frame
    St=sc['P'] @ T[:3,:3].T + T[:3,3]
    Sgt=sc['P'] @ T_gt_img2cloud[:3,:3].T + T_gt_img2cloud[:3,3]
    step=max(1,len(tc['P'])//500)
    fa=go.Figure()
    fa.add_trace(go.Scatter3d(x=tc['P'][::step,0],y=tc['P'][::step,1],z=tc['P'][::step,2],mode='markers',marker=dict(size=1.8,color='gray'),name='target Q'))
    fa.add_trace(go.Scatter3d(x=St[::step,0],y=St[::step,1],z=St[::step,2],mode='markers',marker=dict(size=1.8,color='red'),name='source P_s under KSC pose'))
    fa.add_trace(go.Scatter3d(x=Sgt[::step,0],y=Sgt[::step,1],z=Sgt[::step,2],mode='markers',marker=dict(size=1.8,color='green',opacity=.45),name='source P_s under GT (offline ref)'))
    m=r['metrics_offline']
    fa.update_layout(title=f'{pid[:18]} alignment — KSC RR={m.get("RR")} RRE={m.get("RRE")}° RTE={m.get("RTE")}m bad={m.get("bad_pose")}; D4 cand={r["candidates_n"]}',
        scene=dict(aspectmode='data'),legend=dict(x=0,y=1),height=560)
    fa.show()
"""))
cells.append(nbf.v4.new_markdown_cell("""## Notes
- Full 2629-pair minimal KSC result (v5, all token triples + D4 beam ranked by unified point structural likelihood) is still weak (RR .0484, RRE 28.31°, RTE .515m): the naive voxel-token/triangle-invariant seed is a feasibility demonstration; it is not evidence that KSC mechanism works or fails broadly.
- Stage0 full 2629 tokens are extractable without GT and token overlap correlates with GT wfrac10 (.564) and ours RR (.329), but voxel tokenization loses structure-level details; this motivates keeping the unified KSF/D4-KSC/D5-KSC architecture and improving constraint/token observation rather than branching by phenotype.
- All GT overlays here are offline visualization only; GT never enters tokenization, D4 candidates, or D5 selection."""))
nb.cells=cells
b=ROOT/'experiments/freereg_ksc/build_ksc_process_notebook.py'
OUT.parent.mkdir(parents=True,exist_ok=True)
nbf.write(nb,str(OUT))
NotebookClient(nb,timeout=240,kernel_name='python3').execute()
nbf.write(nb,str(OUT))
print('wrote',OUT)
