"""Build the cloud-side re-annotation tools for E13.

1) e13_annotate_cloud.ipynb — plotly FigureWidget with orbital rotation inside
   Jupyter: click a cloud point to add a 3D keypoint, toggle edge mode to
   connect two keypoints, export JSON with 3D points + edges + the GT camera and
   the 2D projection under that camera.
2) annotate_mit76_cloud3d.html — the same, as a standalone page (plotly bundle
   reused from annotate_mit76_orbit.html), for use outside Jupyter.
"""
import json
import re

import nbformat as nbf
import numpy as np

d = np.load('idea-stage/pilots/e5v4/0.npz', allow_pickle=True)
cloud = d['cloud'].astype(float)
K, T = d['K'], d['T']

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = []
cells.append(md("""# E13 · 点云侧重标注（orbital 旋转 + 点选）

用法：
1. 运行下面的 cell，出现 3D 点云（颜色=从图像相机看的深度）。拖动旋转、滚轮缩放。
2. **点选一个云点** = 添加一个 3D 关键点（红色，带编号）。点不中就把视角放大。
3. 打开「连边模式」，依次点两个关键点（红点或云点均可）→ 连一条边。
4. 「导出 JSON」写出 `mit76_cloud3d_annotation.json`：
   - `cloud3d.points`：3D 关键点（x,y,z + 云点索引）
   - `cloud3d.edges`：关键点之间的边
   - `camera.K/T`：GT 相机
   - `cloud2d_proj`：同一批点在 GT 相机下的 2D 投影（用于和图像侧同口径对比）

建议标注的元素（与图像侧一致）：两个垃圾桶顶部矩形（左桶、套黑袋的右桶）、桶身可见边、
踢脚线/墙转角/门框上的关键折点。每个矩形 4 个角点 + 4 条边。
"""))

cells.append(code("""import os, sys, json
ROOT = '/home/data/return/paper_exam/FreeReg'
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display

d = np.load('idea-stage/pilots/e5v4/0.npz', allow_pickle=True)
cloud = d['cloud'].astype(float); K, T = d['K'], d['T']; img = d['image']
R, t = T[:3, :3], T[:3, 3]
depth = (cloud @ R.T + t)[:, 2]
print('cloud', cloud.shape, 'depth range', round(depth.min(), 2), round(depth.max(), 2))

S = {'pts': [], 'edges': [], 'pending': None, 'mode': False}

fig = go.FigureWidget()
fig.add_trace(go.Scatter3d(
    x=cloud[:, 0], y=cloud[:, 1], z=cloud[:, 2], mode='markers',
    marker=dict(size=2.2, color=depth, colorscale='Viridis',
                colorbar=dict(title='depth (m)', thickness=12)),
    name='cloud', hoverinfo='none'))
fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode='markers+text',
                           marker=dict(size=6, color='#ff2d55'),
                           text=[], textposition='top center',
                           textfont=dict(color='yellow', size=10), name='keypoints'))
fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode='lines',
                           line=dict(color='#00e5ff', width=5), name='edges'))
fig.update_layout(scene=dict(aspectmode='data', xaxis_title='x', yaxis_title='y', zaxis_title='z'),
                  height=680, margin=dict(l=0, r=0, t=0, b=0),
                  legend=dict(x=0, y=1))
display(fig)
"""))

cells.append(code("""status = widgets.Label(value='就绪：点一个云点开始')
btn_mode = widgets.ToggleButton(value=False, description='连边模式: 关')
btn_undo = widgets.Button(description='撤销')
btn_clear = widgets.Button(description='清空')
btn_export = widgets.Button(description='导出 JSON')
out = widgets.Output()

def refresh():
    idx = S['pts']
    fig.data[1].x = [cloud[i, 0] for i in idx]
    fig.data[1].y = [cloud[i, 1] for i in idx]
    fig.data[1].z = [cloud[i, 2] for i in idx]
    fig.data[1].text = [str(k) for k in range(len(idx))]
    ex, ey, ez = [], [], []
    for a, b in S['edges']:
        for k in (a, b):
            ex.append(cloud[S['pts'][k], 0]); ey.append(cloud[S['pts'][k], 1]); ez.append(cloud[S['pts'][k], 2])
        ex.append(None); ey.append(None); ez.append(None)
    fig.data[2].x = ex; fig.data[2].y = ey; fig.data[2].z = ez

def add_point(ci):
    if ci in S['pts']:
        return S['pts'].index(ci)
    S['pts'].append(ci)
    refresh()
    return len(S['pts']) - 1

def on_cloud(trace, points, selector):
    if not points.point_inds:
        return
    ci = int(points.point_inds[0])
    if S['mode']:
        k = add_point(ci)
        if S['pending'] is None:
            S['pending'] = k
            status.value = f'连边: 第一个点 {k}，再点一个'
        else:
            if S['pending'] != k:
                S['edges'].append((S['pending'], k))
            S['pending'] = None
            status.value = '已连边'
    else:
        k = add_point(ci)
        status.value = f'添加关键点 {k}（云点 {ci}）'

def on_marker(trace, points, selector):
    if not points.point_inds:
        return
    k = int(points.point_inds[0])
    if S['mode']:
        if S['pending'] is None:
            S['pending'] = k
            status.value = f'连边: 第一个点 {k}'
        else:
            if S['pending'] != k:
                S['edges'].append((S['pending'], k))
            S['pending'] = None
            status.value = '已连边'
    else:
        status.value = f'已有关键点 {k}'

fig.data[0].on_click(on_cloud)
fig.data[1].on_click(on_marker)

def toggle(b):
    S['mode'] = b['new']; S['pending'] = None
    btn_mode.description = f"连边模式: {'开' if S['mode'] else '关'}"

def undo(b):
    if S['edges']:
        S['edges'].pop()
    elif S['pts']:
        S['pts'].pop()
    S['pending'] = None
    refresh(); status.value = '撤销一步'

def clear(b):
    S['pts'] = []; S['edges'] = []; S['pending'] = None
    refresh(); status.value = '已清空'

def export(b):
    pts3 = cloud[S['pts']] if S['pts'] else np.zeros((0, 3))
    if len(pts3):
        Yc = pts3 @ R.T + t
        u = K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2]
        v = K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]
    else:
        u = v = np.zeros(0)
    data = {
        'cloud3d': {
            'points': [dict(x=float(cloud[i, 0]), y=float(cloud[i, 1]), z=float(cloud[i, 2]), i=int(i))
                       for i in S['pts']],
            'edges': [list(map(int, e)) for e in S['edges']]},
        'camera': {'K': K.tolist(), 'T': T.tolist()},
        'cloud2d_proj': [dict(x=float(a), y=float(bb)) for a, bb in zip(u, v)]}
    json.dump(data, open('mit76_cloud3d_annotation.json', 'w'), indent=2)
    with out:
        out.clear_output()
        print('written mit76_cloud3d_annotation.json',
              f"points={len(S['pts'])} edges={len(S['edges'])}")
        print(json.dumps(data['cloud2d_proj'], indent=1)[:800])

btn_mode.observe(toggle, names='value')
btn_undo.on_click(undo); btn_clear.on_click(clear); btn_export.on_click(export)
display(widgets.HBox([btn_mode, btn_undo, btn_clear, btn_export]), status, out)
"""))

cells.append(md("""## 导出自检

把导出的关键点用 GT 相机投到图像上，确认位置与图像侧的结构一致。
"""))
cells.append(code("""import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import os
if os.path.exists('mit76_cloud3d_annotation.json'):
    ann = json.load(open('mit76_cloud3d_annotation.json'))
    P = np.array([[p['x'], p['y']] for p in ann['cloud2d_proj']])
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(img); ax.axis('off')
    for a, b in ann['cloud3d']['edges']:
        ax.plot([P[a, 0], P[b, 0]], [P[a, 1], P[b, 1]], '-', color='#00e5ff', lw=1.6)
    for k, p in enumerate(P):
        ax.plot(p[0], p[1], 'o', ms=6, mfc='#ff2d55', mec='white')
        ax.text(p[0] + 5, p[1] - 5, str(k), color='yellow', fontsize=9)
    ax.set_title('cloud-side annotation projected with the GT camera')
    plt.tight_layout(); plt.show()
else:
    print('先完成标注并点「导出 JSON」；文件存在后重跑本 cell 显示投影自检')
"""))

nb['cells'] = cells
nbf.write(nb, 'e13_annotate_cloud.ipynb')
print('notebook written')

# ---------------- standalone HTML fallback ----------------
old = open('idea-stage/pilots/annotate_mit76_orbit.html').read()
i = old.find('<script>')
j = old.find('</script>', i)
plotly = old[i:j + len('</script>')]

R, t = T[:3, :3], T[:3, 3]
depth = (cloud @ R.T + t)[:, 2]
cloud_r = np.round(cloud, 3).tolist()
depth_r = np.round(depth, 3).tolist()
Rr = np.round(R, 4).tolist(); tr = np.round(t, 4).tolist()
Kr = np.round(K, 4).tolist()

html = f'''<!doctype html><html><head><meta charset="utf-8"><title>mit76 cloud 3D annotate</title>
{plotly}
<style>
body{{font-family:system-ui,Arial;background:#111;color:#eee;margin:12px}}
#p3d{{width:900px;height:650px}}
button{{margin:3px;padding:6px 10px;border-radius:6px;border:1px solid #555;background:#2a2a2a;color:#eee;cursor:pointer}}
button.on{{background:#0a6}}
textarea{{width:100%;height:150px;background:#0d0d0d;color:#9f9;border:1px solid #333}}
#status{{color:#ffd400;font-family:monospace}}
</style></head><body>
<h2>mit76 点云 3D 重标注</h2>
<p>拖动=轨道旋转，滚轮=缩放。<b>单击云点</b>=添加 3D 关键点；打开“连边模式”后依次点两个点连边。</p>
<p id="status">就绪</p>
<button id="mode" onclick="toggleMode()">连边模式: 关</button>
<button onclick="undo()">撤销</button><button onclick="clearAll()">清空</button>
<button onclick="exportJSON()">导出 JSON</button>
<div id="p3d"></div>
<textarea id="out" readonly></textarea>
<script>
const CLOUD={json.dumps(cloud_r)};
const DEPTH={json.dumps(depth_r)};
const K={json.dumps(Kr)}, R={json.dumps(Rr)}, TT={json.dumps(tr)};
const S={{pts:[],edges:[],pending:null,mode:false}};
function status(t){{document.getElementById('status').textContent=t;}}
const trace0={{x:CLOUD.map(p=>p[0]),y:CLOUD.map(p=>p[1]),z:CLOUD.map(p=>p[2]),mode:'markers',
  type:'scatter3d',marker:{{size:2,color:DEPTH,colorscale:'Viridis',colorbar:{{title:'depth (m)'}}}},hoverinfo:'none'}};
function markers(){{return {{x:S.pts.map(i=>CLOUD[i][0]),y:S.pts.map(i=>CLOUD[i][1]),z:S.pts.map(i=>CLOUD[i][2]),
  mode:'markers+text',type:'scatter3d',marker:{{size:5,color:'#ff2d55'}},
  text:S.pts.map((_,k)=>String(k)),textposition:'top center',hoverinfo:'none'}};}}
function edgeTrace(){{const x=[],y=[],z=[];for(const [a,b] of S.edges){{for(const k of [a,b]){{const p=CLOUD[S.pts[k]];x.push(p[0]);y.push(p[1]);z.push(p[2]);}}x.push(null);y.push(null);z.push(null);}}
  return {{x,y,z,mode:'lines',type:'scatter3d',line:{{color:'#00e5ff',width:5}},hoverinfo:'none'}};}}
function redraw(){{return Plotly.react('p3d',[trace0,markers(),edgeTrace()],
  {{scene:{{aspectmode:'data',xaxis:{{title:'x'}},yaxis:{{title:'y'}},zaxis:{{title:'z'}}}},margin:{{l:0,r:0,t:0,b:0}}}});}}
function bindClick(){{
  const gd=document.getElementById('p3d');
  if(window._bound||!gd||!gd.on) return; window._bound=true;
  gd.on('plotly_click',e=>{{
  const pt=e.points[0]; if(!pt) return;
  let ci=-1;
  if(pt.curveNumber===0) ci=pt.pointIndex;
  else if(pt.curveNumber===1) ci=S.pts[pt.pointIndex];
  if(ci<0) return;
  if(S.mode){{
    let k=S.pts.indexOf(ci); if(k<0){{S.pts.push(ci);k=S.pts.length-1;}}
    if(S.pending===null){{S.pending=k;status('连边: 第一个点 '+k);}}
    else{{if(S.pending!==k)S.edges.push([S.pending,k]);S.pending=null;status('已连边');}}
  }} else {{
    if(!S.pts.includes(ci))S.pts.push(ci);
    status('添加关键点 '+(S.pts.length-1));
  }}
  redraw();
  }});
}}
redraw().then(bindClick);
function toggleMode(){{S.mode=!S.mode;S.pending=null;document.getElementById('mode').textContent='连边模式: '+(S.mode?'开':'关');document.getElementById('mode').className=S.mode?'on':'';}}
function undo(){{if(S.edges.length)S.edges.pop();else S.pts.pop();S.pending=null;redraw();status('撤销');}}
function clearAll(){{S.pts=[];S.edges=[];S.pending=null;redraw();status('清空');}}
function project(p){{const x=K[0][0]*p[0]+K[0][1]*p[1]+K[0][2]*p[2];const y=K[1][0]*p[0]+K[1][1]*p[1]+K[1][2]*p[2];const z=K[2][0]*p[0]+K[2][1]*p[1]+K[2][2]*p[2];return [x/z,y/z];}}
function worldToCam(p){{return [R[0][0]*p[0]+R[0][1]*p[1]+R[0][2]*p[2]+TT[0],
                                  R[1][0]*p[0]+R[1][1]*p[1]+R[1][2]*p[2]+TT[1],
                                  R[2][0]*p[0]+R[2][1]*p[1]+R[2][2]*p[2]+TT[2]];}}
function exportJSON(){{
  const proj=S.pts.map(i=>{{const uv=project(worldToCam(CLOUD[i]));return {{x:uv[0],y:uv[1]}};}});
  const data={{cloud3d:{{points:S.pts.map(i=>({{x:CLOUD[i][0],y:CLOUD[i][1],z:CLOUD[i][2],i}})),edges:S.edges}},
               camera:{{K,R,T:TT}},cloud2d_proj:proj}};
  const s=JSON.stringify(data,null,2); document.getElementById('out').value=s;
  const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([s],{{type:'application/json'}}));
  a.download='mit76_cloud3d_annotation.json'; a.click();
  status('已导出 points='+S.pts.length+' edges='+S.edges.length);
}}
</script>
<script>
/* attach the plotly handlers after the div is ready */
setTimeout(()=>{{const gd=document.getElementById('p3d');}},0);
</script>
</body></html>'''
open('annotate_mit76_cloud3d.html', 'w').write(html)
print('html written', len(html))
