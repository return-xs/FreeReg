"""Build the orbit-annotatable page: 3D cloud coloured by rendered depth + RGB."""
import base64
import json
import re

import numpy as np

OLD = 'idea-stage/pilots/annotate_mit76_orbit.html'
OUT = 'idea-stage/pilots/annotate_mit76_orbit.html'
NPZ = 'idea-stage/pilots/e5v3/0.npz'

old = open(OLD).read()
# plotly bundle = first <script> ... </script>
i = old.find('<script>')
j = old.find('</script>', i)
plotly = old[i:j + len('</script>')]
# original RGB image embedded as BG[0]
m = re.search(r'const IMG="(data:image/jpeg;base64,[^"]+)"', old)
img_uri = m.group(1)

d = np.load(NPZ, allow_pickle=True)
cloud = d['cloud'].astype(float)
K, T = d['K'], d['T']
R = T[:3, :3]
C = -R.T @ T[:3, 3]
up = -R[1, :]
up = up / np.linalg.norm(up)
c0 = cloud.mean(0)
depth = (cloud @ R.T + T[:3, 3])[:, 2]
cloud_r = np.round(cloud, 3).tolist()
depth_r = np.round(depth, 3).tolist()

html = f'''<!doctype html><html><head><meta charset="utf-8"><title>mit_76 annotate (orbit)</title>
{plotly}
<style>
body{{font-family:system-ui,Arial;background:#111;color:#eee;margin:16px}}
.wrap{{display:flex;gap:16px;flex-wrap:wrap}}
.panel{{background:#1b1b1b;padding:10px;border-radius:8px}}
canvas{{border:1px solid #444;cursor:crosshair;display:block;max-width:100%}}
button{{margin:2px;padding:5px 10px;border-radius:5px;border:1px solid #555;background:#2a2a2a;color:#eee;cursor:pointer}}
button.on{{background:#0a6}}
textarea{{width:100%;height:110px;background:#0d0d0d;color:#9f9;border:1px solid #333}}
small{{color:#aaa}}
#status{{color:#ffd400;font-family:monospace}}
</style></head><body>
<h2>mit_76：图像（2D）+ 点云（3D，按深度着色，可轨道旋转）</h2>
<p><small>点云颜色=从图像相机看过去的渲染深度（米，色条）。左键拖动=轨道旋转，滚轮缩放。
<b>单击云上的点</b>=添加 3D 关键点（红色，带编号）；打开“连边模式”后依次点两个 3D 点连边。
点云初始视角=图像相机视角（可按“回到图像视角”恢复）。</small></p>
<p id="status">就绪：点击云点试试</p>
<div class="wrap">
  <div class="panel"><h3>图像</h3><canvas id="c0" width="640" height="480"></canvas></div>
  <div class="panel"><h3>点云（深度着色）</h3><div id="p3d" style="width:760px;height:560px"></div></div>
</div>
<div class="panel" style="margin-top:12px">
  <button onclick="undo(0)">撤销(图像)</button><button onclick="clearAll(0)">清空(图像)</button>
  <button id="edgebtn" onclick="toggleEdge()">连边模式(3D): 关</button>
  <button onclick="undo3()">撤销(3D)</button><button onclick="clear3()">清空(3D)</button>
  <button onclick="resetView()">回到图像视角</button>
  <button onclick="exportJSON()">Export JSON</button><button onclick="copyJSON()">Copy JSON</button>
  <div><textarea id="out" readonly></textarea></div>
</div>
<script>
const IMG="{img_uri}";
const CLOUD={json.dumps(cloud_r)};
const DEPTH={json.dumps(depth_r)};
const CAM0={json.dumps(dict(eye=(C-c0).round(4).tolist(), center=np.round(c0,4).tolist(), up=up.round(4).tolist()))};
const img=new Image(); img.src=IMG;
const S2={{points:[],edges:[]}}, pending={{i:null}};
const S3={{points:[],edges:[]}}; let edgeMode=false, last3=null;
function status(t){{document.getElementById('status').textContent=t;}}
function draw2(){{const cv=document.getElementById('c0'),ctx=cv.getContext('2d');
  ctx.clearRect(0,0,cv.width,cv.height); if(img.complete)ctx.drawImage(img,0,0,cv.width,cv.height);
  ctx.strokeStyle='#00e5ff';ctx.lineWidth=2;
  S2.edges.forEach(([a,b])=>{{const p=S2.points[a],q=S2.points[b];if(p&&q){{ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();}}}});
  S2.points.forEach((p,i)=>{{ctx.beginPath();ctx.arc(p.x,p.y,5,0,7);ctx.fillStyle=(pending.i===i)?'#ffd400':'#ff2d55';ctx.fill();
    ctx.fillStyle='#fff';ctx.font='12px monospace';ctx.fillText(i,p.x+7,p.y-7);}});}}
img.onload=draw2;
const cv=document.getElementById('c0');
cv.addEventListener('contextmenu',e=>{{e.preventDefault();const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
 let best=-1,bd=1e9;S2.points.forEach((p,i)=>{{const d=(p.x-x)**2+(p.y-y)**2;if(d<bd){{bd=d;best=i;}}}});
 if(best>=0&&bd<400){{S2.points.splice(best,1);S2.edges=S2.edges.filter(([a,b])=>a!==best&&b!==best).map(([a,b])=>[a>best?a-1:a,b>best?b-1:b]);draw2();}}}});
cv.addEventListener('click',e=>{{const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
 let best=-1,bd=1e9;S2.points.forEach((p,i)=>{{const d=(p.x-x)**2+(p.y-y)**2;if(d<bd){{bd=d;best=i;}}}});
 if(bd<100){{if(pending.i===null)pending.i=best;else if(pending.i!==best){{S2.edges.push([pending.i,best]);pending.i=null;}}}}else{{S2.points.push({{x,y}});}}
 draw2();}});
function undo(k){{if(S2.edges.length)S2.edges.pop();else S2.points.pop();draw2();}}
function clearAll(k){{S2.points=[];S2.edges=[];pending.i=null;draw2();}}
function undo3(){{if(S3.edges.length)S3.edges.pop();else S3.points.pop();syncAnnot();}}
function clear3(){{S3.points=[];S3.edges=[];last3=null;syncAnnot();}}
function toggleEdge(){{edgeMode=!edgeMode;const b=document.getElementById('edgebtn');
 b.textContent='连边模式(3D): '+(edgeMode?'开':'关'); b.classList.toggle('on',edgeMode); last3=null;}}
function resetView(){{Plotly.relayout('p3d',{{'scene.camera':{{eye:CAM0.eye,center:CAM0.center,up:CAM0.up}}}}); status('已回到图像相机视角');}}
const cloudTrace={{type:'scatter3d',mode:'markers',x:CLOUD.map(p=>p[0]),y:CLOUD.map(p=>p[1]),z:CLOUD.map(p=>p[2]),
  marker:{{size:2.6,color:DEPTH,colorscale:'Turbo',opacity:0.95,showscale:true,
    colorbar:{{title:{{text:'depth (m)'}},len:0.6,x:1.02,thickness:12}}}},
  hovertemplate:'<extra></extra>',hoverlabel:{{bgcolor:'rgba(0,0,0,0)'}},name:'cloud'}};
const pickTrace={{type:'scatter3d',mode:'markers',x:CLOUD.map(p=>p[0]),y:CLOUD.map(p=>p[1]),z:CLOUD.map(p=>p[2]),
  marker:{{size:6,color:'#000000',opacity:0.02}},hovertemplate:'<extra></extra>',
  hoverlabel:{{bgcolor:'rgba(0,0,0,0)'}},name:'pick'}};
const annotTrace={{type:'scatter3d',mode:'markers+text',x:[],y:[],z:[],text:[],
  marker:{{size:5,color:'#ff2d55'}},textposition:'top center',textfont:{{color:'white',size:11}},
  hovertemplate:'<extra></extra>',hoverlabel:{{bgcolor:'rgba(0,0,0,0)'}},name:'annot'}};
const edgeTrace={{type:'scatter3d',mode:'lines',x:[],y:[],z:[],line:{{color:'#00e5ff',width:5}},name:'edges'}};
const LAYOUT={{margin:{{l:0,r:0,b:0,t:0}},showlegend:false,paper_bgcolor:'black',uirevision:'ann',
  scene:{{bgcolor:'black',xaxis:{{visible:false}},yaxis:{{visible:false}},zaxis:{{visible:false}},
    camera:{{eye:CAM0.eye,center:CAM0.center,up:CAM0.up}}}}}};
// draw the big cloud ONCE; later clicks only restyle the two small annotation traces
Plotly.newPlot('p3d',[cloudTrace,pickTrace,annotTrace,edgeTrace],LAYOUT);
function syncAnnot(){{
  const px=S3.points.map(p=>p[0]),py=S3.points.map(p=>p[1]),pz=S3.points.map(p=>p[2]);
  const tx=S3.points.map((_,i)=>String(i));
  const lx=[],ly=[],lz=[];
  S3.edges.forEach(([a,b])=>{{const p=S3.points[a],q=S3.points[b];
    if(p&&q){{lx.push(p[0],q[0],null);ly.push(p[1],q[1],null);lz.push(p[2],q[2],null);}}}});
  Plotly.restyle('p3d',{{'x':[px],'y':[py],'z':[pz],'text':[tx]}},[2]);
  Plotly.restyle('p3d',{{'x':[lx],'y':[ly],'z':[lz]}},[3]);
}}
function onClick(ev){{
  const p=ev.points&&ev.points[0]; if(!p)return;
  const isAnnot = p.curveNumber===2;
  if(p.curveNumber>2) return;                 // 0 cloud / 1 pick layer / 2 annotation
  const idx=p.pointNumber; const q=CLOUD[idx];
  if(isAnnot){{
    if(!edgeMode){{status('这是已有的 3D 点 '+idx);return;}}
    if(last3===null){{last3=idx;status('已选第 '+idx+' 点，再点第二个点或云点');}}
    else if(last3!==idx){{S3.edges.push([last3,idx]);status('已连边 '+last3+' - '+idx);last3=null;}}
    syncAnnot(); return;
  }}
  if(edgeMode){{
    const near=S3.points.findIndex(r=>Math.hypot(r[0]-q[0],r[1]-q[1],r[2]-q[2])<0.02);
    if(near<0){{status('连边模式：这里还没有 3D 点，先关掉连边模式点两个点');return;}}
    if(last3===null){{last3=near;status('已选第 '+near+' 点，再点第二个点');}}
    else if(last3!==near){{S3.edges.push([last3,near]);status('已连边 '+last3+' - '+near);last3=null;}}
  }} else {{
    S3.points.push([q[0],q[1],q[2]]);
    status('已添加 3D 点 '+(S3.points.length-1)+'：('+q[0].toFixed(3)+', '+q[1].toFixed(3)+', '+q[2].toFixed(3)+')  深度 '+DEPTH[idx].toFixed(2)+' m');
  }}
  syncAnnot();
}}
function bindClick(){{
  const gd=document.getElementById('p3d');
  if(gd && typeof gd.on==='function'){{
    gd.on('plotly_click',onClick);
    status('已就绪：单击云点添加 3D 点');
  }} else setTimeout(bindClick,150);
}}
bindClick();
function payload(){{return JSON.stringify({{image:S2,cloud3d:{{points:S3.points,edges:S3.edges}}}},null,2);}}
function exportJSON(){{const b=new Blob([payload()],{{type:'application/json'}});const a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='mit76_annotation_orbit.json';a.click();}}
function copyJSON(){{const t=document.getElementById('out');t.value=payload();t.select();document.execCommand('copy');}}
</script></body></html>'''
open(OUT, 'w').write(html)
print('wrote', OUT, len(html))
