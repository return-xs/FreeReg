"""Rebuild e13_annotate_cloud.ipynb as a thin wrapper around the proven
canvas-based orbit annotator (no plotly/anywidget/kernel dependencies beyond
numpy + IPython).
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = []
cells.append(md("""# E13 · 点云 3D 重标注（orbital 旋转）

**Kernel**：选 `return-unicorrn`（需要 numpy/IPython；不再依赖 plotly 或 anywidget）。
如果 notebook 的 widget/iframe 不显示，直接双击同目录的
`annotate_mit76_cloud3d.html`，交互完全一样。

用法：
1. 运行下面的 cell 生成/刷新 `annotate_mit76_cloud3d.html`。
2. 在页面里：左键拖动=轨道旋转，滚轮=缩放，右键拖动=平移；**单击云点=添加 3D 关键点**；
   打开「连边模式」依次点两个点连边。
3. 「Export JSON」下载 `mit76_cloud3d_annotation.json`，放到仓库根目录
   （`/home/data/return/paper_exam/FreeReg/`）。
4. 运行最后一个 cell 评测。

建议标注：两个垃圾桶顶部矩形（左桶、套黑袋的右桶；各 4 角点 + 4 边）、桶身可见竖边/底边、
踢脚线/墙转角。与图像侧同一套元素。
"""))

cells.append(code("""import os, re, json, numpy as np
ROOT = '/home/data/return/paper_exam/FreeReg'
os.chdir(ROOT)

TPL = 'idea-stage/pilots/annotate_mit76_orbit.html'   # proven canvas orbit page
OUT = 'annotate_mit76_cloud3d.html'
d = np.load('idea-stage/pilots/e5v4/0.npz', allow_pickle=True)
cloud = d['cloud'].astype(float); K, T = d['K'], d['T']
R, t = T[:3, :3], T[:3, 3]
depth = (cloud @ R.T + t)[:, 2]
C = -R.T @ t; c0 = cloud.mean(0); up = -R[1, :]; up /= np.linalg.norm(up)

src = open(TPL).read()
s = re.sub(r'const CLOUD=\\[.*?\\];', 'const CLOUD=' + json.dumps(np.round(cloud, 4).tolist()) + ';', src, count=1, flags=re.S)
s = re.sub(r'const DEPTH=\\[.*?\\];', 'const DEPTH=' + json.dumps(np.round(depth, 4).tolist()) + ';', s, count=1, flags=re.S)
cam0 = dict(eye=(C - c0).round(4).tolist(), center=np.round(c0, 4).tolist(), up=np.round(up, 4).tolist())
s = re.sub(r'const CAM0=\\{.*?\\};', 'const CAM0=' + json.dumps(cam0) + ';', s, count=1, flags=re.S)
s = s.replace("a.download='mit76_annotation_orbit.json'", "a.download='mit76_cloud3d_annotation.json'")
s = s.replace('<title>mit_76 annotate (orbit)</title>', '<title>mit76 点云 3D 重标注</title>')
open(OUT, 'w').write(s)
print('wrote', OUT, 'cloud points', len(cloud))
"""))

cells.append(code("""from IPython.display import IFrame, display, Markdown
import webbrowser, os
path = os.path.abspath('annotate_mit76_cloud3d.html')
display(Markdown(f'**如果下面没有出现交互页面，点这里打开：** [{path}](file://{path})'))
try:
    display(IFrame(src='annotate_mit76_cloud3d.html', width=1000, height=820))
except Exception as e:
    print('IFrame failed:', e)
# fallback: open in the desktop browser (works when the notebook runs locally)
try:
    webbrowser.open('file://' + path)
except Exception as e:
    print('webbrowser failed:', e)
"""))

cells.append(code("""# after exporting mit76_cloud3d_annotation.json to the repo root
import json, os
if os.path.exists('mit76_cloud3d_annotation.json'):
    import importlib, sys
    sys.path.insert(0, '.')
    import experiments.freereg_sparse_match.e13_evaluate_cloud as ec
    importlib.reload(ec)
    ec.main()
    from IPython.display import Image as I
    display(I('idea-stage/figures/e13_cloud_overlay_gt.png'))
else:
    print('还没有 mit76_cloud3d_annotation.json：先在页面里标注并 Export JSON，放到',
          os.getcwd())
"""))

nb['cells'] = cells
nb['metadata']['kernelspec'] = dict(name='return-unicorrn', display_name='return-unicorrn (py3.11)', language='python')
nbf.write(nb, 'e13_annotate_cloud.ipynb')
print('notebook written')
