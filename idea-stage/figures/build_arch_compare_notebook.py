from pathlib import Path
import nbformat as nbf
ROOT = Path('/home/data/return/paper_exam/FreeReg')
NB = ROOT / 'idea-stage/arch_compare_result.ipynb'
nb = nbf.v4.new_notebook(); cells = []
cells.append(nbf.v4.new_markdown_cell(r"""# 三种跨模态架构 A/B/C 首轮 pair1 对比（自建前端，无 FreeReg 分支）

- 实际推理流程见 `idea-stage/figures/arch_compare_pipeline.png`；设计动机/协议见 `idea-stage/ARCH_COMPARE_20261216.md`。
- 说明：本轮为**架构骨架级首轮实验**，使用当前自建结构角点匹配器（位置/方向/角度兼容图 + 多峰尺度 + Umeyama），尚未实现稳定的边段/描述子匹配与独立观测验收。结果显示：naive 循环更新 pose 会漂移/退化，A 的 RGB-major 分支初始 pose 可用但对应合并未加可靠性门控会把错误分支带入。"""))
cells.append(nbf.v4.new_code_cell(r"""import json, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path('/home/data/return/paper_exam/FreeReg')
r=json.load(open(ROOT/'output/freereg_arch/pair1/arch_compare_result.json'))
rows=r['summary']
print('base edges',r['base_edges'],'base corners',r['base_corners'],'base_time',round(r['base_time_s'],2))
for x in rows:
    print(x['name'],'| pose RRE %.2f deg RTE %.3f m s %.3f | edges %d %s | J %d | raw_ver %d | time %.2fs'%(
        x['pose']['rre_deg'],x['pose']['rte_m'],x['pose']['s'],x['n_edges'],x['types'],x['n_corners'],x['raw_verified'],x['total_time_s']))
"""))
cells.append(nbf.v4.new_code_cell(r"""names=[x['name'] for x in rows]
rre=[x['pose']['rre_deg'] for x in rows]; rte=[x['pose']['rte_m'] for x in rows]
ne=[x['n_edges'] for x in rows]; nc=[x['n_corners'] for x in rows]; tm=[x['total_time_s'] for x in rows]
fig,ax=plt.subplots(1,4,figsize=(18,4.2))
ax[0].bar(names,rre,color='#ff2d55'); ax[0].set_title('pose RRE vs GT (deg, offline)'); ax[0].tick_params(axis='x',rotation=35,labelsize=7)
ax[1].bar(names,rte,color='#2f6fb0'); ax[1].set_title('pose RTE vs GT (m, offline)'); ax[1].tick_params(axis='x',rotation=35,labelsize=7)
ax[2].bar(names,ne,color='#3b8a4a',label='edges'); ax[2].plot(names,nc,'o-',color='#ffd60a',label='corners J'); ax[2].legend(); ax[2].set_title('target edges/corners'); ax[2].tick_params(axis='x',rotation=35,labelsize=7)
ax[3].bar(names,tm,color='#7a4a9c'); ax[3].set_title('total time (s)'); ax[3].tick_params(axis='x',rotation=35,labelsize=7)
plt.tight_layout(); fig.savefig(ROOT/'idea-stage/figures/arch_compare_metrics.png',dpi=150,bbox_inches='tight'); plt.show()
"""))
cells.append(nbf.v4.new_code_cell(r"""from IPython.display import Image, display
display(Image(filename=str(ROOT/'idea-stage/figures/arch_compare_pipeline.png')))
"""))
nb['cells']=cells; nb['metadata']={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
nbf.write(nb,NB); print('written',NB)
