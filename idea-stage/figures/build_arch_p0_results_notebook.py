"""Build formal A/B/C P0 comparison notebook + summary figure from sealed metrics."""
from pathlib import Path
import json
import nbformat as nbf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/home/data/return/paper_exam/FreeReg')
FIG = ROOT / 'idea-stage/figures/arch_p0_formal_results.png'
NB = ROOT / 'idea-stage/arch_p0_fix_result.ipynb'


def load_metrics():
    out = {}
    for name in ('scannet_dev24', 'scannet_test24'):
        p = ROOT / f'output/freereg_arch/formal/metrics_{name}.json'
        if p.exists():
            out[name] = json.load(open(p))
    return out


def make_figure(ms):
    names = list(ms.keys())
    fig, axes = plt.subplots(len(names) * 2, 1, figsize=(16, 6.5 * len(names)))
    if len(names) == 1:
        axes = axes.reshape(-1)
    for mi, nm in enumerate(names):
        d = ms[nm]
        cfgs = list(d['summary'].keys())
        rr = [d['summary'][c]['RR'] for c in cfgs]
        ir = [d['summary'][c]['IR'] for c in cfgs]
        rre = [d['summary'][c]['RRE_mean'] if d['summary'][c]['RRE_mean']
               is not None else np.nan for c in cfgs]
        fps = [d['summary'][c]['FPS'] if d['summary'][c]['FPS'] else np.nan
               for c in cfgs]
        ax = axes[mi * 2]
        x = np.arange(len(cfgs))
        ax.bar(x - 0.2, rr, width=0.4, label='RR', color='#2f6fb0')
        ax.bar(x + 0.2, ir, width=0.4, label='IR(struct)', color='#3b8a4a')
        ax.set_xticks(x); ax.set_xticklabels(cfgs, rotation=45, ha='right',
                                            fontsize=8)
        ax.set_ylim(0, 1); ax.set_title(f'{nm}: RR / IR (identity RR='
                                        f'{d["identity_baseline"]["RR"]:.2f})')
        ax.legend(); ax.grid(alpha=0.3)
        ax2 = axes[mi * 2 + 1]
        ax2.bar(x - 0.2, rre, width=0.4, label='RRE mean deg',
                color='#b23b3b')
        ax2b = ax2.twinx()
        ax2b.bar(x + 0.2, fps, width=0.4, label='FPS', color='#7a4a9c')
        ax2.set_xticks(x); ax2.set_xticklabels(cfgs, rotation=45, ha='right',
                                              fontsize=8)
        ax2.set_ylabel('RRE mean (deg)'); ax2b.set_ylabel('FPS')
        ax2.set_title(f'{nm}: RRE mean / FPS')
        ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG, dpi=140, bbox_inches='tight')
    print('saved', FIG)


def main():
    ms = load_metrics()
    if not ms:
        raise SystemExit('no metrics files yet')
    make_figure(ms)
    cells = []
    cells.append(nbf.v4.new_markdown_cell(
        '# P0 描述子/匹配修复 + 独立验收门控 + 统一 A/B/C 执行器正式对比\n\n'
        '- 设计/动机/阈值/口径：`idea-stage/ARCH_P0_FIX_20261216.md`\n'
        '- 流程图：`idea-stage/figures/arch_p0_fix_pipeline.png`\n'
        '- dev24 = 原 24 对相邻帧回归集；test24 = 6 个未见场景 × 4 对（固定帧间隔 5）新测试集。\n'
        '- 主指标：结构 3D 对应位置 IR/IN/FMR（<=0.15m，唯一物理对应）、IR_dir（+冻结映射方向<=15° 诊断）、官方像素 gtd IR_gtd、RR/RRE/RTE/FPS。'))
    cells.append(nbf.v4.new_code_cell(
        'import json, numpy as np\nfrom pathlib import Path\n'
        'ROOT=Path("/home/data/return/paper_exam/FreeReg")\n'
        'for name in ["scannet_dev24","scannet_test24"]:\n'
        '    p=ROOT/f"output/freereg_arch/formal/metrics_{name}.json"\n'
        '    if not p.exists(): continue\n'
        '    d=json.load(open(p)); print("===",name,"identity",d["identity_baseline"])\n'
        '    if d.get("A_C_k1_equivalence"): print("A/C k1 equivalence",d["A_C_k1_equivalence"]["equivalent"])\n'
        '    print(f"{\'config\':24s} {\'IR\':>5s} {\'IN\':>5s} {\'FMR\':>5s} {\'IRgt\':>5s} {\'RR\':>5s} {\'RRE\':>6s} {\'RTE\':>6s} {\'nPose\':>5s} {\'FPS\':>5s}")\n'
        '    for c,s in d["summary"].items():\n'
        '        f=lambda v: "-" if v is None else f"{v:.3f}"\n'
        '        print(f"{c:24s} {f(s[\'IR\']):>5s} {f(s[\'IN\']):>5s} {f(s[\'FMR\']):>5s} {f(s[\'IR_gt\']):>5s} {f(s[\'RR\']):>5s} {f(s[\'RRE_mean\']):>6s} {f(s[\'RTE_mean\']):>6s} {s[\'n_pose\']:5d} {f(s[\'FPS\']):>5s}")'))
    cells.append(nbf.v4.new_code_cell(
        'from IPython.display import Image, display\n'
        f'display(Image(filename="{FIG}"))\n'
        'display(Image(filename=str(ROOT/"idea-stage/figures/arch_p0_fix_pipeline.png")))'))
    nb = nbf.v4.new_notebook(); nb['cells'] = cells
    nb['metadata'] = {'kernelspec': {'display_name': 'Python 3',
                                     'language': 'python',
                                     'name': 'python3'}}
    nbf.write(nb, NB)
    print('written', NB)


if __name__ == '__main__':
    main()
