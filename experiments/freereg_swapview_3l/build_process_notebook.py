"""Build and execute the SwapView-3L process visualization notebook.

Notebook outputs are Plotly (go) MIME bundles, including:
  1) actual inference/search flow diagram,
  2) source RGB + target cloud projection inputs,
  3) four structural observations (native + swapped views),
  4) three-likelihood/J3 comparison,
  5) D4 probe and D5 selection trajectory,
  6) RGB-pixel <-> point-cloud correspondences with colored lines,
  7) protocol pilot summary and honest conclusion.
No training, no inference GT; GT appears only as explicitly-labelled offline reference.
"""
from __future__ import annotations
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path('/home/data/return/paper_exam/FreeReg')
OUT_NB = ROOT / 'idea-stage/SWAPVIEW_3L_PROCESS_VIS.ipynb'


MD_TITLE = r"""# SwapView-3L 处理流程可视化（v3, 2026-12-23）

本 notebook 用真实 7Scenes dev56 诊断 pair `pair_104ce87bf0204d87deb76839`（v3 探索性结果）展示当前实现的**处理流程**。这是已见 dev56 固定诊断样本，不是独立确认集；GT 仅在离线评测/显示参考中出现，**不进入推理、搜索或选择**。

## 流程概览
1. **输入**：源 RGB/DA3 depth `D_s` + `K_s`；目标点云 `Q` + `K_t`；候选位姿 `T_s2t`。
2. **结构观测**：`O_s=F(D_s,K_s)`、`O_t=F(ZB(Q,K_t),K_t)`（raw z-buffer，不做渲染后填洞，仍保留既有 radius-2 splat）。查询集合/分母固定，保留 UV 与 winner point ID 供诊断。
3. **三个连续似然**：
   - `L_native`：原生源/目标场双向 Welsch 似然；
   - `L_srcview`：`Q` 按 `K_s,T^{-1}` 重新渲染到 RGB 视角，与 `O_s` 比较；
   - `L_tgtview`：`D_s` 反投影源点云按 `K_t,T` 重新渲染到 pcd 视角，与 `O_t` 比较。
4. **D4**：`J3_search=(1/3)Σ_v log L_v^search` 的多尺度无梯度 pattern search（默认 24 个完整 probe：两档各 12 次），每次 probe 重渲染两个交换场并重算 D1–D3；所有已评分 probe（含被 D4 拒绝者）进入最终 D5 池。
5. **D5**：`S_D5(T)=J3_sel(T)+J3_search(T)`（等权 log 复合，无旧 0.05、无 zscore、无 7 通道权重；仍有核/机制参数），在全部已评分 probe 上 argmax 输出原始 `T_s2t`。
6. **离线统一评测** + 区域位置诊断：保留逐查询响应后，可以从 `srcview` 匹配导出相似区域位置/连续 soft correspondence；区域提案共享固定预算，本题作为机制诊断。
"""

CODE_SETUP = r"""import base64, io, json, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from IPython.display import display, Markdown

pio.renderers.default = 'plotly_mimetype'
ROOT = Path('/home/data/return/paper_exam/FreeReg')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.freereg_swapview.swapview_common import load_manifest, T_gt_s2t
from experiments.freereg_swapview_3l import swap3l_common as S
from experiments.freereg_swapview_3l.region_diag import _region_summary

PAIR_ID = 'pair_104ce87bf0204d87deb76839'
PILOT_PATH = ROOT / 'output/freereg_swapview_3l/pilot_ind4_v3.json'
PILOT = json.load(open(PILOT_PATH))
PROW = [r for r in PILOT['rows'] if r['pair_id'] == PAIR_ID][0]
MAN = load_manifest('7scenes')
ROW = MAN[PAIR_ID]

T_SEL = np.asarray(PROW['selections']['Swap3L_full']['T'], float)
T_NAT = np.asarray(PROW['selections']['native_D5_top1']['T'], float)
T_GT_OFFLINE = T_gt_s2t(ROW)  # display only; never used by inference

ENG = S.Swap3LEngine(ROW, '7scenes')
RES_SEL = ENG.evaluate(T_SEL, regimes=('sel', 'search'))
RES_NAT = ENG.evaluate(T_NAT, regimes=('sel', 'search'))
RES_GT_OFFLINE = ENG.evaluate(T_GT_OFFLINE, regimes=('search',))

OBS_T2S_SEL = ENG._swapped_target_in_source(T_SEL)
OBS_S2T_SEL = ENG._swapped_source_in_target(T_SEL)

def md_table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)

def img_data_uri(path):
    p = Path(path)
    mime = 'image/jpeg' if p.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(p.read_bytes()).decode('ascii')

def proj_uv(points, K):
    P = np.asarray(points, float)
    z = P[:, 2]
    ok = np.isfinite(P).all(1) & (z > 1e-6)
    u = np.full(len(P), np.nan); v = np.full(len(P), np.nan)
    u[ok] = K[0, 0] * P[ok, 0] / z[ok] + K[0, 2]
    v[ok] = K[1, 1] * P[ok, 1] / z[ok] + K[1, 2]
    return u, v, z, ok

def d5(res):
    return float(res['regimes']['sel']['J3'] + res['regimes']['search']['J3'])

selm = PROW['selected_metrics']['Swap3L_full']
natm = PROW['selected_metrics']['native_D5_top1']
print('Pair:', PAIR_ID, '| scene:', ROW['scene'], '| source:', ROW['source_rgb'], '| cloud:', ROW['target_cloud'])
print('Engine:', ENG.meta()['version'], '| K_s==K_t:', bool(np.allclose(ENG.K_s, ENG.K_t)), '| no post-fill:', ENG.meta()['no_fill'])
print('Native obs n=%d (spacing %.1f) | target obs n=%d (spacing %.2f)' % (
    ENG.obs_s['meta']['n_points'], ENG.obs_s['meta']['spacing_px'],
    ENG.obs_t['meta']['n_points'], ENG.obs_t['meta']['spacing_px']))
print('v3 selected pose metrics (offline): RR=%d RRE=%.3f deg RTE=%.4f m' % (
    selm['RR'], selm['RRE'], selm['RTE']))
print('native D5 top1 metrics (offline): RR=%d RRE=%.3f deg RTE=%.4f m' % (
    natm['RR'], natm['RRE'], natm['RTE']))
print('n_eval_full=%d n_render_total=%d n_d1d3_total=%d n_d5_pool=%d' % (
    PROW['meta']['n_eval_full'], PROW['meta']['n_render_total'],
    PROW['meta']['n_d1d3_total'], PROW['meta']['n_d5_pool']))
"""

CODE_FLOW = r"""# ---- Figure 0: actual processing flow diagram ----
fig = go.Figure()
fig.update_xaxes(visible=False, range=[0, 100])
fig.update_yaxes(visible=False, range=[0, 100])

def add_box(x0, y0, x1, y1, title, body, color='#eef4ff', edge='#315a9a'):
    fig.add_shape(type='rect', x0=x0, y0=y0, x1=x1, y1=y1,
                  line=dict(color=edge, width=1.8), fillcolor=color,
                  layer='below')
    fig.add_annotation(x=(x0 + x1) / 2, y=y1 - 4.0, text='<b>' + title + '</b>',
                       showarrow=False, font=dict(size=12.5, color='#17375e'))
    fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2 - 2.2, text=body,
                       showarrow=False, align='left', font=dict(size=10.2, color='#222222'))

def add_arrow(x0, y0, x1, y1, color='#555555', text=None):
    fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref='x', yref='y',
                       axref='x', ayref='y', showarrow=True, arrowhead=2,
                       arrowwidth=1.5, arrowcolor=color, text=text,
                       font=dict(size=9, color='#555555'))

add_box(1, 73, 27, 96, '输入（推理不读 GT）',
        'source RGB + DA3 D_s, K_s\n' + 'target cloud Q, K_t\n' +
        'candidate T_s2t (from native D4 init)', '#eef4ff', '#315a9a')
add_box(34, 73, 64, 96, '① 原生结构观测 F(D,K)',
        'O_s = F(D_s, K_s)\nO_t = F(ZB(Q,K_t), K_t)\nraw z-buffer, 不做渲染后填洞\nfixed query subsets + UV/winner pid',
        '#eef8f4', '#2f7a5c')
add_box(71, 73, 99, 96, '② 三个同相机连续似然',
        'L_native: fixed O_s <-> O_t (fwd+bwd)\n' +
        'L_srcview: fixed O_s <-> Q re-render\n' +
        '(K_s, T^-1) structure field\n' +
        'L_tgtview: fixed O_t <-> D_s cloud\n' +
        're-render (K_t, T) structure field',
        '#fff5e8', '#a96b1d')
add_box(1, 38, 55, 66, '③ D4: 真实 J3_search 搜索（不光滑，无梯度）',
        'J3_search(T) = (1/3) Σ_v log L_v^search(T)\n' +
        'fixed budget 24 probes = 2 scales x 12 (±6 axes)\n' +
        'every probe: re-render 2 swapped views + D1-D3 + all 3 L_v\n' +
        'all probes logged (accepted AND rejected); optional region\n' +
        'proposals share same budget; final pool = ALL scored probes',
        '#eef8f4', '#2f7a5c')
add_box(61, 38, 99, 66, '④ D5: 等权 log 复合选择',
        'S_D5(T) = J3_sel(T) + J3_search(T)\n' +
        '= (1/3) Σ_{a∈sel,search} Σ_v log L_v^a(T)\n' +
        'argmax over ALL scored probes (incl. D4-rejected)\n' +
        '→ raw T_s2t output\n' +
        'no manual 0.05 / z-score / 7-channel weights; kernel & regime params remain',
        '#f4effb', '#6a4a9a')
add_box(1, 7, 55, 30, '⑤ 区域位置诊断 / 可选提案（用户补充猜想）',
        'per-query UV + winner pid + c_i, rho_i = c_i / Σc\n' +
        'soft correspondences → weighted rigid proposal\n' +
        'response / uniform / shuffle controls\n' +
        'diagnostic only; not used in default',
        '#fff8ee', '#9a6a2f')
add_box(61, 7, 99, 30, '⑥ 输出与离线统一评测',
        'one raw pose T_s2t per pair\n' +
        'eval_ours_pair: RR / RRE / RTE / bad_pose\n' +
        'fixed manifest denominator; GT offline only\n' +
        'v3 dev56 fixed diagnostic: no net RR gain',
        '#f4f4f4', '#777777')

add_arrow(27, 84.5, 34, 84.5)
add_arrow(64, 84.5, 71, 84.5)
add_arrow(82.5, 73, 45, 66, color='#2f7a5c')
add_arrow(55, 52, 61, 52, color='#6a4a9a')
add_arrow(80, 38, 80, 30, color='#777777')
add_arrow(45, 38, 35, 30, color='#9a6a2f')
add_arrow(55, 18.5, 71, 52, color='#9a6a2f', text='optional')
fig.update_layout(title='SwapView-3L v3 实际处理流程（training-free；无 GT 进推理）',
                  width=1500, height=830, paper_bgcolor='white',
                  margin=dict(l=10, r=10, t=55, b=10), showlegend=False)
display(fig)
"""

CODE_INPUT = r"""# ---- Figure 1: inputs: source RGB (K_s plane) and target cloud projected to depth camera plane (K_t) ----
W, H = ENG.W, ENG.H
Q = np.asarray(ENG.Q, float)
u_q, v_q, z_q, ok_q = proj_uv(Q, ENG.K_t)
ok_q &= (u_q >= 0) & (u_q < W) & (v_q >= 0) & (v_q < H)
q_query = ENG.queries_s['search']
uv_q = np.asarray(q_query['UV'], float)

offset = W + 60
fig = go.Figure()
fig.add_trace(go.Image(source=img_data_uri(ROW['source_rgb']), x0=0, y0=0, dx=1, dy=1,
                       name='source RGB'))
fig.add_trace(go.Scattergl(x=uv_q[:, 0], y=uv_q[:, 1], mode='markers',
                           marker=dict(size=3, color='#00f5ff', opacity=.65),
                           name='fixed source query UV (350)'))
fig.add_trace(go.Scattergl(x=offset + u_q[ok_q], y=v_q[ok_q], mode='markers',
                           marker=dict(size=2, color=z_q[ok_q], colorscale='Blues',
                                       showscale=True, colorbar=dict(title='target z (m)', x=1.01)),
                           name='target cloud projected to K_t depth plane'))
fig.add_shape(type='rect', x0=0, y0=0, x1=W, y1=H, line=dict(color='#333333', width=1))
fig.add_shape(type='rect', x0=offset, y0=0, x1=offset + W, y1=H, line=dict(color='#333333', width=1))
fig.add_annotation(x=W/2, y=-14, text='<b>Left: source RGB image (K_s plane)</b>',
                   showarrow=False, font=dict(size=13))
fig.add_annotation(x=offset + W/2, y=-14, text='<b>Right: target point cloud projected to depth camera plane (K_t)</b>',
                   showarrow=False, font=dict(size=13))
fig.update_xaxes(visible=False, range=[-15, offset + W + 30])
fig.update_yaxes(visible=False, range=[H + 10, -25])
fig.update_layout(title='Step 1 输入：源 RGB 图像（左）与目标点云投影到深度相机平面（右）',
                  width=1500, height=540, showlegend=True,
                  legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,.7)'))
display(fig)
print('source image:', ROW['source_rgb'])
print('target cloud projected pixels in-frame:', int(ok_q.sum()), '/', len(Q))
"""

CODE_OBS = r"""# ---- Figure 2: four structural observations (native + swapped) ----
obs_list = [
    ('O_s = F(D_s,K_s)  (source native)', ENG.obs_s, '#2f7a5c'),
    ('O_t = F(raw ZB(Q,K_t),K_t)  (target native, no post-fill)', ENG.obs_t, '#315a9a'),
    ('O_{t->s}(T) = F(ZB(T^-1 Q,K_s))  (swapped target in RGB view)', OBS_T2S_SEL, '#a96b1d'),
    ('O_{s->t}(T) = F(ZB(T C_s,K_t))  (swapped source in pcd view)', OBS_S2T_SEL, '#6a4a9a'),
]
fig = make_subplots(rows=2, cols=2, horizontal_spacing=.08, vertical_spacing=.15,
                    subplot_titles=[x[0] + ' | n=%d, mean w=%.3f' % (len(x[1]['X']), x[1]['w'].mean()) for x in obs_list])
for idx, (name, ob, col) in enumerate(obs_list):
    rr, cc = idx // 2 + 1, idx % 2 + 1
    fig.add_trace(go.Scattergl(x=ob['UV'][:, 0], y=ob['UV'][:, 1], mode='markers',
                               marker=dict(size=3, color=ob['w'], colorscale='Viridis',
                                           cmin=0, cmax=1, opacity=.8, showscale=(idx == 0),
                                           colorbar=dict(title='structural weight w', len=.42, y=.78)),
                               name=name), row=rr, col=cc)
    fig.update_xaxes(range=[0, W], title_text='u (px)', row=rr, col=cc)
    fig.update_yaxes(range=[H, 0], title_text='v (px)', row=rr, col=cc)
fig.update_layout(title='Step 2 结构观测：原生两场 + 候选 T 下两个交换视角场（颜色=连续结构权重 w）',
                  width=1400, height=820, showlegend=False)
display(fig)
print('fixed query subsets sel/search:', {a: {'n': len(ENG.queries_s[a]['X']), 'n_query': ENG.queries_s[a]['n_total']} for a in ('sel', 'search')})
print('swap render provenance (winner point IDs): t2s unique=%s, s2t unique=%s' % (
    OBS_T2S_SEL['meta'].get('winner_id_unique'), OBS_S2T_SEL['meta'].get('winner_id_unique')))
"""

CODE_LIK = r"""# ---- Figure 3: three likelihoods / J3 across selected v3, native baseline, offline GT reference ----
# GT is ONLY an offline reference for visualization; not used in inference/search/selection.
rows_bar = []
labels = ['L_native^search', 'L_srcview^search', 'L_tgtview^search', 'J3^search', 'S_D5 (sel+search)']
for name, res in [('v3 Swap3L_full (output)', RES_SEL),
                  ('native D5 top1', RES_NAT),
                  ('GT offline reference (display only)', RES_GT_OFFLINE)]:
    rs = res['regimes']['search']
    vals = [rs['log_native'], rs['log_srcview'], rs['log_tgtview'], rs['J3']]
    vals.append(d5(res) if 'sel' in res['regimes'] else np.nan)
    rows_bar.append(dict(name=name, values=vals))

fig = go.Figure()
colors = ['#2f7a5c', '#315a9a', '#a96b1d']
for j, rb in enumerate(rows_bar):
    fig.add_trace(go.Bar(x=labels, y=rb['values'], name=rb['name'],
                         marker_color=colors[j],
                         text=[('%.3f' % v) if np.isfinite(v) else 'N/A' for v in rb['values']],
                         textposition='outside'))
fig.update_layout(title='Step 3 连续似然数值：三视图 log L、J3 与等权复合 S_D5',
                  yaxis_title='log-likelihood (higher is better)', barmode='group',
                  width=1320, height=560, legend=dict(orientation='h', y=1.02))
display(fig)

rows_md = []
for name, res in [('v3 Swap3L_full', RES_SEL), ('native D5 top1', RES_NAT), ('GT offline reference', RES_GT_OFFLINE)]:
    for a in ('search', 'sel'):
        if a in res['regimes']:
            rr = res['regimes'][a]
            rows_md.append([name, a, '%.4f' % rr['log_native'], '%.4f' % rr['log_srcview'],
                            '%.4f' % rr['log_tgtview'], '%.4f' % rr['J3']])
display(Markdown('**三视图 log-likelihood 明细**\n\n' + md_table(
    ['pose', 'regime', 'log L_native', 'log L_srcview', 'log L_tgtview', 'J3'], rows_md)))
print('v3 output S_D5 =', round(d5(RES_SEL), 4), '| native D5 top1 S_D5 =', round(d5(RES_NAT), 4))
"""

CODE_TRAJ = r"""# ---- Figure 4: D4 probes and D5 selection trajectory from saved v3 pilot JSON ----
def rec_scores(rec):
    rg = rec['result']['regimes']
    return float(rg['search']['J3']), float(rg['sel']['J3'] + rg['search']['J3'])

init = PROW['initial']
probes = PROW['probes']
records = [('initial', r) for r in init] + [('probe', r) for r in probes]
x = np.arange(len(records))
j3s, d5s, kinds, acc_flags = [], [], [], []
for kind, r in records:
    j3, d5v = rec_scores(r)
    j3s.append(j3); d5s.append(d5v); kinds.append(kind)
    acc_flags.append(bool(r.get('probe_accepted', False)) if kind == 'probe' else None)

# locate selected pose among records (exact T match)
sel_idx = None
for i, (_, r) in enumerate(records):
    if np.allclose(np.asarray(r['T'], float), T_SEL, atol=1e-10):
        sel_idx = i; break

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.12,
                    subplot_titles=('D4: J3_search over 13 initial candidates + 24 probes',
                                    'D5: S_D5 = J3_sel + J3_search over ALL scored probes'))
init_mask = np.array([k == 'initial' for k in kinds])
acc_mask = np.array([(k == 'probe' and a is True) for k, a in zip(kinds, acc_flags)])
rej_mask = np.array([(k == 'probe' and a is False) for k, a in zip(kinds, acc_flags)])
for mask, name, color, symbol in [
        (init_mask, 'native init candidates', '#315a9a', 'circle'),
        (acc_mask, 'D4 probes accepted', '#2f7a5c', 'triangle-up'),
        (rej_mask, 'D4 probes rejected (still enter D5)', '#c0504d', 'x')]:
    fig.add_trace(go.Scatter(x=x[mask], y=np.array(j3s)[mask], mode='markers',
                             marker=dict(size=8, color=color, symbol=symbol), name=name),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=x[mask], y=np.array(d5s)[mask], mode='markers',
                             marker=dict(size=8, color=color, symbol=symbol),
                             name=name, showlegend=False), row=2, col=1)
# connecting guide lines using all probe order (visual guide only)
fig.add_trace(go.Scatter(x=x, y=j3s, mode='lines', line=dict(color='rgba(120,120,120,.25)'),
                         showlegend=False), row=1, col=1)
fig.add_trace(go.Scatter(x=x, y=d5s, mode='lines', line=dict(color='rgba(120,120,120,.25)'),
                         showlegend=False), row=2, col=1)
if sel_idx is not None:
    fig.add_trace(go.Scatter(x=[sel_idx], y=[j3s[sel_idx]], mode='markers',
                             marker=dict(size=17, color='gold', symbol='star',
                                         line=dict(color='black', width=1)),
                             name='selected v3 output'), row=1, col=1)
    fig.add_trace(go.Scatter(x=[sel_idx], y=[d5s[sel_idx]], mode='markers',
                             marker=dict(size=17, color='gold', symbol='star',
                                         line=dict(color='black', width=1)),
                             name='selected v3 output', showlegend=False), row=2, col=1)
fig.update_xaxes(title_text='candidate / probe index', row=2, col=1)
fig.update_yaxes(title_text='J3_search', row=1, col=1)
fig.update_yaxes(title_text='S_D5', row=2, col=1)
fig.update_layout(title='Step 4/5 D4 探测轨迹与 D5 全已评分候选选择',
                  width=1320, height=760, legend=dict(orientation='h', y=1.05))
display(fig)
print('init=%d, probes=%d, accepted=%d, rejected=%d, selected_index=%s' % (
    int(init_mask.sum()), int((acc_mask | rej_mask).sum()), int(acc_mask.sum()),
    int(rej_mask.sum()), str(sel_idx)))
print('selected S_D5 = %.4f; best recorded S_D5 = %.4f' % (
    d5s[sel_idx] if sel_idx is not None else float('nan'), max(d5s)))
"""

CODE_CORR = r"""# ---- Figure 5: RGB-pixel <-> point-cloud correspondences with colored lines ----
# Requirement (AGENTS.md): left = RGB image plane; right = target cloud projected to depth camera plane;
# different colored lines connect pixels to points.
q = ENG.queries_s['search']
det = S.kernel_nearest_details(q, OBS_T2S_SEL, S.REGIMES['search'])
j = det['j']; resp = np.asarray(det['response'], float)
uv_q = np.asarray(q['UV'], float)
pid = np.asarray(OBS_T2S_SEL.get('pid', np.full(len(OBS_T2S_SEL['X']), -1)), np.int64)[j]
Q = np.asarray(ENG.Q, float)
u_all, v_all, z_all, ok_all = proj_uv(Q, ENG.K_t)
ok_all &= (u_all >= 0) & (u_all < W) & (v_all >= 0) & (v_all < H)
ok_match = (pid >= 0) & (pid < len(Q)) & np.isfinite(resp) & (resp > 0) & np.isfinite(uv_q).all(1)
idx_match = np.where(ok_match)[0]
# visualization: show top 80 by continuous response; not a method threshold
N_SHOW = min(80, len(idx_match))
show_idx = idx_match[np.argsort(-resp[idx_match])[:N_SHOW]] if len(idx_match) else np.array([], int)
u_right_all = offset + u_all[ok_all]
v_right_all = v_all[ok_all]

fig = go.Figure()
# left RGB image
fig.add_trace(go.Image(source=img_data_uri(ROW['source_rgb']), x0=0, y0=0, dx=1, dy=1,
                       name='source RGB image (left)'))
# right target point cloud in depth plane
fig.add_trace(go.Scattergl(x=u_right_all, y=v_right_all, mode='markers',
                           marker=dict(size=2, color='rgba(120,150,180,.45)'),
                           name='target cloud projected to K_t plane (right)'))
# matched left / right markers
if len(show_idx):
    resp_show = resp[show_idx]
    vmin, vmax = float(resp_show.min()), float(resp_show.max())
    rn = (resp_show - vmin) / max(vmax - vmin, 1e-12)
    uq_show = uv_q[show_idx]
    ur_show = offset + u_all[pid[show_idx]]
    vr_show = v_all[pid[show_idx]]
    fig.add_trace(go.Scatter(x=uq_show[:, 0], y=uq_show[:, 1], mode='markers',
                             marker=dict(size=6, color=resp_show, colorscale='Turbo',
                                         showscale=True, colorbar=dict(title='continuous response c_i', x=1.01),
                                         line=dict(color='black', width=.4)),
                             name='source query pixels (top response)'))
    fig.add_trace(go.Scatter(x=ur_show, y=vr_show, mode='markers',
                             marker=dict(size=6, color=resp_show, colorscale='Turbo',
                                         line=dict(color='black', width=.4), showscale=False),
                             name='matched target cloud points (projected to K_t)'))
    # colored lines in 6 continuous response bands (display grouping only, no method threshold)
    edges = np.linspace(0.0, 1.0, 7)
    palette = ['#2b83ba', '#66c2a5', '#abdda4', '#fdae61', '#f46d43', '#d7191c']
    for b in range(6):
        lo, hi = edges[b], edges[b + 1]
        m = (rn >= lo) & (rn <= hi if b == 5 else rn < hi)
        if not m.any():
            continue
        xs = []; ys = []
        for ii in np.where(m)[0]:
            xs.extend([uq_show[ii, 0], ur_show[ii], None])
            ys.extend([uq_show[ii, 1], vr_show[ii], None])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines',
                                 line=dict(color=palette[b], width=1.25),
                                 name='line response bin %.2f-%.2f' % (lo, hi)))
# similarity-region centroid from region summary (diagnostic)
p_norm = np.maximum(resp, 0.0)
if p_norm.sum() > 0:
    p_norm = p_norm / p_norm.sum()
    reg = _region_summary(uv_q, p_norm, H, W, ENG.stride, top_k=3)
    if reg.get('valid'):
        cen = reg['centroid_uv']
        fig.add_trace(go.Scatter(x=[cen[0]], y=[cen[1]], mode='markers',
                                 marker=dict(size=18, color='rgba(0,0,0,0)', symbol='circle',
                                             line=dict(color='magenta', width=2)),
                                 name='similar-region weighted centroid'))
        for pk in reg.get('peaks', []):
            px, py = pk['pixel_uv']
            fig.add_trace(go.Scatter(x=[px], y=[py], mode='markers+text',
                                     marker=dict(size=10, color='magenta', symbol='diamond'),
                                     text=['peak'], textposition='top center', showlegend=False))

fig.add_shape(type='rect', x0=0, y0=0, x1=W, y1=H, line=dict(color='#333333', width=1.2))
fig.add_shape(type='rect', x0=offset, y0=0, x1=offset + W, y1=H, line=dict(color='#333333', width=1.2))
fig.add_annotation(x=W/2, y=-14, text='<b>Left: source RGB image plane (K_s)</b>',
                   showarrow=False, font=dict(size=13))
fig.add_annotation(x=offset + W/2, y=-14,
                   text='<b>Right: target cloud projected to depth camera plane (K_t)</b>',
                   showarrow=False, font=dict(size=13))
fig.update_xaxes(visible=False, range=[-15, offset + W + 30])
fig.update_yaxes(visible=False, range=[H + 10, -25])
fig.update_layout(title='Step 6 相似区域匹配：左像素 ↔ 右点云（颜色=连续响应 c_i；显示 top %d/%d 对，仅可视化）' % (N_SHOW, len(idx_match)),
                  width=1550, height=650, legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,.75)', font=dict(size=9)))
display(fig)
print('srcview matched query count (responsive):', len(idx_match), '| shown:', len(show_idx))
print('region valid:', reg.get('valid') if 'reg' in locals() else False,
      '| centroid_uv:', [round(x, 1) for x in reg.get('centroid_uv', [])] if 'reg' in locals() and reg.get('valid') else None)
"""

CODE_SUMMARY = r"""# ---- Figure 6: protocol summary from v3 pilot JSONs (honest diagnostic, dev56 seen) ----
summary_path = ROOT / 'output/freereg_swapview_3l/summary_v3_macro.json'
summary = json.load(open(summary_path))
sets = [('4 chess (dev56 seen)', 'pilot_ind4_v3.json'),
        ('7-scene 1 each (dev56 seen)', 'pilot_7scenes_diag_v3.json'),
        ('56 dev56 initial pool', 'pilot_ind56_initial.json')]
methods = ['native_D5_top1', 'NEW_NATIVE_LOG_INITIAL', 'L3_initial', 'D5_3L_initial',
           'D4_3L_refined_L3', 'Swap3L_full']
fig = go.Figure()
for m in methods:
    vals = []
    for _, fn in sets:
        x = summary[fn]['methods'].get(m)
        vals.append(x['RR'] if x is not None else None)
    fig.add_trace(go.Bar(x=[s[0] for s in sets], y=vals, name=m,
                         text=[('%.3f' % v) if v is not None else 'N/A' for v in vals],
                         textposition='outside'))
fig.update_layout(title='Pilot RR（协议宏平均；dev56 已见固定诊断，不是独立确认）',
                  yaxis=dict(title='RR', range=[0, 1]), barmode='group',
                  width=1250, height=540, legend=dict(orientation='h', y=1.02))
display(fig)

def fmt3(x):
    return 'N/A' if x is None else ('%.3f' % x)
def fmt4(x):
    return 'N/A' if x is None else ('%.4f' % x)
rows = []
for title in [s[1] for s in sets]:
    for m, v in summary[title]['methods'].items():
        rows.append([title.replace('.json', ''), m, '%.4f' % v['RR'],
                     fmt3(v['RRE_mean']) + ' / ' + fmt3(v['RRE_median']),
                     fmt4(v['RTE_mean']) + ' / ' + fmt4(v['RTE_median']),
                     '%d/%d' % (v['bad_pose'], summary[title]['n'])])
display(Markdown('**协议宏平均指标（先逐 scene 后宏平均；dev56 已见诊断）**\n\n' + md_table(
    ['file', 'method', 'RR', 'RRE mean/median (°)', 'RTE mean/median (m)', 'bad_pose'], rows)))

display(Markdown(r'''
**诚实结论（v3）**
- 本 notebook 展示的是已实现流水线和真实候选/匹配可视化，不是方法成功声明。
- 4 chess/7 scene/56 dev56 均为已见诊断子集；v3 与 native 相比**没有显示净 RR 增益**；目标 `.5424 / .7324` 未由 SwapView-3L 达成或验证；默认配置未改。
- 新 raw/no-fill 原生观测本身已在加入交换项前退化，失败原因尚未识别；不能据此否定互换视角机制。
- 相似区域位置可以提取（左图 UV、右图点云投影平面、连续响应与 winner point ID 均可得到），但 4 对区域提案的 RR response/shuffle 均为 `.50`、uniform `.25`，未转化为超过基线/ native 的净增益；仅作诊断。
'''))
"""


def build():
    nb = nbformat.v4.new_notebook()
    cells = [nbformat.v4.new_markdown_cell(MD_TITLE)]
    for src in (CODE_SETUP, CODE_FLOW, CODE_INPUT, CODE_OBS, CODE_LIK,
                CODE_TRAJ, CODE_CORR, CODE_SUMMARY):
        cells.append(nbformat.v4.new_code_cell(src))
    nb['cells'] = cells
    nb['metadata'] = {
        'kernelspec': {'display_name': 'return-freereg', 'language': 'python',
                       'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.8.5'},
        'title': 'SwapView-3L processing flow visualization',
    }
    cli = NotebookClient(nb, timeout=240, kernel_name='python3',
                         allow_errors=False)
    cli.execute()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(OUT_NB))
    n_out = sum(len(c.get('outputs', [])) for c in nb.cells if c.cell_type == 'code')
    print('saved', OUT_NB, 'size_bytes', OUT_NB.stat().st_size, 'outputs', n_out)


if __name__ == '__main__':
    build()
