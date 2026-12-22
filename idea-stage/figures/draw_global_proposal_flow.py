import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(15, 9.2))
ax.set_xlim(0, 15); ax.set_ylim(0, 9.2); ax.axis('off')
def box(x, y, w, h, txt, fc, fs=8.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04', fc=fc, ec='#333', lw=1.1))
    ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.3, color='#333'))
# top: inputs / fixed fields
ax.add_patch(Rectangle((0.1, 6.2), 14.8, 2.75, fill=False, ec='#555', ls='--', lw=1.2))
ax.text(0.25, 8.75, 'A. FIXED SOURCE-VIEW STRUCTURE FIELDS + ORIGINAL TARGET IDs (no training / no GT / no D4-D5 init)', fontsize=10, weight='bold')
box(0.3, 7.45, 2.6, 1.05, 'Source RGB+DA3 depth D_s\nK_s (existing K=585 conv.)\nsource camera grid', '#dbeafe')
box(0.3, 6.4, 2.6, 1.05, 'Target point cloud Q\nK_t target camera grid\noriginal point IDs 0..N-1', '#dbeafe')
box(3.25, 7.45, 3.4, 1.05, 'Shared D1-D3 continuous operators\nfixed source fields E_s, N_s, logD_s\n(no fill; coarse stride 4)', '#dcfce7')
box(3.25, 6.4, 3.4, 1.05, 'Raw target z-buffer (r=2, no fill)\nwinner IDs deterministic (pixel,z,id)\nD1-D3 -> E_t, w_t, N_t, pid_t', '#dcfce7')
box(7.0, 6.75, 3.6, 1.35, 'Target structural 3D points\nX_t = Q[pid_t]  (ORIGINAL cloud coords)\nX_raster kept as audit surrogate\n(no fill, continuous weights/IDs)', '#fef3c7')
box(10.95, 6.75, 3.75, 1.35, 'Fixed source-view projection proxy\nedge: centered soft Dice (gated)\ndepth: Pearson log(z),logD_s (damped)\nnormal: directed mean dot (no 0.5 base)\nper-channel continuous support; facing', '#f3e8ff')
for x1,y1,x2,y2 in [(2.9,7.97,3.25,7.97),(2.9,6.92,3.25,6.92),(6.65,6.92,7.0,7.1),(6.65,7.97,10.95,7.6),(7.0,7.42,10.95,7.4)]:
    arr(x1,y1,x2,y2)
# middle: D4 independent global proposal
ax.add_patch(Rectangle((0.1, 2.9), 14.8, 3.15, fill=False, ec='#333', lw=1.5))
ax.text(0.25, 5.78, 'B. D4/D5-INDEPENDENT GLOBAL PROPOSAL (search budget matched to D4 archived 11,795 score calls)', fontsize=10, weight='bold')
box(0.3, 4.55, 3.2, 1.0, 'Uniform multi-start SO(3) x R^3\n8 independent DE runs\npop=60, maxiter=23, no early stop\nuniform quaternion->rotvec + t~U[-2,2]^3', '#fee2e2')
box(0.3, 3.15, 3.2, 1.0, 'Budget = 8*60*24 = 11,520\npose evaluations/pair\nD4 seeds=(0,1) measured 11,795\n(delta -275, 2.3%, disclosed)', '#fee2e2')
box(3.85, 4.55, 3.3, 1.0, 'For each candidate T_s2t\nT_c2i = inv(T_s2t)\nfront/facing continuous weights\nzero-extension bilinear splat', '#fde68a')
box(3.85, 3.15, 3.3, 1.0, 'maximize\nedge_term + depth_term + normal_term\n(equal fixed weights; no data threshold)\nrecord every evaluated pose trajectory', '#fde68a')
box(7.55, 4.55, 3.2, 1.0, 'Fixed quota retention to 13 slots\none best per DE run (8) +\nround-robin next-best final-pop\n(no distance-threshold dedup)', '#e0e7ff')
box(7.55, 3.15, 3.2, 1.0, 'Global candidate pool (13)\nscores + provenance (seed/run/pop)\ncontrols: source_shuffle, weight_perm,\nrandom (same B, same quota)', '#e0e7ff')
box(11.2, 3.15, 3.45, 2.4, 'Ablations (fixed sanity only)\nfull / edge / depth / normal\nno_support / support_only\n\nCorrectness checks:\nID collisions, masked sample,\nboundary continuity, scalar=batch,\nno GT read by proposal path', '#f1f5f9')
for x1,y1,x2,y2 in [(1.9,4.55,1.9,4.15),(3.5,5.05,3.85,5.05),(3.5,3.65,3.85,3.65),(7.15,5.05,7.55,5.05),(7.15,3.65,7.55,3.65),(10.75,4.55,10.95,4.55)]:
    arr(x1,y1,x2,y2)
arr(10.75, 3.65, 11.2, 3.9)
arr(12.4, 8.1, 12.4, 5.55)
# bottom: same-budget evaluation and attribution
ax.add_patch(Rectangle((0.1, 0.1), 14.8, 2.55, fill=False, ec='#222', lw=1.5))
ax.text(0.25, 2.42, 'C. SAME-BUDGET CONTROL TABLE + OFFLINE v2 EVALUATION (GT only offline, never in proposal/selection)', fontsize=10, weight='bold')
box(0.3, 1.15, 3.4, 1.05, 'Pool 1: D4 archived (13), B=11,795\nPool 2: Global-only (13), B=11,520\nPool 3: D4 block1+block2 (<=26),\n  block2 seeds=(2,3), B~23,590', '#f1f5f9', 7.5)
box(3.95, 1.15, 3.45, 1.05, 'Pool 4: D4 + Global (<=26)\nB = 11,795 + 11,520\nsame slots & total budget as Pool 3\nreport unique exact poses', '#f1f5f9', 7.5)
box(7.65, 1.15, 3.15, 1.05, 'Selectors on every pool\nD5 top1; F1 with FIXED\nreference = original D4 13 stats\n(no re-standardization on expansion)\nold-pair order invariance check', '#f1f5f9', 7.2)
box(11.05, 1.15, 3.6, 1.05, 'Offline v2 metrics (scene-macro)\nRR/RRE/RTE/bad_pose; pool has RR1\nonly diagnostic; trajectory attribution:\nunvisited / lost / retained-not-selected', '#f1f5f9', 7.2)
ax.text(7.5, 0.55, 'Stop / go: pre-registered macro RR gain, bad non-worsening, W>L; if corrected blind searches add no basin -> stop blind search, pivot to structural-prior multi-start (B).', ha='center', fontsize=7.6, color='#333')
for x in (3.7, 7.4, 10.8):
    pass
arr(3.7,1.65,3.95,1.65); arr(7.4,1.65,7.65,1.65); arr(10.8,1.65,11.05,1.65)
plt.tight_layout(); plt.savefig('idea-stage/figures/global_proposal_flow.png', dpi=180, bbox_inches='tight')
print('saved idea-stage/figures/global_proposal_flow.png')
