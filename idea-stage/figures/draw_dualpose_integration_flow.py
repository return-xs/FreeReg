import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
fig,ax=plt.subplots(figsize=(14,9.2)); ax.set_xlim(0,14); ax.set_ylim(0,9.2); ax.axis('off')
def box(x,y,w,h,txt,fc):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',fc=fc,ec='#333',lw=1.1))
 ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=8.0,wrap=True)
def arr(x1,y1,x2,y2):
 ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.3,color='#333'))
# actual P4 panel
ax.add_patch(Rectangle((0.1,5.15),13.8,3.85,fill=False,ec='#666',lw=1.2,ls='--'))
ax.text(0.25,8.75,'ACTUAL P4 DIAGNOSTIC (executed; diagnostic only, not method)',fontsize=10,weight='bold',color='#333')
box(0.3,7.4,2.2,1.15,'Inputs + D1-D3\nstructural caches\nP/N/wP/tr; Q/N/wQ/tr','#dbeafe')
box(0.3,5.6,2.2,1.15,'Frozen RoMa outputs\nB: RGB<->render-depth\nE: edge-map<->edge-map','#fee2e2')
box(2.9,7.4,2.8,1.15,'A: saved TF_GLOBAL pose\nfrom TF_GLOBAL_CONF_ADAP_V2\n(not rerun DE in P4)','#dcfce7')
box(2.9,5.6,2.8,1.15,'B / E poses + saved\n2D-3D correspondences\n(original target ID map)','#fde68a')
box(6.2,7.4,2.8,1.15,'P4 check 1: existing\nobj_search.refine_icp\non A/B/E (diagnostic)','#e0e7ff')
box(6.2,5.6,2.8,1.15,'P4 check 2: fused B+E\ncorrespondences -> same\nthreshold-free solver','#e0e7ff')
box(9.5,7.4,4.1,1.15,'P4 check 3: selection diagnostics\nD4/D5 score; own match loss;\ncross evidence (none > B on this sample)','#f1f5f9')
box(9.5,5.6,4.1,1.15,'P4 outcome (20 pairs, diagnostic only):\nA/B/E RR 3/12/9; oracle union 15;\nrefine A/B/E 2/3/3; fused 10','#f1f5f9')
arr(2.5,7.95,2.9,7.95); arr(2.5,6.15,2.9,6.15)
arr(5.7,7.95,6.2,7.95); arr(5.7,6.15,6.2,6.15)
arr(9.0,7.95,9.5,7.95); arr(9.0,6.15,9.5,6.15)
# proposed panel
ax.add_patch(Rectangle((0.1,0.1),13.8,4.85,fill=False,ec='#333',lw=1.4))
ax.text(0.25,4.72,'PROPOSED RUNTIME INTEGRATION (planned, NOT implemented; contracts pending: raw readout, Ks/Kt, fit/verification)',fontsize=10,weight='bold',color='#222')
box(0.3,2.9,2.2,1.4,'Allowed inputs\nsource RGB + Ks + DA3\ntarget cloud + Kt\n(no GT/anno; no FreeReg)','#dbeafe')
box(2.8,3.8,3.0,1.15,'Branch A: existing D1-D5\nkeep default output; export all\nexisting candidates + provenance\n(no dedup/provenance today)','#dcfce7')
box(2.8,2.45,3.0,1.15,'Branch B (RGB<->render depth)\nBranch C (edge-map RoMa)\nFIXED-FIT generate poses/corr;\nsealed VERIFICATION groups','#fee2e2')
box(0.3,0.7,2.2,1.25,'Corresponding split\nfixed BEFORE proposals\ngroup by query/target ID\nfit vs sealed verification','#fde68a')
box(6.3,3.8,3.0,1.15,'Interface I: proposal pool\nA candidates + B/C/Fused parents\n+ children; keep provenance,\nparent T and fixed budgets','#e0e7ff')
box(6.3,2.45,3.0,1.15,'H4: joint objective fit\nE_fit(T)=λg E_struct + λc L_corr(T;C_fit)\nsource pixel - original target 3D;\nNO reweight by edge product;\nNO existing refine_icp overwrite','#f3e8ff')
box(9.75,3.8,3.85,1.15,'Interface II: common verification\nsame fixed query/anchor/kernel/null;\nall candidates same score;\nno obs dropped per candidate; robust energy','#e0e7ff')
box(9.75,2.45,3.85,1.15,'Candidate selector\n(continuous robust score / optional\nconsensus; no threshold;\nunverified mechanism)','#f1f5f9')
box(6.3,0.65,3.0,1.15,'Interface III: optional, NOT impl.\nStage3 after selection: use FIT anchors\nonly for depth calibration + small SE3;\nkeep sealed verification; zero-cal control;\nmust define how depth enters 3D/ray constraint','#f3e8ff')
box(9.75,0.65,3.85,1.15,'Output\nselected T / candidate weights;\nreport RR/RRE/RTE(all valid poses)/\nbad_pose/IR/FMR if corr;\nfull end-to-end timing','#f1f5f9')
arr(2.4,3.6,2.8,4.05); arr(2.4,3.25,2.8,3.05); arr(2.4,2.0,2.8,2.6) if False else None
arr(5.8,4.38,6.3,4.38); arr(5.8,3.03,6.3,4.0)
arr(1.4,2.9,1.4,1.95); arr(2.5,1.3,6.3,3.9)
arr(9.3,4.38,9.75,4.38); arr(9.3,3.03,9.75,4.0)
arr(8.0,3.8,9.75,4.2) if False else None
arr(11.6,3.8,11.6,3.6); arr(11.6,2.45,11.6,1.8)
arr(9.3,0.9,9.75,0.9) if False else None
arr(9.3,1.3,9.75,1.25)
ax.text(7.0,0.28,'Note: refined/fused/selected poses are candidate outputs; all verification groups must be fixed before any proposal/optimization and never reused as fit data (Stage3 must use fit or a separately sealed split).',ha='center',fontsize=7.6,color='#444')
plt.tight_layout(); plt.savefig('idea-stage/figures/dualpose_integration_flow.png',dpi=180,bbox_inches='tight')
print('saved')
