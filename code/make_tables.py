import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
G='paper/gen/'
M={}
# ---- confound
C=pd.read_csv('work/confound.csv',index_col=0)
M['ConfRunAUC']=f"{C.loc['run','Channel only']:.2f}"; M['ConfRowAUC']=f"{C.loc['row','Channel only']:.2f}"
M['ConfRunAUCtr']=f"{C.loc['run','Traffic related']:.2f}"; M['ConfRunAUCall']=f"{C.loc['run','All radio']:.2f}"
# ---- detection
D=pd.read_csv('work/exp1_summary.csv')
a=D[D.fam=='All'].set_index('set')
M['NetAUC']=f"{a.loc['network','auc']:.3f}"; M['RadAUC']=f"{a.loc['radio','auc']:.3f}"; M['FusAUC']=f"{a.loc['fused','auc']:.3f}"
M['NJoint']='14,783'
fams=['BruteForce','DDOS','DoS','Web']
lines=[]
for k,lab in [('network','Network'),('radio','Radio'),('fused','Network + radio')]:
    r=D[D.set==k].set_index('fam')
    cells=[f"{r.loc['All','auc']:.3f}",f"{r.loc['All','ap']:.3f}",f"{r.loc['All','f1']:.3f}"]+[f"{r.loc[f,'auc']:.3f}" for f in fams]
    lines.append(lab+' & '+' & '.join(cells)+r' \\')
open(G+'tab_detect.tex','w').write('\n'.join(lines)+'\n')
# ---- attribution
A=pd.read_csv('work/exp4_attr_W30.csv')
P=A.groupby(['score','ND','k']).rprec.agg(['mean','std']).reset_index()
names=[('vol','Volume (mean UL rate)'),('dev','Self-deviation $\\phi_8$'),('excess','Excess $\\phi_5$'),('corr_ul','Level correlation $\\phi_1$'),('corr_d','Change correlation $\\phi_2$'),('viol','Shortfall share $\\phi_6$'),('ours_clf','Pointwise classifier, all features'),('ours','Ranker, all features'),('ours_rel','Ranker, consistency only (proposed)')]
NDs=sorted(A.ND.unique()); lines=[]
best={}
for nd in NDs:
    for k in (1,6):
        sub=P[(P.ND==nd)&(P.k==k)]; best[(nd,k)]=sub['mean'].max()
for key,lab in names:
    cells=[]
    for k in (1,6):
        for nd in NDs:
            v=P[(P.score==key)&(P.ND==nd)&(P.k==k)]['mean'].values[0]
            s=f"{v:.3f}"
            if abs(v-best[(nd,k)])<1e-9: s=r'\textbf{'+s+'}'
            cells.append(s)
    lines.append(lab+' & '+' & '.join(cells)+r' \\')
    if key=='viol': lines.append(r'\midrule')
open(G+'tab_attr.tex','w').write('\n'.join(lines)+'\n')
g=lambda s,nd,k: P[(P.score==s)&(P.ND==nd)&(P.k==k)]['mean'].values[0]
for nd in NDs:
    for k in (1,6):
        for s,tag in [('ours_rel','Attr'),('vol','Vol'),('corr_ul','Corr'),('ours','Full'),('ours_clf','Clf'),('viol','Viol'),('dev','Dev'),('excess','Exc')]:
            M[f"{tag}{['Zero','Five','Ten','Twenty'][NDs.index(nd)]}K{['one','six'][0 if k==1 else 1]}"]=f"{g(s,nd,k):.3f}"
M['NWinAttr']=str(int(A[(A.score=='ours')&(A.k==1)&(A.ND==0)].n.mean()))
# ---- NCSRD
S=pd.read_csv('work/ncsrd_splits.csv')
d=pd.read_parquet('work/ncsrd_unsup.parquet')
ep=d[d.attack_number>0].groupby('attack_number')._time.agg(['min','max']); names_e={1:'SYN',2:'ICMP',3:'UDP-frag',4:'DNS',5:'GTP-U'}
un={}
for e,(a_,b_) in ep.iterrows():
    w=d[(d._time>=a_-pd.Timedelta('2h'))&(d._time<=b_+pd.Timedelta('2h'))]; un[names_e[e]]=roc_auc_score(w.y,w.S_self.fillna(0))
for c in [1,2,3]:
    w=d[d.cell==c]; un[f'cell{c}']=roc_auc_score(w.y,w.S_self.fillna(0))
cal=d[d._time<'2024-08-18 06:00']; thr=np.nanquantile(cal.S_self,0.99); yh=d.S_self.fillna(0)>=thr
M['UnsupRec']=f"{yh[d.y==1].mean():.2f}"; M['UnsupFPR']=f"{yh[(d.y==0)&(d._time>='2024-08-18 06:00')].mean():.3f}"
for e in names_e.values():
    w=d[(d.attack_number==[k for k,v in names_e.items() if v==e][0])&(d.y==1)]; M['UnsupRec'+e.replace('-','')]=f"{(w.S_self.fillna(0)>=thr).mean():.2f}"
cols=['SYN','ICMP','UDP-frag','DNS','GTP-U','cell1','cell2','cell3']
lines=[]
for key,lab in [('absolute','Supervised, absolute'),('envelope','Supervised, envelope'),('peer','Supervised, peer'),('env+peer','Supervised, envelope + peer'),('all','Supervised, all features')]:
    r={**S[(S.split=='episode')&(S.feat==key)].set_index('test').auc.to_dict(),**S[(S.split=='cell')&(S.feat==key)].set_index('test').auc.to_dict()}
    vals=[r[c] for c in cols]; mean_e=np.mean(vals[:5]); mean_c=np.mean(vals[5:])
    lines.append(lab+' & '+' & '.join(f"{v:.3f}" for v in vals[:5])+f" & {mean_e:.3f} & "+' & '.join(f"{v:.3f}" for v in vals[5:])+f" & {mean_c:.3f}"+r' \\')
vals=[un[c] for c in cols]
lines.append(r'\midrule')
lines.append(r'Label-free $S_u$ (proposed) & '+' & '.join(f"{v:.3f}" for v in vals[:5])+f" & {np.mean(vals[:5]):.3f} & "+' & '.join(f"{v:.3f}" for v in vals[5:])+f" & {np.mean(vals[5:]):.3f}"+r' \\')
open(G+'tab_ncsrd.tex','w').write('\n'.join(lines)+'\n')
M['UnsupMinCell']=f"{min(un['cell1'],un['cell2'],un['cell3']):.3f}"
ab=S[(S.split=='cell')&(S.feat=='absolute')].set_index('test').auc
M['SupCellTwo']=f"{ab['cell2']:.3f}"; M['SupCellMean']=f"{ab.mean():.3f}"; M['UnsupCellMean']=f"{np.mean([un['cell1'],un['cell2'],un['cell3']]):.3f}"
M['UnsupGTPU']=f"{un['GTP-U']:.3f}"; M['UnsupDNS']=f"{un['DNS']:.3f}"
ep_abs=S[(S.split=='episode')&(S.feat=='absolute')].set_index('test').auc; ep_ep=S[(S.split=='episode')&(S.feat=='env+peer')].set_index('test').auc
M['SupAbsGTPU']=f"{ep_abs['GTP-U']:.3f}"; M['SupEPGTPU']=f"{ep_ep['GTP-U']:.3f}"
open(G+'macros.tex','w').write(''.join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k,v in M.items()))
print(M)
