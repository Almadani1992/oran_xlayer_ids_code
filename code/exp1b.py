import pandas as pd, numpy as np, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
J=pd.read_parquet('work/joint.parquet').sort_values(['session','ue_id','t'])
RAD=['d_ulBytes','d_dlBytes','dlMcs','dlBler','ulMcs','ulBler','ri','phr','rsrq','sinr','rsrp','rssi','cqi','pucchSnr','puschSnr']
NET=['pk','by','pay','syn','synack','ackonly','rst','fin','psh','udp','icmp','oth','small','nonue','p80','p443','p21','p22','p53','ndip','ndport','nsport']+[c for c in J.columns if c.startswith('dl_')]
def roll(df,cols,w=5):
    g=df.groupby(['session','ue_id'])[cols]
    m=g.transform(lambda s: s.rolling(w,min_periods=1).mean()); sd=g.transform(lambda s: s.rolling(w,min_periods=1).std()).fillna(0)
    m.columns=[c+'_m5' for c in cols]; sd.columns=[c+'_s5' for c in cols]; return pd.concat([m,sd],axis=1)
J[RAD]=J[RAD].fillna(0)
J=pd.concat([J,roll(J,RAD),roll(J,NET)],axis=1)
RADF=RAD+[c+'_m5' for c in RAD]+[c+'_s5' for c in RAD]; NETF=NET+[c+'_m5' for c in NET]+[c+'_s5' for c in NET]
sets={'network':NETF,'radio':RADF,'fused':NETF+RADF}
y=J.y.values; S=J.session.values
out={}
for name,F in sets.items():
    p=np.zeros(len(J))
    for s in np.unique(S):
        tr=S!=s; te=S==s
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,subsample=0.8,colsample_bytree=0.8,verbose=-1,random_state=0,n_jobs=1)
        m.fit(J.loc[tr,F],y[tr]); p[te]=m.predict_proba(J.loc[te,F])[:,1]
    out[name]=p
    print(f"{name:8s} AUC={roc_auc_score(y,p):.4f} AP={average_precision_score(y,p):.4f} F1={f1_score(y,p>0.5):.4f} macroF1={f1_score(y,p>0.5,average='macro'):.4f}")
J2=J[['session','ue_id','t','y','attack','cls']].copy()
for k,v in out.items(): J2['p_'+k]=v
J2.to_parquet('work/exp1_preds.parquet')
print(J2.groupby('session').apply(lambda d: pd.Series({k: f1_score(d.y,d['p_'+k]>0.5,average='macro') for k in sets})).round(3).to_string())
rows=[]
for k in sets:
    p=J2['p_'+k]; rows.append(dict(set=k,fam='All',auc=roc_auc_score(J2.y,p),ap=average_precision_score(J2.y,p),f1=f1_score(J2.y,p>0.5)))
    for fam,g in J2.groupby('cls'):
        rows.append(dict(set=k,fam=fam,auc=roc_auc_score(g.y,g['p_'+k]),ap=average_precision_score(g.y,g['p_'+k]),f1=f1_score(g.y,g['p_'+k]>0.5)))
pd.DataFrame(rows).to_csv('work/exp1_summary.csv',index=False); print(pd.DataFrame(rows).round(3).to_string())
