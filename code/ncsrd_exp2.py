import pandas as pd, numpy as np, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
d=pd.read_parquet('work/ncsrd_feat.parquet')
ABS=['lul','ldl','ul_mcs','dl_mcs','ul_phr','pusch_snr','cqi','ri','ul_retx_r','dl_retx_r','ul_tx','dl_tx']
ENV=[c for c in d.columns if c.startswith('env_')]; PEER=['peer_lul','peer_ldl','ul_share','asym']
sets={'absolute':ABS,'envelope':ENV,'peer':PEER,'env+peer':ENV+PEER,'all':ABS+ENV+PEER}
dev={8642840401612300:'RPi',8642840401624200:'RPi',8642840401594200:'CPE',8677660403123800:'Router',3557821101183501:'Hotspot'}
d['dtype']=d.imeisv.map(dev).fillna('Phone')
names={1:'SYN',2:'ICMP',3:'UDP-frag',4:'DNS',5:'GTP-U'}
ep=d[d.attack_number>0].groupby('attack_number')._time.agg(['min','max'])
def fit_eval(tr,te,F,seed=0):
    m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,random_state=seed)
    m.fit(d.loc[tr,F],d.y[tr]); ptr=m.predict_proba(d.loc[tr&(d.y==0),F])[:,1]; thr=np.quantile(ptr,0.99)
    p=m.predict_proba(d.loc[te,F])[:,1]; y=d.y[te].values; yh=p>=thr
    return dict(auc=roc_auc_score(y,p) if 0<y.sum()<len(y) else np.nan, ap=average_precision_score(y,p), f1=f1_score(y,yh),
                rec=yh[y==1].mean(), fpr=yh[y==0].mean())
res=[]
for e,(a,b) in ep.iterrows():
    te=(d._time>=a-pd.Timedelta('2h'))&(d._time<=b+pd.Timedelta('2h'))
    tr=~((d._time>=a-pd.Timedelta('4h'))&(d._time<=b+pd.Timedelta('4h')))
    for k,F in sets.items(): res.append(dict(split='episode',test=names[e],feat=k,**fit_eval(tr,te,F)))
for c in [1,2,3]:
    te=d.cell==c; tr=~te
    for k,F in sets.items(): res.append(dict(split='cell',test=f'cell{c}',feat=k,**fit_eval(tr,te,F)))
for t in ['RPi','CPE','Router','Hotspot']:
    te=d.dtype.isin([t,'Phone']); tr=d.dtype!=t   # benign phones stay in both (different times are not separated here)
    for k,F in sets.items(): res.append(dict(split='device',test=t,feat=k,**fit_eval(tr&(d.dtype!='Phone')|(tr&(d._time.dt.day%2==0)),te&((d.dtype==t)|(d._time.dt.day%2==1)),F)))
R=pd.DataFrame(res); R.to_csv('work/ncsrd_splits.csv',index=False)
for m in ['auc','f1','rec','fpr']:
    print(m); print(R.pivot_table(index=['split','test'],columns='feat',values=m).round(3).to_string())
