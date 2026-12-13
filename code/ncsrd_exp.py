import pandas as pd, numpy as np, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
d=pd.read_parquet('work/ncsrd.parquet').dropna(subset=['_time']).sort_values(['imeisv','_time']).reset_index(drop=True)
d['ul_retx_r']=d.ul_retx/(d.ul_tx+1); d['dl_retx_r']=d.dl_retx/(d.dl_tx+1)
d['lul']=np.log1p(d.ul_bitrate); d['ldl']=np.log1p(d.dl_bitrate)
ABS=['lul','ldl','ul_mcs','dl_mcs','ul_phr','pusch_snr','cqi','ri','ul_retx_r','dl_retx_r','ul_tx','dl_tx']
# self-envelope: causal robust deviation from the UE's own past 6 h
d=d.set_index('_time')
ENV=[]
for c in ['lul','ldl','ul_mcs','ul_phr','pusch_snr','ul_tx']:
    g=d.groupby('imeisv')[c]
    med=g.transform(lambda s: s.shift(1).rolling('6h',min_periods=60).median())
    q75=g.transform(lambda s: s.shift(1).rolling('6h',min_periods=60).quantile(0.75)); q25=g.transform(lambda s: s.shift(1).rolling('6h',min_periods=60).quantile(0.25))
    d['env_'+c]=(d[c]-med)/(q75-q25+0.1); ENV.append('env_'+c)
d=d.reset_index()
# peer-relative: compare with other UEs of the same cell in the same 5-s slot
d['slot']=d._time.dt.floor('5s')
g=d.groupby(['cell','slot'])
d['peer_lul']=d.lul-g.lul.transform('median'); d['peer_ldl']=d.ldl-g.ldl.transform('median')
d['ul_share']=d.ul_bitrate/(g.ul_bitrate.transform('sum')+1); d['asym']=d.lul-d.ldl
PEER=['peer_lul','peer_ldl','ul_share','asym']
d.to_parquet('work/ncsrd_feat.parquet')
ep=d[d.attack_number>0].groupby('attack_number')._time.agg(['min','max'])
names={1:'SYN',2:'ICMP',3:'UDP-frag',4:'DNS',5:'GTP-U'}
sets={'absolute':ABS,'envelope':ENV,'peer':PEER,'env+peer':ENV+PEER,'all':ABS+ENV+PEER}
res=[]
for e,(a,b) in ep.iterrows():
    te=(d._time>=a-pd.Timedelta('2h'))&(d._time<=b+pd.Timedelta('2h'))
    tr=~((d._time>=a-pd.Timedelta('4h'))&(d._time<=b+pd.Timedelta('4h')))
    for k,F in sets.items():
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,random_state=0)
        m.fit(d.loc[tr,F],d.y[tr]); p=m.predict_proba(d.loc[te,F])[:,1]; y=d.y[te]
        res.append(dict(test=names[e],feat=k,auc=roc_auc_score(y,p),ap=average_precision_score(y,p),f1=f1_score(y,p>0.5)))
R=pd.DataFrame(res); print(R.pivot(index='test',columns='feat',values='auc').round(3).to_string()); print(R.pivot(index='test',columns='feat',values='f1').round(3).to_string())
R.to_csv('work/ncsrd_loeo.csv',index=False)
