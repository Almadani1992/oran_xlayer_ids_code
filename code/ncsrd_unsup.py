import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
d=pd.read_parquet('work/ncsrd_feat.parquet').sort_values(['imeisv','_time']).reset_index(drop=True)
d['asym']=d.lul-d.ldl
d=d.set_index('_time')
for c in ['asym','ul_retx_r','dl_mcs']:
    g=d.groupby('imeisv')[c]
    med=g.transform(lambda s: s.shift(1).rolling('6h',min_periods=60).median())
    q75=g.transform(lambda s: s.shift(1).rolling('6h',min_periods=60).quantile(0.75)); q25=g.transform(lambda s: s.shift(1).rolling('6h',min_periods=60).quantile(0.25))
    d['env_'+c]=(d[c]-med)/(q75-q25+0.1)
d=d.reset_index()
P=lambda x: np.clip(x.fillna(0),0,50)
comp={'ul':P(d.env_lul),'tx':P(d.env_ul_tx),'asym':P(d.env_asym),'phr':P(-d.env_ul_phr)}
d['S_self']=(comp['ul']+comp['tx']+comp['asym']+comp['phr'])/4
d['S_peer']=np.clip(d.peer_lul,0,None)+np.clip(d.peer_lul-d.peer_ldl,0,None)
d['S']=d.S_self*(1+np.clip(d.peer_lul-d.peer_ldl,0,None))
for c in ['S_self','S_peer','S']:
    d[c+'_ew']=d.groupby('imeisv')[c].transform(lambda s: s.ewm(span=12).mean())
d.to_parquet('work/ncsrd_unsup.parquet')
ep=d[d.attack_number>0].groupby('attack_number')._time.agg(['min','max']); names={1:'SYN',2:'ICMP',3:'UDP-frag',4:'DNS',5:'GTP-U'}
cal=d[d._time<'2024-08-18 06:00']
rows=[]
for c in ['S_self','S_peer','S','S_self_ew','S_ew','env_lul','asym','lul']:
    thr=np.nanquantile(cal[c],0.999)
    r={'score':c}
    for e,(a,b) in ep.iterrows():
        w=d[(d._time>=a-pd.Timedelta('2h'))&(d._time<=b+pd.Timedelta('2h'))]
        r[names[e]]=roc_auc_score(w.y,w[c].fillna(0))
    for k in [1,2,3]:
        w=d[d.cell==k]; r[f'cell{k}']=roc_auc_score(w.y,w[c].fillna(0))
    yh=d[c].fillna(0)>=thr; r['rec']=yh[d.y==1].mean(); r['fpr']=yh[(d.y==0)&(d._time>='2024-08-18 06:00')].mean()
    r['rec_GTPU']=yh[(d.y==1)&(d.attack_number==5)].mean()
    rows.append(r)
print(pd.DataFrame(rows).round(3).to_string())
