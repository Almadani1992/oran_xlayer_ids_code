# Gated self-envelope: per UE, robust baseline over past H of samples judged normal (score below gate).
import pandas as pd, numpy as np, sys
from sklearn.metrics import roc_auc_score
d=pd.read_parquet('work/ncsrd_unsup.parquet').sort_values(['imeisv','_time']).reset_index(drop=True)
K=['lul','ul_tx','asym','ul_phr']; sign=np.array([1,1,1,-1.0])
H=int(sys.argv[1]) if len(sys.argv)>1 else 4320   # samples (~5 s each): 4320 = 6 h
GATE=3.0; WARM=360
out=np.full(len(d),np.nan)
for u,g in d.groupby('imeisv'):
    X=g[K].ffill().fillna(0).values; idx=g.index.values
    buf=[]; med=None
    for i in range(len(X)):
        if len(buf)>=WARM:
            if i%12==0 or med is None:
                B=np.array(buf[-H:]); med=np.median(B,0); iqr=np.percentile(B,75,0)-np.percentile(B,25,0)+0.1
            z=np.clip(sign*(X[i]-med)/iqr,0,50); s=z.mean(); out[idx[i]]=s
            if s<GATE: buf.append(X[i])
        else: buf.append(X[i])
        if len(buf)>2*H: buf=buf[-H:]
d['S_gate']=out; d['S_gate_ew']=d.groupby('imeisv').S_gate.transform(lambda s: s.ewm(span=12).mean())
d.to_parquet('work/ncsrd_unsup.parquet')
ep=d[d.attack_number>0].groupby('attack_number')._time.agg(['min','max']); names={1:'SYN',2:'ICMP',3:'UDP-frag',4:'DNS',5:'GTP-U'}
cal=d[d._time<'2024-08-18 06:00']
for c in ['S_self','S_gate','S_gate_ew']:
    thr=np.nanquantile(cal[c],0.99); r={'score':c,'thr':thr}
    for e,(a,b) in ep.iterrows():
        w=d[(d._time>=a-pd.Timedelta('2h'))&(d._time<=b+pd.Timedelta('2h'))]; r[names[e]]=roc_auc_score(w.y,w[c].fillna(0))
        r['rec_'+names[e]]=(w[c][w.y==1]>=thr).mean()
    for k in [1,2,3]:
        w=d[d.cell==k]; r[f'cell{k}']=roc_auc_score(w.y,w[c].fillna(0))
    yh=d[c].fillna(0)>=thr; r['rec']=yh[d.y==1].mean(); r['fpr']=yh[(d.y==0)&(d._time>='2024-08-18 06:00')].mean()
    print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})
