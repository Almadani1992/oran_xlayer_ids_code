import pandas as pd, numpy as np
X=pd.read_parquet('work/net_units.parquet'); R=pd.read_parquet('work/radio.parquet')
M=pd.read_csv('work/ue_map.csv')
day={'07-01':{'172.16.0.3':4,'172.16.0.4':5}}
REF={}
for s in X.session.unique():
    c=s.split('__')[0]
    if s=='DDOS__ddos_ack_hping3': REF[s]={'172.16.0.3':2,'172.16.0.4':15}
    elif c in('DDOS',) or s=='DoS__slowloris2': REF[s]={'172.16.0.3':4,'172.16.0.4':5}
    elif c in('Web','BruteForce'): REF[s]={'172.16.0.2':1}
M2=M.dropna(subset=['ip']).sort_values('rho').groupby('session').tail(1).set_index('session')
rows=[]
for s,mp in REF.items():
    if s not in M2.index: continue
    lag=int(M2.loc[s,'lag']); rs=s.replace('tcp_nping','tcp_npig')
    x=X[(X.session==s)&(X.ip.isin(mp))].copy(); x['ue_id']=x.ip.map(mp); x['t']=x.sec+lag
    r=R[R.session==rs].groupby(['ue_id','t']).mean(numeric_only=True).reset_index()
    j=r.merge(x.drop(columns=['ue_id']).assign(ue_id=x.ue_id),on=['ue_id','t'],how='left')
    j['session']=s; j['cls']=s.split('__')[0]; j['attack']=s.split('__')[1]
    netcols=[c for c in X.columns if c not in('ip','sec','session','cls','attack','ue_id','lag')]
    j[netcols]=j[netcols].fillna(0)
    rows.append(j)
J=pd.concat(rows,ignore_index=True)
J['y']=((J.vpk>0)).astype(int)
J.to_parquet('work/joint.parquet')
print(J.shape); print(J.groupby(['session','ue_id']).y.agg(['size','mean']).round(2).to_string())
