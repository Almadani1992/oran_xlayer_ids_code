import pandas as pd, numpy as np, glob, os
from scipy.optimize import linear_sum_assignment
R=pd.read_parquet('work/radio.parquet')
FEAT=['pk','by','pay','syn','synack','ackonly','rst','fin','psh','udp','icmp','oth','small','nonue','p80','p443','p21','p22','p53','ndip','ndport','nsport']
def net_units(b):
    N=pd.read_csv(f'work/net/{b}.csv')
    U=N[N.dir==0]; D=N[N.dir==1]
    dom=U.groupby(['teid','ueip']).pk.sum().reset_index().sort_values('pk').groupby('teid').tail(1).set_index('teid').ueip
    U=U.assign(ip=U.teid.map(dom))
    ul=U.groupby(['ip','sec'])[FEAT+['vpk','vby']].sum()
    # spoof share: packets whose inner src differs from tunnel's dominant address
    U2=U.assign(sp=np.where(U.ueip!=U.ip,U.pk,0)); ul['spoof']=U2.groupby(['ip','sec']).sp.sum()
    dl=D[D.ueip!='0.0.0.0'].groupby(['ueip','sec'])[FEAT].sum(); dl.index.names=['ip','sec']; dl.columns=['dl_'+c for c in dl.columns]
    X=ul.join(dl,how='outer').fillna(0).reset_index()
    big=X.groupby('ip').pk.sum(); X=X[X.ip.isin(big[big>200].index)]
    return X
rows=[];maps=[]
for f in sorted(glob.glob('work/net/*.csv')):
    b=os.path.basename(f)[:-4]; s=b.replace('tcp_nping','tcp_npig')
    X=net_units(b); X['session']=b; X['cls']=b.split('__')[0]; X['attack']=b.split('__')[1]
    if s not in set(R.session):
        rows.append(X); continue
    r=R[R.session==s]; rad=r.groupby(['ue_id','t']).d_ulBytes.sum().unstack(0)
    ul=X.pivot_table(index='sec',columns='ip',values='by',aggfunc='sum').fillna(0)
    lo,hi=max(ul.index.min(),rad.index.min()),min(ul.index.max(),rad.index.max())
    if hi-lo<60:
        rows.append(X); maps.append((b,None,None,None,None,int(hi-lo))); continue
    idx=np.arange(lo,hi+1); ips=list(ul.columns); ues=list(rad.columns)
    S=np.full((len(ips),len(ues)),-1.0); L=np.zeros_like(S,dtype=int)
    for i,ip in enumerate(ips):
        a=np.log1p(ul[ip].reindex(idx).fillna(0).values)
        for j,u in enumerate(ues):
            for lag in range(-5,6):
                c=rad[u].reindex(idx+lag).values; m=~np.isnan(c)
                if m.sum()<60 or a[m].std()==0 or np.nanstd(c)==0: continue
                rho=np.corrcoef(a[m],np.log1p(c[m]))[0,1]
                if rho>S[i,j]: S[i,j]=rho; L[i,j]=lag
    ri,ci=linear_sum_assignment(-S)
    m={}
    for i,j in zip(ri,ci):
        maps.append((b,ips[i],ues[j],round(S[i,j],3),int(L[i,j]),int(hi-lo)))
        if S[i,j]>=0.5: m[ips[i]]=(ues[j],L[i,j])
    X['ue_id']=X.ip.map(lambda z: m.get(z,(np.nan,0))[0]); X['lag']=X.ip.map(lambda z: m.get(z,(np.nan,0))[1])
    rows.append(X)
J=pd.concat(rows,ignore_index=True)
J.to_parquet('work/net_units.parquet')
M=pd.DataFrame(maps,columns=['session','ip','ue_id','rho','lag','overlap_s']); M.to_csv('work/ue_map.csv',index=False); print(M.to_string())
print(J.shape)
