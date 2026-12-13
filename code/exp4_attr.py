# Attribution of N6-side (post-NAT) attack traffic to radio UEs, with real decoy UE traces.
import pandas as pd, numpy as np, lightgbm as lgb, warnings, sys; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
J=pd.read_parquet('work/joint.parquet'); R=pd.read_parquet('work/radio.parquet')
KP=['d_ulBytes','ulMcs','phr','puschSnr','ulBler']
W=int(sys.argv[1]); STEP=int(sys.argv[2]); PRE=30
pool=[];psrc=[]
JS={s.replace('tcp_nping','tcp_npig'):s for s in J.session.unique()}
for (s,u),d in R.groupby(['session','ue_id']):
    d=d.groupby('t')[KP].mean().reindex(range(d.t.min(),d.t.max()+1)).ffill().fillna(0)
    if len(d)>300: pool.append(d.values); psrc.append(JS.get(s,s))
def pc(a,b):
    return 0.0 if (a.std()==0 or b.std()==0) else float(np.corrcoef(a,b)[0,1])
def feats(a,apre,K,H):
    ul=np.log1p(np.clip(K[:,0],0,None)); la=np.log1p(a); hu=np.log1p(np.clip(H[:,0],0,None))
    med=np.median(hu); iqr=np.subtract(*np.percentile(hu,[75,25]))+0.5
    da,du=np.diff(la),np.diff(ul)
    cd=0.0 if (da.std()==0 or du.std()==0) else float(spearmanr(da,du)[0])
    c=max(pc(la[max(0,-g):len(la)-max(0,g)], ul[max(0,g):len(ul)-max(0,-g)]) for g in (-1,0,1))
    # step consistency: change in attack volume vs change in candidate radio volume (window vs preceding PRE s)
    dA=np.log1p(a.mean())-np.log1p(apre.mean()); dU=ul.mean()-hu.mean()
    exc=np.clip(K[:,0],0,None).sum()-np.median(np.clip(H[:,0],0,None))*len(a)   # excess radio bytes over own baseline
    viol=float(np.mean(np.clip(K[:,0],0,None) < 0.3*a))
    return dict(viol=viol, corr_ul=c,corr_d=cd,onoff=pc((a>0).astype(float),ul),corr_mcs=pc(la,K[:,1]),corr_phr=pc(la,-K[:,2]),corr_snr=pc(la,K[:,3]),
                cover=np.log1p(np.clip(K[:,0],0,None).sum())-np.log1p(a.sum()), excess=np.sign(exc)*np.log1p(abs(exc))-np.log1p(a.sum()),
                dev=(ul.mean()-med)/iqr, step=dU*np.sign(dA) if abs(dA)>0.5 else 0.0, vol=ul.mean())
def build(ND,seed):
    rng=np.random.default_rng(seed); rows=[]
    for s,d in J.groupby('session'):
        ues=sorted(d.ue_id.unique()); ts=np.arange(d.t.min(),d.t.max()+1)
        A=d.groupby('t').vby.sum().reindex(ts).fillna(0).values
        V={u:d[d.ue_id==u].set_index('t').vby.reindex(ts).fillna(0).values for u in ues}
        Kp={u:d[d.ue_id==u].set_index('t')[KP].reindex(ts).ffill().bfill().fillna(0).values for u in ues}
        dec=[]
        for k in range(ND):   # continuous decoy streams covering the session timeline
            for _ in range(200):
                pi=rng.integers(len(pool))
                if psrc[pi]==s: continue
                tr=pool[pi]
                if len(tr)>=len(ts): st=rng.integers(0,len(tr)-len(ts)+1); dec.append((tr[st:st+len(ts)],psrc[pi])); break
                elif _>150: reps=int(np.ceil(len(ts)/len(tr)))+1; dec.append((np.vstack([tr]*reps)[:len(ts)],psrc[pi])); break
        cands=[(f'ue{u}','',Kp[u],V[u]) for u in ues]+[(f'd{k}',dec[k][1],dec[k][0],None) for k in range(ND)]
        for w0 in range(PRE,len(ts)-W+1,STEP):
            a=A[w0:w0+W]
            if (a>0).sum()<max(3,W//5): continue
            tot=a.sum()
            for name,isd,K,v in cands:
                y=0 if v is None else int(v[w0:w0+W].sum()>=0.1*tot)
                rows.append(dict(session=s,w0=w0,cand=name,src=isd,decoy=int(isd!=''),y=y,**feats(a,A[w0-PRE:w0],K[w0:w0+W],K[w0-PRE:w0])))
    return pd.DataFrame(rows)
FULL=['viol','corr_ul','corr_d','onoff','corr_mcs','corr_phr','corr_snr','cover','excess','dev','step','vol']
REL=[f for f in FULL if f!='vol']
def score_cv(D,F,seed,rank=True):
    D=D.copy(); D['g']=D.session+'|'+D.w0.astype(str)
    C=D.groupby('g')[F].transform(lambda x: x-x.mean()); C.columns=[c+'_c' for c in F]
    X=pd.concat([D[F],C],axis=1); p=np.zeros(len(D))
    for s in D.session.unique():
        tr=((D.session!=s)&(D.src!=s)).values; te=(D.session==s).values
        if rank:
            Dt=D[tr]; order=np.argsort(Dt.g.values,kind='stable'); Xt=X[tr].iloc[order]; yt=Dt.y.values[order]
            grp=Dt.g.values[order]; _,cnt=np.unique(grp,return_counts=True)
            m=lgb.LGBMRanker(n_estimators=300,learning_rate=0.05,num_leaves=15,min_child_samples=20,verbose=-1,random_state=seed).fit(Xt,yt,group=cnt)
            p[te]=m.predict(X[te])
        else:
            m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=30,verbose=-1,random_state=seed).fit(X[tr],D.y[tr])
            p[te]=m.predict_proba(X[te])[:,1]
    return p
def evaluate(D,col,kmax=6):
    out={}
    for k in range(1,kmax+1):
        hits=[]
        for s,g in D.groupby('session'):
            ws=sorted(g.w0.unique())
            for i in range(0,len(ws)-k+1,k):   # non-overlapping episodes of k consecutive windows
                e=g[g.w0.isin(ws[i:i+k])]
                sc=e.groupby('cand')[col].mean(); yy=e.groupby('cand').y.max()
                if yy.sum()==0: continue
                top=sc.sort_values(ascending=False).index; m=int(yy.sum())
                hits.append(yy[top[:m]].mean())
        out[k]=(np.mean(hits),len(hits))
    return out
res=[]
for ND in [0,5,10,20]:
    for seed in [0,1,2]:
        D=build(ND,seed); D['viol']=-D['viol']
        D['ours']=score_cv(D,FULL,seed); D['ours_rel']=score_cv(D,REL,seed); D['ours_clf']=score_cv(D,FULL,seed,rank=False)
        for col in ['vol','dev','corr_ul','corr_d','viol','excess','ours_clf','ours_rel','ours']:
            for k,(v,n) in evaluate(D,col).items(): res.append(dict(W=W,ND=ND,seed=seed,score=col,k=k,rprec=v,n=n))
    r=pd.DataFrame(res); r=r[r.ND==ND]
    print('ND',ND); print(r.pivot_table(index='score',columns='k',values='rprec',aggfunc='mean').round(3).to_string(),flush=True)
pd.DataFrame(res).to_csv(f'work/exp4_attr_W{W}.csv',index=False)
