import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
import pandas as pd, numpy as np, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
R=pd.read_parquet('work/radio.parquet'); R['y']=(~R.session.str.startswith('Benign')).astype(int)
CH=['rsrp','rssi','rsrq','sinr','pcmax','cqi','ri']; TR=['d_ulBytes','d_dlBytes','dlMcs','ulMcs','dlBler','ulBler','phr','pucchSnr','puschSnr']
res={}
for name,F in [('Channel only',CH),('Traffic related',TR),('All radio',CH+TR)]:
    out=[]
    for seed in range(3):
        p=np.zeros(len(R)); S=R.session.values
        for s in np.unique(S):
            tr=S!=s; m=lgb.LGBMClassifier(n_estimators=150,verbose=-1,random_state=seed,subsample=0.8,subsample_freq=1,n_jobs=1).fit(R.loc[tr,F].fillna(0),R.y[tr]); p[~tr]=m.predict_proba(R.loc[~tr,F].fillna(0))[:,1]
        run=pd.DataFrame({'s':S,'p':p,'y':R.y}).groupby('s').agg(p=('p','mean'),y=('y','first'))
        out.append((roc_auc_score(R.y,p),roc_auc_score(run.y,run.p)))
    res[name]=np.array(out)
pd.DataFrame({k:[v[:,0].mean(),v[:,0].std(),v[:,1].mean(),v[:,1].std()] for k,v in res.items()},index=['row','row_sd','run','run_sd']).to_csv('work/confound.csv')
print(pd.read_csv('work/confound.csv'))
fig,axs=plt.subplots(1,3,figsize=(FULL,2.1),gridspec_kw={'width_ratios':[1,1,1.25]})
for ax,c,lab,tag in [(axs[0],'rsrp','RSRP (dBm)','(a)'),(axs[1],'sinr','SINR (dB)','(b)')]:
    data=[R.loc[R.y==0,c].dropna(),R.loc[R.y==1,c].dropna()]
    bp=ax.boxplot(data,widths=0.55,patch_artist=True,showfliers=False,medianprops=dict(color='black',lw=1))
    for patch,(col,h) in zip(bp['boxes'],[HB[4],HB[0]]): patch.set_facecolor(col); patch.set_hatch(h); patch.set_edgecolor('black'); patch.set_linewidth(0.6)
    ax.set_xticks([1,2]); ax.set_xticklabels(['Benign runs\n(May)','Attack runs\n(Jun/Jul)']); ax.set_ylabel(lab)
    ax.text(0.04,0.96,tag,transform=ax.transAxes,va='top')
ax=axs[2]; x=np.arange(3); w=0.36
for j,(lab,idx,(col,h)) in enumerate([('Per sample',0,HB[0]),('Per run',1,HB[1])]):
    m=[res[k][:,idx].mean() for k in res]; sd=[res[k][:,idx].std() for k in res]
    b=ax.bar(x+(j-0.5)*w,m,w,yerr=sd,capsize=2,color=col,hatch=h,edgecolor='black',lw=0.5,label=lab,error_kw=dict(lw=0.6))
    for xx,v in zip(x+(j-0.5)*w,m): ax.text(xx,v+0.02,f'{v:.2f}',ha='center',fontsize=5.8)
ax.set_xticks(x); ax.set_xticklabels(list(res),fontsize=6.6); ax.set_ylim(0.4,1.05); ax.set_ylabel('AUC: benign vs attack run')
ax.axhline(0.5,color='0.4',ls=':',lw=0.7); leg(ax,loc='lower right',ncol=2,fontsize=6)
ax.text(0.04,0.96,'(c)',transform=ax.transAxes,va='top')
plt.tight_layout(w_pad=0.8); save(fig,'fig_confound')
