import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
import pandas as pd, numpy as np, matplotlib.dates as mdates
from sklearn.metrics import roc_auc_score
d=pd.read_parquet('work/ncsrd_unsup.parquet')
S=pd.read_csv('work/ncsrd_splits.csv')
fig,axs=plt.subplots(1,2,figsize=(FULL,2.25),gridspec_kw={'width_ratios':[1.35,1]})
ax=axs[0]
a,b=pd.Timestamp('2024-08-21 15:30'),pd.Timestamp('2024-08-21 19:30')
w=d[(d._time>=a)&(d._time<=b)]
cal=d[d._time<'2024-08-18 06:00']; thr=np.nanquantile(cal.S_self,0.99)
for imei,lab,c,ls in [(3557821101183501,'Hotspot (attacker)',ML[1],'-'),(8642840401594200,'CPE box (attacker)',ML[3],'-'),(8628490433231158,'Phone (benign, heavy UL)',ML[0],'--')]:
    x=w[w.imeisv==imei].set_index('_time').S_self.rolling('2min').mean()
    ax.plot(x.index,x.values,color=c,ls=ls,lw=1.0,label=lab)
ax.axhline(thr,color='black',lw=0.7,ls=':'); ax.text(a+pd.Timedelta('5min'),thr*1.15,'threshold',fontsize=6)
ax.axvspan(pd.Timestamp('2024-08-21 17:00'),pd.Timestamp('2024-08-21 18:00'),color='0.85',zorder=0); ax.text(pd.Timestamp('2024-08-21 17:05'),0.52,'GTP-U flood',transform=ax.get_xaxis_transform(),fontsize=6.3)
ax.set_yscale('symlog',linthresh=1); ax.set_ylim(0,40); ax.set_ylabel('Self-envelope score $S_u(t)$'); ax.set_xlabel('21 Aug 2024 (local time)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M')); ax.set_xlim(a,b)
leg(ax,loc='lower right',bbox_to_anchor=(1,0.12),fontsize=6.2); ax.text(0.98,0.96,'(a)',transform=ax.transAxes,ha='right',va='top')
ax=axs[1]
names=['SYN','ICMP','UDP-frag','DNS','GTP-U']
ep=d[d.attack_number>0].groupby('attack_number')._time.agg(['min','max'])
unsup=[]
for e,(a_,b_) in ep.iterrows():
    ww=d[(d._time>=a_-pd.Timedelta('2h'))&(d._time<=b_+pd.Timedelta('2h'))]; unsup.append(roc_auc_score(ww.y,ww.S_self.fillna(0)))
E=S[S.split=='episode'].pivot(index='test',columns='feat',values='auc').loc[names]
series=[('Supervised, absolute',E['absolute'].values),('Supervised, env.+peer',E['env+peer'].values),('Label-free $S_u$',np.array(unsup))]
x=np.arange(len(names)); wd=0.26
for j,(lab,v) in enumerate(series):
    col,h=HB[j]; ax.bar(x+(j-1)*wd,v,wd,color=col,hatch=h,edgecolor='black',lw=0.5,label=lab)
ax.set_xticks(x); ax.set_xticklabels(names,fontsize=6.8); ax.set_ylim(0.4,1.13); ax.set_ylabel('AUC (held-out attack type)')
leg(ax,loc='lower left',fontsize=6); ax.text(0.98,0.97,'(b)',transform=ax.transAxes,ha='right',va='top')
plt.tight_layout(w_pad=1.0); save(fig,'fig_ncsrd')
print(dict(zip(names,np.round(unsup,3))), 'thr',thr)
