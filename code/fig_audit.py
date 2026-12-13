import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
import json,glob,os,pandas as pd,numpy as np,matplotlib.dates as mdates
R=pd.read_parquet('work/radio.parquet')
rad=R.groupby('session').timestamp.agg(['min','max'])/1000
net={}
for f in glob.glob('work/net/*.csv'):
    b=os.path.basename(f)[:-4]; s=pd.read_csv(f,usecols=['sec']).sec; net[b.replace('tcp_nping','tcp_npig')]=(s.min(),s.max())
fam={'Benign':ML[4],'BruteForce':ML[1],'DDOS':ML[0],'DoS':ML[3],'Web':ML[2]}
fig,axs=plt.subplots(1,2,figsize=(FULL,2.55),gridspec_kw={'width_ratios':[1.05,1]})
ax=axs[0]
rows=[]
for s in sorted(set(net)&set(rad.index)):
    a=net[s]; b=rad.loc[s]; ov=min(a[1],b['max'])-max(a[0],b['min'])
    off=max(abs(a[0]-b['min']),1)/3600.0
    rows.append((s,off,ov>60))
rows.sort(key=lambda r:r[1])
for i,(s,off,ok) in enumerate(rows):
    c=fam[s.split('__')[0]]
    ax.scatter(off,i,s=20,marker='o' if ok else 'X',color=c,edgecolors='black',linewidths=0.4,zorder=3)
    ax.plot([1/3600,off],[i,i],color=c,lw=0.6,zorder=2)
ax.axvline(60/3600,color='0.3',ls='--',lw=0.7); ax.text(60/3600*1.25,len(rows)-1,'1 min',fontsize=6,va='top')
ax.set_xscale('log'); ax.set_xlim(1/3600,5000); ax.set_ylim(-1,len(rows))
ax.set_yticks([]); ax.set_xlabel('Start offset between capture and radio log (h)'); ax.set_ylabel(f'Recording sessions (n={len(rows)})')
ax.set_xticks([1/360,0.1,1,10,100,1000]); ax.set_xticklabels(['10 s','0.1','1','10','100','1000'])
from matplotlib.lines import Line2D
h=[Line2D([],[],marker='s',ls='',color=fam[k],markeredgecolor='black',markersize=5,label=k.replace('DDOS','DDoS')) for k in fam]
h+= [Line2D([],[],marker='o',ls='',color='white',markeredgecolor='black',markersize=5,label='time-overlapping'),Line2D([],[],marker='X',ls='',color='white',markeredgecolor='black',markersize=5,label='no overlap')]
leg(ax,handles=h,loc='lower right',fontsize=6.3,ncol=1)
ax.text(0.03,0.97,'(a)',transform=ax.transAxes,ha='left',va='top')
print(sum(r[2] for r in rows),'overlapping of',len(rows))
# (b) share of attack-labelled packets that touch the victim
ax=axs[1]
N=pd.read_csv('raw/netslab/Network_Dataset.csv',usecols=['src_ip','dst_ip','attack_category','attack_type','src_pkts','dst_pkts'])
N=N[N.attack_category!='benign']
N['p']=N.src_pkts.fillna(0)+N.dst_pkts.fillna(0); N['v']=((N.src_ip=='192.168.0.10')|(N.dst_ip=='192.168.0.10'))*N.p
g=N.groupby(['attack_category','attack_type']).agg(p=('p','sum'),v=('v','sum')); g['f']=100*g.v/g.p
g=g.sort_values('f'); g.to_csv('work/label_audit.csv')
lab=[f"{a.replace('ddos','DDoS').replace('dos','DoS').replace('bruteforce','BF').replace('probe','Probe').replace('web','Web')}-{b.replace('_',' ')}" for a,b in g.index]
y=np.arange(len(g)); col,hat=HB[1]
ax.barh(y,g.f,color=col,hatch=hat,edgecolor='black',lw=0.5,height=0.7)
ax.set_yticks(y); ax.set_yticklabels(lab,fontsize=5.6); ax.set_xlim(0,114); ax.set_xlabel('Packets touching the victim server (%)')
for yy,v in zip(y,g.f): ax.text(v+1,yy,f'{v:.1f}',va='center',fontsize=5.2)
ax.text(0.98,0.03,'(b)',transform=ax.transAxes,ha='right',va='bottom')
plt.tight_layout(w_pad=1.2); save(fig,'fig_audit')
print(g.round(1))
