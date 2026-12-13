import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
import pandas as pd, numpy as np
s='DDOS__ddos_icmp_nping'
N=pd.read_csv(f'work/net/{s}.csv'); U=N[N.dir==0]
R=pd.read_parquet('work/radio.parquet'); r=R[R.session==s]
M=pd.read_csv('work/ue_map.csv'); M=M[M.session==s]
fig,axs=plt.subplots(2,1,figsize=(COL,2.6),sharex=True)
t0=max(U.sec.min(),r.t.min())
for ax,(ip,ue),tag in zip(axs,[('172.16.0.3',4),('172.16.0.4',5)],['(a)','(b)']):
    a=U[U.ueip==ip].groupby('sec').by.sum(); b=r[r.ue_id==ue].groupby('t').d_ulBytes.sum()
    lag=int(M[M.ip==ip].lag.values[0]); rho=M[M.ip==ip].rho.values[0]
    ax.plot((a.index-t0),a.values/1e3,color=ML[0],lw=0.8,label=f'tunnel {ip}')
    ax.plot((b.index-t0-lag),b.values/1e3,color=ML[1],lw=0.8,ls='--',label=f'radio UE {ue}')
    ax.set_yscale('log'); ax.set_ylabel('kB/s'); ax.set_xlim(0,600)
    lo=max(min(a.values.min(),b.values.min())/1e3,0.5); hi=max(a.values.max(),b.values.max())/1e3
    ax.set_ylim(lo,hi*25)
    ax.legend(loc='upper right',fontsize=5.6,ncol=2,handlelength=1.4,columnspacing=0.8,borderpad=0.3)
    ax.text(0.02,0.80,f'{tag} $\\rho$={rho:.2f}, lag {lag} s',transform=ax.transAxes,va='top',fontsize=6.5)
axs[1].set_xlabel('Time in session (s)')
plt.tight_layout(h_pad=0.3); save(fig,'fig_tunnel')
