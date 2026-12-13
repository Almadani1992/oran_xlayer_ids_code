import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
import pandas as pd, numpy as np
A=pd.read_csv('work/exp4_attr_W30.csv')
P=A.groupby(['score','ND','k']).rprec.agg(['mean','std']).reset_index()
meth=[('vol','Volume','o'),('dev','Self-deviation','v'),('corr_ul','Level correlation','s'),('viol','Shortfall share','^'),('ours','Ranker, all features','D'),('ours_rel','Ranker, proposed','*')]
fig,axs=plt.subplots(1,3,figsize=(FULL,2.2))
NDs=sorted(A.ND.unique())
for ax,k,tag in [(axs[0],1,'(a) one window'),(axs[1],6,'(b) six windows')]:
    for i,(m,lab,mk) in enumerate(meth):
        s=P[(P.score==m)&(P.k==k)].sort_values('ND')
        ax.errorbar(s.ND,s['mean'],yerr=s['std'],color=ML[i],marker=mk,ms=4.5 if mk!='*' else 7,lw=1.1,capsize=2,label=lab,elinewidth=0.6)
    ax.set_xticks(NDs); ax.set_xlabel('Decoy UEs per cell $N_D$'); ax.set_ylim(0,1.04); ax.set_ylabel('R-precision')
    ax.text(0.97,0.96,tag,transform=ax.transAxes,ha='right',va='top',fontsize=7)
ax=axs[2]; nd=10
for i,(m,lab,mk) in enumerate(meth):
    s=P[(P.score==m)&(P.ND==nd)].sort_values('k')
    ax.plot(s.k*15+15,s['mean'],color=ML[i],marker=mk,ms=4.5 if mk!='*' else 7,lw=1.1,label=lab)
ax.set_xlabel('Observation time (s)'); ax.set_ylabel('R-precision'); ax.set_ylim(0,1.04)
ax.text(0.97,0.96,f'(c) $N_D$={nd}',transform=ax.transAxes,ha='right',va='top',fontsize=7)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=6,bbox_to_anchor=(0.5,1.07),frameon=True,edgecolor='black',fancybox=False,fontsize=6.5,handlelength=1.8)
plt.tight_layout(w_pad=0.8); save(fig,'fig_attr')
