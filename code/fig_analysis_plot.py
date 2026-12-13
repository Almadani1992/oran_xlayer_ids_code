import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
import pandas as pd, numpy as np
I=pd.read_csv('work/attr_importance.csv',index_col=0); m=I.mean(1).sort_values(); s=I.std(1)[m.index]
lab={'viol':'shortfall share $\\phi_6$','cover':'coverage $\\phi_4$','corr_ul':'level corr. $\\phi_1$','corr_mcs':'MCS coupling $\\phi_9$','excess':'excess $\\phi_5$','corr_d':'change corr. $\\phi_2$','dev':'self-deviation $\\phi_8$','corr_snr':'SNR coupling $\\phi_{11}$','corr_phr':'PHR coupling $\\phi_{10}$','onoff':'on--off $\\phi_3$','step':'step $\\phi_7$'}
fig,axs=plt.subplots(1,3,figsize=(FULL,2.15),gridspec_kw={'width_ratios':[1.15,1,1]})
ax=axs[0]; col,h=HB[0]
ax.barh(np.arange(len(m)),m.values*100,xerr=s.values*100,color=col,hatch=h,edgecolor='black',lw=0.5,height=0.7,error_kw=dict(lw=0.6,capsize=1.5))
ax.set_yticks(np.arange(len(m))); ax.set_yticklabels([lab[k] for k in m.index],fontsize=6.3); ax.set_xlabel('Share of split gain (%)')
ax.text(0.97,0.04,'(a)',transform=ax.transAxes,ha='right')
ax=axs[1]
for i,(W,ls) in enumerate([(30,'-'),(60,'--')]):
    A=pd.read_csv(f'work/exp4_attr_W{W}.csv'); step=W//2
    for j,(sc,lb,mk) in enumerate([('ours_rel','Ranker','*'),('corr_ul','Level corr.','s'),('vol','Volume','o')]):
        p=A[(A.score==sc)&(A.ND==10)].groupby('k').rprec.mean()
        ax.plot(W+(p.index-1)*step,p.values,ls=ls,marker=mk,ms=4 if mk!='*' else 6,color=[ML[5],ML[2],ML[0]][j],lw=1.0,label=f'{lb}, W={W}s')
ax.set_xlabel('Observation time (s)'); ax.set_ylabel('R-precision ($N_D$=10)'); ax.set_ylim(0,1)
ax.legend(fontsize=5.4,ncol=2,loc='upper center',handlelength=2.2,columnspacing=0.6,borderpad=0.3,frameon=True,edgecolor='black',fancybox=False)
ax.set_ylim(0,1.18); ax.text(0.97,0.04,'(b)',transform=ax.transAxes,ha='right')
ax=axs[2]; T=pd.read_csv('work/thr_sweep.csv')
x=np.arange(len(T)); w=0.38
for j,(c,lb) in enumerate([('rec','Recall (records)'),('ue_hit','Attacking UEs flagged')]):
    col,h=HB[j]; ax.bar(x+(j-0.5)*w,T[c],w,color=col,hatch=h,edgecolor='black',lw=0.5,label=lb)
ax2=ax.twinx(); ax2.plot(x,T.fpr*100,color='black',marker='o',ms=3.5,lw=1.0,label='FPR'); ax2.set_ylabel('False-positive rate (%)'); ax2.set_ylim(0,8)
ax2.tick_params(direction='in')
ax.set_xticks(x); ax.set_xticklabels([f'{q*100:g}' for q in T.q],fontsize=6.5); ax.set_xlabel('Threshold percentile on attack-free day'); ax.set_ylim(0,1.18); ax.set_ylabel('Recall')
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax.legend(h1+h2,l1+l2,fontsize=5.6,ncol=2,loc='upper center',borderpad=0.3,columnspacing=0.6,frameon=True,edgecolor='black',fancybox=False)
ax.text(0.04,0.78,'(c)',transform=ax.transAxes,ha='left')
plt.tight_layout(w_pad=0.6); save(fig,'fig_analysis')
