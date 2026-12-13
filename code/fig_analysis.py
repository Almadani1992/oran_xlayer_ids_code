import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
import numpy as np, pandas as pd, lightgbm as lgb
sys.argv=['x','30','15']
src=open('code/exp4_attr.py').read(); src=src[:src.index('res=[]')]
exec(src)
imp=[]
for seed in [0,1,2]:
    D=build(10,seed); D['viol']=-D['viol']; D['g']=D.session+'|'+D.w0.astype(str)
    C=D.groupby('g')[REL].transform(lambda x: x-x.mean()); C.columns=[c+'_c' for c in REL]
    X=pd.concat([D[REL],C],axis=1); order=np.argsort(D.g.values,kind='stable'); X=X.iloc[order]; y=D.y.values[order]
    _,cnt=np.unique(D.g.values[order],return_counts=True)
    m=lgb.LGBMRanker(n_estimators=300,learning_rate=0.05,num_leaves=15,min_child_samples=20,verbose=-1,random_state=seed,importance_type='gain',n_jobs=1).fit(X,y,group=cnt)
    gi=pd.Series(m.booster_.feature_importance('gain'),index=X.columns)
    agg={f: gi[f]+gi[f+'_c'] for f in REL}; imp.append(pd.Series(agg)/sum(agg.values()))
I=pd.concat(imp,axis=1); I.to_csv('work/attr_importance.csv'); print(I.mean(1).sort_values(ascending=False).round(3))
