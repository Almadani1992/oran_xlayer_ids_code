import numpy as np, time, importlib.util, sys, lightgbm as lgb, pandas as pd
sys.argv=['x','30','15']
src=open('code/exp4_attr.py').read(); src=src[:src.index('res=[]')]
exec(src)
rng=np.random.default_rng(0); W=30
a=rng.gamma(2,1e5,W); K=np.abs(rng.normal(1e5,3e4,(W,5))); H=np.abs(rng.normal(1e5,3e4,(30,5))); apre=rng.gamma(2,1e5,30)
t=time.perf_counter(); 
for _ in range(2000): feats(a,apre,K,H)
tf=(time.perf_counter()-t)/2000
X=np.random.rand(5000,len(REL)*2); y=(np.random.rand(5000)>0.8).astype(int); grp=[10]*500
m=lgb.LGBMRanker(n_estimators=300,learning_rate=0.05,num_leaves=15,verbose=-1,n_jobs=1).fit(X,y,group=grp)
Xc=np.random.rand(500,len(REL)*2); m.predict(Xc)
t=time.perf_counter()
for _ in range(50): m.predict(Xc)
tp=(time.perf_counter()-t)/50
print(f'features per candidate-window: {tf*1e6:.0f} us (Python); ranker for 500 candidates: {tp*1e3:.2f} ms')
