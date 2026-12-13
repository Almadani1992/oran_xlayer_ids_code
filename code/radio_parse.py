import json,glob,os,pandas as pd,numpy as np
out=[]
for f in sorted(glob.glob('raw/netslab/lower/*.txt')):
    b=os.path.basename(f)[:-4]; R=[]
    for line in open(f):
        line=line.strip()
        if not line.startswith('{'): continue
        try: d=json.loads(line)
        except: continue
        if 'timestamp' in d and 'ue_id' in d: R.append(d)
    if not R: continue
    d=pd.DataFrame(R); d['session']=b; d['t']=(d.timestamp//1000).astype(int)
    d=d.sort_values(['ue_id','timestamp'])
    for c in ['dlBytes','ulBytes']:
        x=d.groupby('ue_id')[c].diff(); d['d_'+c]=x.where(x>=0)   # counter resets -> NaN
    out.append(d)
R=pd.concat(out,ignore_index=True)
keep=['session','ue_id','rnti','t','timestamp','dlBytes','ulBytes','d_dlBytes','d_ulBytes','dlMcs','dlBler','ulMcs','ulBler','ri','phr','pcmax','rsrq','sinr','rsrp','rssi','cqi','pucchSnr','puschSnr','in_sync','cellid']
R=R[[c for c in keep if c in R.columns]]
R.to_parquet('work/radio.parquet'); print(R.shape); print(R.groupby('session').ue_id.nunique().head(50))
print(R.isna().mean().round(3).to_dict())
