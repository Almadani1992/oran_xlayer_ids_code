# Read the merged NCSRD-DS-5GDDoS UE table and derive per-UE attack labels.
import pandas as pd
d=pd.read_csv('raw/ncsrd/amari_ue_data_merged_with_attack_number.csv',low_memory=False)
d['_time']=pd.to_datetime(d._time,format='mixed')
# attacker devices from summary_report.xlsx (IMEISV -> IP)
ip={8642840401612300:'.2',8642840401624200:'.4',8642840401594200:'.6',8677660403123800:'.8',3557821101183501:'.10'}
d['dev']=d.imeisv.map(ip).fillna('benign')
# episodes 1-4: the two Raspberry Pi modems (.2, .4) attack; episode 5 (GTP-U flood): all five attackers
d['y']=((d.attack==1)&(d.malicious==1)&((d.attack_number==5)|d.dev.isin(['.2','.4']))).astype(int)
d.to_parquet('work/ncsrd.parquet')
print(d.shape, d.y.sum())
