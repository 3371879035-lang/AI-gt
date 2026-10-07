import numpy as np, csv
from pathlib import Path
def load(p):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.DictReader(fh); return list(r), r.fieldnames
r1,h1=load(r"Z:\research\github_AIGT\初赛数据集\train\tap_history_train.csv")
r2,h2=load(r"Z:\repro_repo\work\v20y_final_20260926\data\train_samples.csv")
y1i=np.array([float(x['tap_iron']) for x in r1]); y1t=np.array([float(x['tap_time_len']) for x in r1])
y2i=np.array([float(x['tap_iron']) for x in r2]); y2t=np.array([float(x['tap_time_len']) for x in r2])
print("round-1 label stats: iron mean %.2f std %.2f | time mean %.2f std %.2f"%(y1i.mean(),y1i.std(),y1t.mean(),y1t.std()))
print("round-2 label stats: iron mean %.2f std %.2f | time mean %.2f std %.2f"%(y2i.mean(),y2i.std(),y2t.mean(),y2t.std()))
print("iron multiset identical:", np.allclose(np.sort(y1i),np.sort(y2i),atol=1e-6))
print("time multiset identical:", np.allclose(np.sort(y1t),np.sort(y2t),atol=1e-6))
# exact value overlap
s1=set(np.round(y1i,2)); s2=set(np.round(y2i,2))
print("iron distinct values: r1=%d r2=%d  overlap=%d"%(len(s1),len(s2),len(s1&s2)))
print("sample r1 iron:",np.sort(y1i)[:5],"  r2 iron:",np.sort(y2i)[:5])
# is round-2 test (322) a subset of round-1 labels?
r2t,h=load(r"Z:\repro_repo\work\v20y_final_20260926\data\test_samples.csv")
print("\nround-2 TEST rows:",len(r2t),"cols:",h)