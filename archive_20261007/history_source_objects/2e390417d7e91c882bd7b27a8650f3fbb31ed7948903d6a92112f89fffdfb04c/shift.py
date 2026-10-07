import numpy as np, csv
from pathlib import Path
from scipy.stats import ks_2samp
D=Path('/root/autodl-tmp/kit/data')
def feats(p):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    return np.array([[float(v) for v in x[1:]] for x in rows]), hdr[1:]
X,names=feats(D/'train_features.csv'); XE,_=feats(D/'test_features.csv')
print("%-22s %10s %10s %8s %8s"%("feature","train_mean","test_mean","d_sigma","KS"))
rows=[]
for j,n in enumerate(names):
    a,b=X[:,j],XE[:,j]
    d=(b.mean()-a.mean())/(a.std()+1e-9)
    rows.append((abs(d),n,a.mean(),b.mean(),d,ks_2samp(a,b).statistic))
rows.sort(reverse=True)
for _,n,ma,mb,d,ks in rows:
    print("%-22s %10.3f %10.3f %8.2f %8.3f"%(n,ma,mb,d,ks))