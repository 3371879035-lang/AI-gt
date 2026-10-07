import numpy as np, csv
from pathlib import Path
D=Path(r'Z:\repro_repo\work\v20y_final_20260926\data')
with open(D/'train_features.csv',encoding='utf-8-sig',newline='') as fh:
    r=csv.DictReader(fh); rows=list(r); names=[c for c in rows[0].keys() if c!='sample_id']
X=np.array([[float(x[c]) for c in names] for x in rows])
with open(D/'train_samples.csv',encoding='utf-8-sig',newline='') as fh:
    rr=list(csv.DictReader(fh))
Y=np.array([[float(x['tap_iron']),float(x['tap_time_len'])] for x in rr])
print("%-22s %8s %8s %8s %8s"%("feature","r_iron","r_time","|r|rank","spearman_iron"))
from scipy.stats import spearmanr
rows=[]
for j,n in enumerate(names):
    a=X[:,j]
    ri=np.corrcoef(a,Y[:,0])[0,1]; rt=np.corrcoef(a,Y[:,1])[0,1]
    si=spearmanr(a,Y[:,0]).correlation
    rows.append((abs(ri),n,ri,rt,si))
rows.sort(reverse=True)
for _,n,ri,rt,si in rows:
    print("%-22s %+8.3f %+8.3f %8.3f %+8.3f"%(n,ri,rt,abs(ri),si))
# combined linear R2 with all features
A=np.hstack([X,np.ones((len(X),1))])
for ti,tname in ((0,'iron'),(1,'time')):
    coef,*_=np.linalg.lstsq(A,Y[:,ti],rcond=None)
    pred=A@coef
    ss=1-((Y[:,ti]-pred)**2).sum()/((Y[:,ti]-Y[:,ti].mean())**2).sum()
    print("\nlinear model (%s): R2=%.4f  MAE=%.2f"%(tname,ss,np.abs(pred-Y[:,ti]).mean()))