import numpy as np, csv
from pathlib import Path
D=Path(r'Z:\repro_repo\work\v20y_final_20260926\data')
def feats(p,sp=None):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows])
    if sp is not None:
        with sp.open(encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A
X=feats(D/'train_features.csv',D/'train_samples.csv'); XE=feats(D/'test_features.csv',D/'test_samples.csv')
with (D/'train_samples.csv').open(encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
MU=X.mean(0); SD=X.std(0)+1e-9; Z=(X-MU)/SD; ZE=(XE-MU)/SD
def knn(A,B,k=2,exclude_self=False):
    out_j=[]; out_d=[]
    for i in range(0,len(A),256):
        dd=np.sqrt(((A[i:i+256,None,:]-B[None,:,:])**2).sum(-1))
        if exclude_self:
            for r in range(dd.shape[0]): dd[r,i+r]=np.inf
        j=np.argsort(dd,1)[:,:k]
        out_j.append(j); out_d.append(np.take_along_axis(dd,j,1))
    return np.vstack(out_j), np.vstack(out_d)
j_tr,d_tr = knn(Z,Z,k=1,exclude_self=True)          # nearest OTHER train row
j_te,d_te = knn(ZE,Z,k=1)                            # nearest train row for each test row
d_tr=d_tr[:,0]; d_te=d_te[:,0]; j_tr=j_tr[:,0]; j_te=j_te[:,0]
print("train -> nearest OTHER train row:  median %.4f  p1 %.4f  p5 %.4f  min %.4f"%(np.median(d_tr),np.percentile(d_tr,1),np.percentile(d_tr,5),d_tr.min()))
print("test  -> nearest train row      :  median %.4f  p1 %.4f  p5 %.4f  min %.4f"%(np.median(d_te),np.percentile(d_te,1),np.percentile(d_te,5),d_te.min()))
for thr in (0.01,0.05,0.1,0.3,0.5):
    print("  d<%.2f : train %.1f%%   test %.1f%%"%(thr,100*(d_tr<thr).mean(),100*(d_te<thr).mean()))
# how predictive is the nearest-other-train label? (leave-one-out kNN on train)
print("\n1-NN (leave-one-out on train): iron MAE %.2f, time MAE %.2f"%(
    np.abs(Y[:,0]-Y[j_tr,0]).mean(), np.abs(Y[:,1]-Y[j_tr,1]).mean()))
print("   (incumbent iron MAE = 20.06, time MAE = 4.66 on dev folds)")
# duplicates: exact zero-distance pairs among train
exact=(d_tr<1e-9).sum()
print("\nexact duplicate pairs in train (d<1e-9): %d"%exact)