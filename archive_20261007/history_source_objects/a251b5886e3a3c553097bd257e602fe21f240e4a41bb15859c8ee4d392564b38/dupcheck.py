"""Is the synthetic test set near-duplicated against train? If so, matching/kNN is decisive."""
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
X=feats(D/'train_features.csv',D/'train_samples.csv')
XE=feats(D/'test_features.csv',D/'test_samples.csv')
with (D/'train_samples.csv').open(encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
MU=X.mean(0); SD=X.std(0)+1e-9
Z=(X-MU)/SD; ZE=(XE-MU)/SD
def nn_stats(A,B,label):
    d=np.sqrt(((A[:,None,:]-B[None,:,:])**2).sum(-1)) if len(A)*len(B)<4_000_000 else None
    if d is None:
        # chunked
        out=[]
        for i in range(0,len(A),256):
            dd=np.sqrt(((A[i:i+256,None,:]-B[None,:,:])**2).sum(-1)); out.append(dd)
        d=np.vstack(out)
    j=d.argmin(1); mn=d[np.arange(len(A)),j]
    print("%-22s n=%d  nearest-dist: min %.4f  p1 %.4f  p5 %.4f  median %.4f"%(label,len(A),mn.min(),np.percentile(mn,1),np.percentile(mn,5),np.median(mn)))
    return j,mn
j_test,mn_test=nn_stats(ZE,Z,'test -> train')
j_tr,mn_tr=nn_stats(Z,Z,'train -> train (self excl)')
print()
for thr in (0.01,0.05,0.1,0.2,0.5):
    print("  test rows with nearest-train dist < %.2f : %d / %d (%.1f%%)"%(thr,(mn_test<thr).sum(),len(mn_test),100*(mn_test<thr).mean()))
    print("  train rows with nearest-train dist < %.2f: %d / %d (%.1f%%)"%(thr,(mn_tr<thr).sum(),len(mn_tr),100*(mn_tr<thr).mean()))
# label agreement for near pairs
near=mn_tr<0.1
print("\ntrain-train pairs closer than 0.1: %d"%near.sum())
if near.sum()>5:
    idx=np.where(near)[0]
    print("  label |dy_iron| mean %.2f  |dy_time| mean %.2f"%(np.abs(Y[idx,0]-Y[j_tr[idx],0]).mean(),np.abs(Y[idx,1]-Y[j_tr[idx],1]).mean()))
    print("  baseline |dy_iron| random pairs %.2f  |dy_time| %.2f"%(np.abs(Y[idx,0]-Y[np.random.permutation(len(Y))[:len(idx)],0]).mean(),
          np.abs(Y[idx,1]-Y[np.random.permutation(len(Y))[:len(idx)],1]).mean()))