import numpy as np, csv, glob
from pathlib import Path
def load(p):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.DictReader(fh); rows=list(r); hdr=r.fieldnames
    return hdr, rows
# round-1 candidates
r1=glob.glob(r"Z:\research\github_AIGT\初赛数据集\train\tap_history_train.csv")+glob.glob(r"Z:\research\git_steel\ai+钢铁炉次预测\data\train\tap_history_train.csv")
r1=[p for p in r1 if Path(p).exists()]
print("round-1 files found:",r1[:2])
if r1:
    h,rows=load(r1[0]); print("round-1 cols(%d): %s"%(len(h),h)); print("rows:",len(rows)); print("sample:",{k:rows[0][k] for k in h[:8]})
# round-2
h2,rows2=load(r"Z:\repro_repo\work\v20y_final_20260926\data\train_samples.csv")
h3,rows3=load(r"Z:\repro_repo\work\v20y_final_20260926\data\train_features.csv")
print("\nround-2 samples cols:",h2,"rows",len(rows2))
print("round-2 features cols(%d): %s"%(len(h3),h3))
# feature-set overlap
if r1:
    hdr,rows=load(r1[0])
    common=[c for c in h3 if c in hdr and c!='sample_id']
    print("\nfeature columns shared between round-1 and round-2:",common)
    if len(common)>5:
        A=np.array([[float(r[c]) for c in common] for r in rows3])
        B=np.array([[float(r[c]) for c in common if c in r] for r in rows])
        # compare sorted rows to test if same underlying rows
        As=np.sort(A,axis=0); Bs=np.sort(B,axis=0)
        print("round-2 train feature means:",np.round(As.mean(0),2)[:6])
        print("round-1     feature means:",np.round(Bs.mean(0),2)[:6])
        print("same underlying rows (sorted-row match):", np.allclose(As,Bs,atol=1e-3))