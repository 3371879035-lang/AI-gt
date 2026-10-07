"""Track-2: row structure mining — are there duplicate/near-duplicate rows (same heat/tap group)?
Any hidden ordering? Any test-train feature overlaps?"""
import os,sys,json,importlib.util
from pathlib import Path
import numpy as np
Z=Path("Z:/"); CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc", CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data"); te=core.read_test(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
X=tr[core.ALL_FEATURES].to_numpy(float); Y=tr[["tap_iron","tap_time_len"]].to_numpy(float)
XE=te[core.ALL_FEATURES].to_numpy(float)
FE=list(core.ALL_FEATURES)
mu=X.mean(0); sd=X.std(0); sd[sd==0]=1; Xs=(X-mu)/sd; XEs=(XE-mu)/sd
def dups(A,eps):
    from sklearn.neighbors import NearestNeighbors
    nn=NearestNeighbors(n_neighbors=2).fit(A); d,i=nn.kneighbors(A)
    d1=d[:,1]; i1=i[:,1]
    return d1,i1
d1,i1=dups(Xs,None)
print("train 内部最近邻距离: min %.4f p1 %.4f 中位 %.4f"%(d1.min(),np.percentile(d1,1),np.median(d1)),flush=True)
for e in (1e-9,0.01,0.05,0.1):
    k=(d1<=e).sum(); print("  距离<=%.3g 的行数: %d (%.1f%%)"%(e,k,100*k/len(X)),flush=True)
# exact duplicates
key={}
for idx,row in enumerate(X):
    k=tuple(np.round(row,9)); key.setdefault(k,[]).append(idx)
groups=[v for v in key.values() if len(v)>1]
print("完全相同的特征行组数: %d (涉及 %d 行)"%(len(groups),sum(len(g) for g in groups)),flush=True)
for g in groups[:5]:
    print("   group size %d: iron=%s time=%s"%(len(g),[round(float(Y[i,0]),1) for i in g],[round(float(Y[i,1]),1) for i in g]),flush=True)
# test-train exact overlap
kt={tuple(np.round(r,9)) for r in X}
ov=sum(1 for r in XE if tuple(np.round(r,9)) in kt)
print("测试行中与训练行完全同特征的数量: %d / %d"%(ov,len(XE)),flush=True)
# label drift vs row index
for j,nm in enumerate(("iron","time")):
    c=np.corrcoef(np.arange(len(Y)),Y[:,j])[0,1]; print("行号 vs %s 相关: %+.4f"%(nm,c),flush=True)
# near-duplicate label gap as noise probe
mask=d1<=np.percentile(d1,5)
dy=np.abs(Y[i1[mask],1]-Y[mask,1]); print("最近邻(前5%%)对的 |Δtime| 均值 %.3f（噪声探针）"%dy.mean(),flush=True)
print("DONE",flush=True)