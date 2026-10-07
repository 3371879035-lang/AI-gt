import numpy as np, json
from pathlib import Path
from sklearn.linear_model import Ridge
from scipy.optimize import nnls
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); FL=("dev0","dev1","dev2")
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("pred","truth")}
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
A={f:np.vstack([P141[f],P40[f]]) for f in FL}
def wmf(p,f):
    y=E[f]["truth"][:,1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
inc={f:wmf(E[f]["pred"][:,1],f) for f in FL}
print("incumbent time WMAPE:",{f:round(inc[f],6) for f in FL})
def ev(name,preds):
    ds={f:50.0*(inc[f]-wmf(preds[f],f)) for f in FL}
    print("%-28s %s mean %+.4f min %+.4f"%(name,{k:round(v,4) for k,v in ds.items()},np.mean(list(ds.values())),min(ds.values())))
    return ds
# ridge stack over 181 experts (LOO)
for a in (1.0,10.0,100.0,1000.0):
    pr={}
    for f in FL:
        others=[g for g in FL if g!=f]
        Xt=np.vstack([A[g].T for g in others]); yt=np.concatenate([E[g]["truth"][:,1] for g in others])
        m=Ridge(alpha=a,fit_intercept=True).fit(Xt,yt); pr[f]=m.predict(A[f].T)
    ev("ridge_a%.0f(181 experts)"%a,pr)
# NNLS on centered columns (LOO)
pr={}
for f in FL:
    others=[g for g in FL if g!=f]
    Xt=np.vstack([A[g].T for g in others]); yt=np.concatenate([E[g]["truth"][:,1] for g in others])
    c=Xt.mean(0); y0=yt.mean()
    w,_=nnls(Xt-c, yt-y0); pr[f]=(A[f].T-c)@w+y0
ev("nnls181",pr)
# restricted: E235 + ridge over experts' deviation from their median
med={f:np.median(A[f],0) for f in FL}
dev={f:A[f]-med[f] for f in FL}
for a in (10.0,100.0):
    for wgt in (0.2,0.3,0.4):
        pr={}
        for f in FL:
            others=[g for g in FL if g!=f]
            Xt=np.vstack([dev[g].T for g in others]); yt=np.concatenate([E[g]["truth"][:,1]-E[g]["pred"][:,1] for g in others])
            m=Ridge(alpha=a,fit_intercept=False).fit(Xt,yt)
            c=med[f]+m.predict(dev[f].T); b=E[f]["pred"][:,1]; c=c-(c.mean()-b.mean())
            pr[f]=(1-wgt)*b+wgt*c
        ev("resid-ridge_a%.0f_w%.1f"%(a,wgt),pr)