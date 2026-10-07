import sys, numpy as np, json, csv, importlib.util, os
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")
CODE=Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
FL=("dev0","dev1","dev2")
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
core=load("dioc",CODE/"data_io.py")
tr=core.read_train(Z/"repro_repo"/"work/v20y_final_20260926"/"data")
spout=tr["spout_no"].to_numpy() if "spout_no" in tr.columns else None
X=tr[core.ALL_FEATURES].to_numpy(float)
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("valid_idx","pred","parent","truth")}
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
for f in FL:
    E[f]["pool"]=np.median(np.vstack([P141[f],P40[f]]),0)
    E[f]["poolmean"]=np.vstack([P141[f],P40[f]]).mean(0)
    E[f]["spout"]=spout[E[f]["valid_idx"]]
    E[f]["X"]=X[E[f]["valid_idx"]]
print("spout values:",{f:sorted(set(E[f]["spout"].tolist())) for f in FL})
def col(g,k):
    a=E[g][k]
    return a[:,1] if getattr(a,"ndim",1)==2 else a
def wmf(p,f):
    y=E[f]["truth"][:,1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
def dS(preds):
    return {f:50.0*(wmf(E[f]["pred"][:,1],f)-wmf(preds[f],f)) for f in FL}
def rep(name,preds,show=True):
    d=dS(preds); mn=min(d.values())
    if show: print("%-32s mean %+8.4f min %+8.4f %s"%(name,np.mean(list(d.values())),mn,{k:round(v,4) for k,v in d.items()}))
    return name,d,mn
res=[]
print("\n=== A. global weight (reference) ===")
for w in (0.10,0.20,0.30,0.40):
    res.append(rep("global_w%.2f"%w,{f:(1-w)*E[f]["pred"][:,1]+w*E[f]["pool"] for f in FL}))
print("=== B. per-spout weight (LOO fitted) ===")
for base in ("pool",):
    for reg in (0.0,1.0):
        pr={}
        for f in FL:
            others=[g for g in FL if g!=f]; ws={}
            for s in set(E[f]["spout"].tolist()):
                num=0.0; den=0.0
                for g in others:
                    m=E[g]["spout"]==s
                    if m.sum()<10: continue
                    b=E[g]["pred"][m,1]; c=col(g,base)[m]; c=c-(c.mean()-b.mean()); y=E[g]["truth"][m,1]
                    num+=float((y-b)@(c-b)); den+=float((c-b)@(c-b))
                w=num/den if den>0 else 0.0
                ws[s]=float(np.clip(w,0,0.6))
            p=np.zeros(len(E[f]["truth"]))
            for s in set(E[f]["spout"].tolist()):
                m=E[f]["spout"]==s; b=E[f]["pred"][m,1]; c=E[f][base][m]
                w=ws.get(s,0.0); c=c-(c.mean()-b.mean()); p[m]=(1-w)*b+w*c
            pr[f]=p
        res.append(rep("perspout_w_%s"%base,pr))
print("=== C. ridge stack LOO on [E235, parent, pool] ===")
from sklearn.linear_model import Ridge
for feats in (("pred","pool"),("pred","parent","pool"),("pred","pool","poolmean")):
    for alpha in (0.1,1.0,10.0):
        pr={}
        for f in FL:
            others=[g for g in FL if g!=f]
            Xt=np.vstack([np.c_[*[col(g,k) for k in feats]] for g in others])
            yt=np.concatenate([E[g]["truth"][:,1] for g in others])
            m=Ridge(alpha=alpha,fit_intercept=True).fit(Xt,yt)
            pr[f]=m.predict(np.c_[*[col(f,k) for k in feats]])
        res.append(rep("ridge%s_a%.1f"%(str(feats),alpha),pr))
print("=== D. disagreement gating (3 quantile bins, LOO fitted) ===")
for base in ("pool",):
    for nb in (2,3):
        pr={}
        for f in FL:
            others=[g for g in FL if g!=f]
            qs=np.quantile(np.concatenate([np.abs(col(g,base)-E[g]["pred"][:,1]) for g in others]),np.linspace(0,1,nb+1)[1:-1])
            ws={}
            for bi in range(nb):
                num=den=0.0
                for g in others:
                    d=np.abs(col(g,base)-E[g]["pred"][:,1]); bi_=np.digitize(d,qs)
                    m=bi_==bi
                    if m.sum()<20: continue
                    b=E[g]["pred"][m,1]; c=col(g,base)[m]; c=c-(c.mean()-b.mean()); y=E[g]["truth"][m,1]
                    num+=float((y-b)@(c-b)); den+=float((c-b)@(c-b))
                ws[bi]=float(np.clip(num/den,0,0.6)) if den>0 else 0.0
            d=np.abs(col(f,base)-E[f]["pred"][:,1]); bi=np.digitize(d,qs)
            p=np.zeros(len(d))
            for b_ in range(nb):
                m=bi==b_; bb=E[f]["pred"][m,1]; c=col(f,base)[m]; w=ws.get(b_,0.0); c=c-(c.mean()-bb.mean())
                p[m]=(1-w)*bb+w*c
            pr[f]=p
        res.append(rep("gate%d_%s"%(nb,base),pr))
print("=== E. pool-subset selection by residual correlation (LOO) ===")
for k in (20,40,80):
    for w in (0.10,0.20,0.30):
        pr={}
        for f in FL:
            others=[g for g in FL if g!=f]
            cors=[]
            for g in others:
                r=E[g]["truth"][:,1]-E[g]["pred"][:,1]
                M=np.vstack([P141[g],P40[g]])
                cors.append([np.corrcoef(M[i],r)[0,1] for i in range(M.shape[0])])
            cors=np.mean(np.array(cors),0)
            sel=np.argsort(-np.abs(cors))[:k]
            b=E[f]["pred"][:,1]; c=np.median(np.vstack([P141[f],P40[f]])[sel],0); c=c-(c.mean()-b.mean())
            pr[f]=(1-w)*b+w*c
        res.append(rep("subset%d_w%.2f"%(k,w),pr))
res.sort(key=lambda r:-r[2])
print("\n=== top by worst-fold ===")
for n,d,mn in res[:8]: print("  %-32s min %+8.4f mean %+8.4f %s"%(n,mn,np.mean(list(d.values())),{k:round(v,4) for k,v in d.items()}))
json.dump([{"name":n,"mean":float(np.mean(list(d.values()))),"min":float(mn),"per_fold":{k:float(v) for k,v in d.items()}} for n,d,mn in res],open(r"Z:\research\mech_search.json","w"),indent=1)
print("saved Z:\\research\\mech_search.json")