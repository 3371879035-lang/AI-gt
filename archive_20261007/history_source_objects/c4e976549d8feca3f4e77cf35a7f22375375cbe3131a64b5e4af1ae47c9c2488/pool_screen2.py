import numpy as np, sys, os, json
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
from _common import load_all
SUB=VE.SUB; y=VE.y[SUB]
MS,M6,MEM,MDV,PARTS=VE._build()
X,names,Y,pt,cover,folds,n=load_all()
FL=("dev0","dev1","dev2"); FO={f:np.asarray(folds[f]["valid"]) for f in FL}
FC=np.full(n,-1); POS=np.full(n,-1)
for ci,f in enumerate(FL): FC[FO[f]]=ci; POS[FO[f]]=np.arange(len(FO[f]))
def fa(a):
    o=np.zeros(len(SUB))
    for ci,f in enumerate(FL):
        m=FC[SUB]==ci; o[m]=a[f][POS[SUB[m]]]
    return o
B=r"Z:\research"
def fams():
    out={}
    out["c8"]=[os.path.join(B,"cfgpool","pool","c8__%d__{F}.npz"%s) for s in range(340001,340040)]
    out["d16"]=[os.path.join(B,"newpool2","pool","d16__%d__{F}.npz"%s) for s in list(range(260940,260944))+[260927]+[260944+i for i in range(12)]]
    out["rnd"]=[os.path.join(B,"rndpool","pool","%s__%d__{F}.npz"%(t,s)) for t in ["r%04d"%i for i in range(1,17)] for s in range(350001,350006)]
    out["loop8"]=[os.path.join(B,"newpool4","pool","%s__%d__{F}.npz"%("m%04d"%i,j)) for i in range(1,40) for j in range(280001,280004)]
    return out
def load(tmpls):
    out=[]
    for t in tmpls:
        d={}; ok=True
        for f in FL:
            p=t.replace("{F}",f)
            if not os.path.exists(p): ok=False;break
            z=np.load(p); a=z["time"]
            if len(a)!=len(FO[f]): ok=False;break
            d[f]=a
        if ok: out.append(fa(d))
    return out
T2=0.5*MDV+0.5*M6
print("T2(MDV/M6 mix) MAE %.4f | M6 %.4f | MEM-mean %.4f" % (np.abs(T2-y).mean(), np.abs(M6-y).mean(), np.abs(MEM.mean(0)-y).mean()))
allp=[]
per={}
for k,t in fams().items():
    A=load(t)
    if not A: print(k,"none"); continue
    P=np.mean(np.stack(A),0); allp.append(P)
    per[k]=P
    print("%-6s N=%2d  MAE %.4f (vs T2 %+.4f) corr(vs M6 resid) %+0.4f" % (k,len(A),np.abs(P-y).mean(),np.abs(P-y).mean()-np.abs(T2-y).mean(),np.corrcoef(P-y,M6-y)[0,1]))
    for f in FL:
        m=FC[SUB]==FC[FO[f]][0]
        print("        %s: pool %.4f  M6 %.4f  T2 %.4f" % (f, np.abs(P[m]-y[m]).mean(), np.abs(M6[m]-y[m]).mean(), np.abs(T2[m]-y[m]).mean()))
U=np.mean(np.stack(allp),0)
print("\nUNION of %d families (equal weight, N_experts=%d): MAE %.4f (vs T2 %+.4f)  corr vs M6 resid %+0.4f" % (
   len(allp), sum(len(load(t)) for t in fams().values()), np.abs(U-y).mean(), np.abs(U-y).mean()-np.abs(T2-y).mean(), np.corrcoef(U-y,M6-y)[0,1]))
# mean of M6,T2,MEM-mean and the fresh union
for nm,P in (("fresh-union",U),("T2",T2)):
    print("  %s MAE %.4f  WMAPE %.6f  implied official score if same row difficulty: %.4f" % (nm, np.abs(P-y).mean(), np.abs(P-y).sum()/np.abs(y).sum(), 100*(1-0.5*(0.035057+np.abs(P-y).sum()/np.abs(y).sum()))))
# blends
for w in (0.0,0.25,0.5,0.75,1.0):
    b=w*T2+(1-w)*U; print("  blend w*T2+(1-w)*U w=%.2f MAE %.4f (%+.4f)" % (w,np.abs(b-y).mean(),np.abs(b-y).mean()-np.abs(T2-y).mean()))