import numpy as np, sys, os, glob, json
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
B=r"Z:\research"; A=[]
for i,(t,s) in enumerate(MS): A.append(("kit_%s_%d"%(t,s), MEM[i]))
def add(tmpls,pref):
    for t in tmpls:
        d={}; ok=True
        for f in FL:
            p=t.replace("{F}",f)
            if not os.path.exists(p): ok=False;break
            z=np.load(p); k="time" if "time" in z.files else ("pred" if "pred" in z.files else None)
            if k is None: ok=False;break
            a=z[k]
            if len(a)!=len(FO[f]): ok=False;break
            d[f]=a
        if ok:
            nm=pref+":"+os.path.basename(t).split("__")[0]
            A.append((nm,fa(d)))
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(B+"\\"+d+r"\pool\*.npz")):
        if "__" not in os.path.basename(p): continue
        add([p.replace("__dev0","__{F}") if "__dev0" in p else p], d)
print("arrays: %d" % len(A))
MAT=np.stack([a for _,a in A]); NM=[nm for nm,_ in A]
masks={f:(FC[SUB]==FC[FO[f]][0]) for f in FL}
cm=np.abs(M6-y)
print("M6 MAE: overall %.4f | dev0 %.4f dev1 %.4f dev2 %.4f" % (cm.mean(), *[cm[masks[f]].mean() for f in FL]))
print("\n--- out-of-selection test: select top-k arrays on fold S rows, evaluate on the OTHER folds' rows ---")
print("%-6s %-6s | %8s %8s %8s %8s %8s" % ("select","eval","M6","top1","top5","top12","top40"))
for S in FL:
    E=[f for f in FL if f!=S]; em=masks[E[0]]|masks[E[1]]; sm=masks[S]
    m6e=cm[em].mean()
    sel_mae=np.abs(MAT[:,sm]-y[sm]).mean(1); order=np.argsort(sel_mae)
    row=[]
    for k in (1,5,12,40):
        P=MAT[order[:k]].mean(0); row.append(np.abs(P[em]-y[em]).mean())
    print("%-6s %-6s | %8.4f %8.4f %8.4f %8.4f %8.4f" % (S,"+".join(E),m6e,*row))
    # random-k control
    rs=np.random.RandomState(5); rk=rs.choice(len(A),12,replace=False)
    print("           random-12 control: %.4f  (M6-diff %+.4f)" % (np.abs(MAT[rk].mean(0)[em]-y[em]).mean(), np.abs(MAT[rk].mean(0)[em]-y[em]).mean()-m6e))
print("\n--- pair selection: pick best pair on S rows (grid w) then evaluate on E ---")
for S in FL:
    E=[f for f in FL if f!=S]; em=masks[E[0]]|masks[E[1]]; sm=masks[S]
    best=(9e9,None,None,None)
    sel_mae=np.abs(MAT[:,sm]-y[sm]).mean(1); cand=np.argsort(sel_mae)[:60]
    for ii in range(len(cand)):
        for jj in range(ii+1,len(cand)):
            i,j=cand[ii],cand[jj]
            for w in np.arange(0,1.001,0.1):
                v=np.abs(w*MAT[i][sm]+(1-w)*MAT[j][sm]-y[sm]).mean()
                if v<best[0]: best=(v,i,j,w)
    v,i,j,w=best
    pb=w*MAT[i]+(1-w)*MAT[j]
    print("  S=%s: best pair %s + %s w=%.1f (in-sel %.4f) -> out-of-sel MAE %.4f (M6 %.4f, diff %+.4f)" % (
        S,NM[i],NM[j],w,v,np.abs(pb[em]-y[em]).mean(),np.abs(M6[em]-y[em]).mean(),np.abs(pb[em]-y[em]).mean()-np.abs(M6[em]-y[em]).mean()))
print("DONE")