"""Try to identify the unc generator's objective and re-fit with likely regularizers."""
import sys,time
import numpy as np
from pathlib import Path
sys.path.insert(0,r"Z:\driver")
import newbase_eval as NE, verified_eval as VE
from _common import load_all
from scipy.optimize import minimize
Z=Path("Z:/"); FL=("dev0","dev1","dev2")
_X,_N2,_Y,_PT,_CV,_FOLDS,N=load_all(); MS,M6,MEM,MDV,PARTS=VE._build(); yb=NE.yb
def fa_from(root,name,seed):
    d={}
    for f in FL:
        p=Z/root/"pool"/("%s__%d__%s.npz"%(name,seed,f))
        if not p.exists(): return None
        with np.load(p) as z: d[f]=z["time"]
    return NE.fa(d)
cols=[]; names=[]
for s in [260927,260940,260941,260942,260943,260944,260945,260946,260947,260948,260949,260950,260951,260952,260953,260954,260955]+[320001+i for i in range(12)]:
    r=fa_from("research/newpool2","d16",s)
    if r is not None: cols.append(r); names.append("d%d"%s)
for s in [340001,340002,340003]+[340021+i for i in range(9)]+[340051+i for i in range(12)]+[340063+i for i in range(12)]:
    r=fa_from("research/cfgpool","c8",s)
    if r is not None: cols.append(r); names.append("c8_%d"%s)
for i in range(1,65):
    r=fa_from("research/rndpool","t%04d"%i,350000+i)
    if r is not None: cols.append(r); names.append("t%d"%i)
for i in range(1,17):
    r=fa_from("research/rndpool","r%04d"%i,350000+i)
    if r is not None: cols.append(r); names.append("r%d"%i)
for n,s in (("v_ep500",270005),("m0017",280017),("m0037",280037),("m0025",280025),("m0008",280008),("m0013",280013),("m0051",280051)):
    root="research/newpool3" if n=="v_ep500" else "research/newpool4"
    r=fa_from(root,n,s)
    if r is not None: cols.append(r); names.append(n)
for i in (1,2,3,4,5,6):
    arr=np.full(N,np.nan)
    if i==1:
        for f in FL:
            z=np.load(Z/"research/v20y_retrain/folds"/("fold_%s.npz"%f)); arr[z["va"]]=z["e"][:,1]
    else:
        for f in FL:
            z=np.load(Z/"research/v20ypool"/("v%d__%s.npz"%(i,f))); arr[z["va"]]=z["e"][:,1]
    cols.append(arr[VE.SUB]); names.append("v18_%d"%i)
for j in range(MEM.shape[0]): cols.append(MEM[j]); names.append("kit_%02d"%j)
A=np.stack(cols,1); d=np.load(Z/"research/unc_weights.npz",allow_pickle=True); ws=d["w"].astype(float); saved=[str(x) for x in d["names"]]
assert names==saved
def evalfun(w,kind,alpha):
    r=A@w-yb; mae=float(np.abs(r).mean())
    if kind=="l2": pen=alpha*float(np.sum(w*w))
    elif kind=="l1": pen=alpha*float(np.abs(w).sum())
    else: pen=0.0
    return mae+pen,mae,pen
for kind,alpha,con in (("l2",1e-3,"eq"),("l2",1e-3,"none"),("l1",1e-3,"eq"),("l1",1e-3,"none"),("none",0.0,"eq"),("none",0.0,"none")):
    def f(w,k=kind,al=alpha):
        r=A@w-yb; mae=float(np.abs(r).mean())
        pen=al*float(np.sum(w*w)) if k=="l2" else (al*float(np.abs(w).sum()) if k=="l1" else 0.0)
        return mae+pen
    def g(w,k=kind,al=alpha):
        r=A@w-yb; gg=A.T@np.sign(r)/len(r)
        if k=="l2": gg=gg+2*al*w
        elif k=="l1": gg=gg+al*np.sign(w)
        return gg
    cons=({"type":"eq","fun":lambda w:w.sum()-1},) if con=="eq" else ()
    t0=time.time()
    try:
        r=minimize(f,ws.copy(),method="SLSQP",jac=g,constraints=cons,options={"maxiter":1000,"ftol":1e-10})
    except Exception as e:
        print("ERR",kind,alpha,con,e); continue
    wf=r.x; mt,mae,pen=evalfun(wf,kind,alpha)
    print("VAR %-4s a%.0e %-4s ok=%s nit=%d obj %.5f mae %.5f pen %.5f sum %.6f L1 %.4f maxdiff %.4f corr %.6f %s %.1fs"%(
        kind,alpha,con,r.success,int(r.nit),mt,mae,pen,wf.sum(),np.abs(wf).sum(),np.max(np.abs(wf-ws)),float(np.corrcoef(wf,ws)[0,1]),str(r.message)[:28],time.time()-t0),flush=True)
    # also saved objective under same
    st,smae,spen=evalfun(ws,kind,alpha)
    print("    saved: obj %.5f mae %.5f pen %.5f sum %.6f L1 %.4f"%(st,smae,spen,ws.sum(),np.abs(ws).sum()),flush=True)
