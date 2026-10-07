"""Honest per-partition refits for stack3 excluding V18, with analytic MAE subgradient."""
import sys,time
import numpy as np
from pathlib import Path
sys.path.insert(0,r"Z:\driver")
import newbase_eval as NE, verified_eval as VE
from _common import load_all
from scipy.optimize import minimize
Z=Path("Z:/"); FL=("dev0","dev1","dev2")
_X,_N2,_Y,_PT,_CV,_FOLDS,N=load_all(); MS,M6,MEM,MDV,PARTS=VE._build(); yb=NE.yb; T2=NE.T2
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
A=np.stack(cols,1); d=np.load(Z/"research/stack3_weights.npz",allow_pickle=True); w=d["w"].astype(float); saved=[str(x) for x in d["names"]]
assert names==saved
def honest(mask,tag,lam=1.0):
    Am=A[:,mask]; nm=int(mask.sum()); w0=w[mask].copy(); w0=w0/w0.sum()
    ds=[]; t0=time.time()
    for bk,va,tr in PARTS:
        At=Am[tr]; yt=yb[tr]
        f=lambda ww: float(np.abs(yt-At@ww).mean())
        g=lambda ww: At.T@np.sign(At@ww-yt)/len(yt)
        r=minimize(f,w0,method="SLSQP",jac=g,bounds=[(0,1)]*nm,constraints=({"type":"eq","fun":lambda ww: ww.sum()-1},),options={"maxiter":120,"ftol":1e-8})
        wi=np.maximum(r.x,0); wi=wi/wi.sum(); w0=wi.copy()
        btr=At@wi; bva=Am[va]@wi; shift=float(np.mean(btr-T2[tr]))
        pred=T2[va]+lam*((bva-shift)-T2[va])
        ds.append(float((np.abs(yb[va]-pred)-np.abs(yb[va]-T2[va])).mean()))
    a=np.array(ds); print("HONEST3 %-10s lam %.2f mean %+.5f neg %d/%d bucket %.5f/%.5f/%.5f maxstdw %.4f %.1fs"%(
        tag,lam,a.mean(),int((a<0).sum()),len(a),a[0:2].mean(),a[2:4].mean(),a[4:6].mean(),np.std(ds),time.time()-t0),flush=True)
    return a
mask_nov18=np.array([not n.startswith("v18_") for n in names])
mask_onlyv18=np.array([n.startswith("v18_") for n in names])
res={}
res["nov18_100"]=honest(mask_nov18,"no_V18",1.0)
res["nov18_125"]=honest(mask_nov18,"no_V18",1.25)
res["onlyv18_100"]=honest(mask_onlyv18,"only_V18",1.0)
res["onlyv18_125"]=honest(mask_onlyv18,"only_V18",1.25)
np.savez_compressed(Z/"research/stack3_honest_nov18.npz",**res)
print("DONE3NOV18")
