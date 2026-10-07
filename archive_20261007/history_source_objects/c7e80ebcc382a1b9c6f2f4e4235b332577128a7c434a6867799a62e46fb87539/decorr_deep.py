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
B=r"Z:\research"
A=[]   # (name, array)
for i,(t,s) in enumerate(MS): A.append(("kit_%s_%d"%(t,s), MEM[i]))
FAM={}
def add_family(name, tmpls):
    got=[]
    for t in tmpls:
        d={}; ok=True
        for f in FL:
            p=t.replace("{F}",f)
            if not os.path.exists(p): ok=False;break
            z=np.load(p); a=z["time"] if "time" in z.files else (z["pred"] if "pred" in z.files else None)
            if a is None or len(a)!=len(FO[f]): ok=False;break
            d[f]=a
        if ok: got.append(fa(d))
    FAM[name]=got
    for k,g in enumerate(got): A.append(("%s#%d"%(name,k), g))
tags_cfg=sorted({os.path.basename(p).split("__")[0] for p in glob.glob(B+r"\cfgpool\pool\*.npz")})
for tg in tags_cfg:
    seeds=sorted({os.path.basename(p).split("__")[1] for p in glob.glob(B+r"\cfgpool\pool\%s__*.npz"%tg)})
    add_family("cfg_"+tg,[B+r"\cfgpool\pool\%s__%s__{F}.npz"%(tg,s) for s in seeds])
tags_rnd=sorted({os.path.basename(p).split("__")[0] for p in glob.glob(B+r"\rndpool\pool\*.npz")})
for tg in tags_rnd:
    seeds=sorted({os.path.basename(p).split("__")[1] for p in glob.glob(B+r"\rndpool\pool\%s__*.npz"%tg)})
    add_family("rnd_"+tg,[B+r"\rndpool\pool\%s__%s__{F}.npz"%(tg,s) for s in seeds])
tags_x=sorted({os.path.basename(p).split("__")[0] for p in glob.glob(B+r"\xpool\pool\*.npz")})
for tg in tags_x:
    seeds=sorted({os.path.basename(p).split("__")[1] for p in glob.glob(B+r"\xpool\pool\%s__*.npz"%tg)})
    add_family("x_"+tg,[B+r"\xpool\pool\%s__%s__{F}.npz"%(tg,s) for s in seeds])
tags_m=sorted({os.path.basename(p).split("__")[0] for p in glob.glob(B+r"\newpool4\pool\*.npz")})
for tg in tags_m:
    seeds=sorted({os.path.basename(p).split("__")[1] for p in glob.glob(B+r"\newpool4\pool\%s__*.npz"%tg)})
    add_family("m4_"+tg,[B+r"\newpool4\pool\%s__%s__{F}.npz"%(tg,s) for s in seeds])
add_family("d16",[B+r"\newpool2\pool\d16__%d__{F}.npz"%s for s in list(range(260940,260944))+[260927]+[260944+i for i in range(12)]])
for d,pref in (("newpool3",""),("newpool5",""),("newpool6","")):
    for p in sorted(glob.glob(B+"\\"+d+r"\pool\*.npz")):
        base=os.path.basename(p)
        if "__" not in base: continue
        tg=base.split("__")[0]
        add_family(d+"_"+tg,[B+"\\"+d+r"\pool\%s__{F}.npz"%tg])
base_mae=float(np.abs(M6-y).mean())
print("M6 parent MAE %.4f | families loaded %d | seed arrays %d" % (base_mae,len(FAM),len(A)))
keep=[(nm,a) for nm,a in A if np.abs(a-y).mean() < base_mae*1.15]
print("arrays within +15%% of parent: %d" % len(keep))
names=[k for k,_ in keep]; MAT=np.stack([a for _,a in keep]); R=MAT-y
maes=np.abs(R).mean(1)
C=np.corrcoef(R)
iu=np.triu_indices(len(keep),1); cv=C[iu]
print("pairwise residual corr among kept arrays: min %.4f  p1 %.4f  median %.4f" % (cv.min(), np.percentile(cv,1), np.median(cv)))
print("pairs below corr 0.90: %d / %d ; below 0.95: %d" % ((cv<0.90).sum(), len(cv), (cv<0.95).sum()))
order=np.argsort(cv)[:15]
print("\nlowest-corr pairs (with best achievable 2-model blend):")
for o in order:
    i,j=iu[0][o],iu[1][o]
    best=(9e9,None)
    for w in np.arange(0,1.001,0.05):
        m=float(np.abs(w*MAT[i]+(1-w)*MAT[j]-y).mean())
        if m<best[0]: best=(m,w)
    ref=min(maes[i],maes[j])
    print("  %-18s x %-18s corr %.4f | MAE %.3f/%.3f bestblend %.4f (w=%.2f) gain %+.4f" % (names[i],names[j],cv[o],maes[i],maes[j],best[0],best[1],best[0]-ref))
# multi-model aggregation
ordm=np.argsort(maes)
print("\nbest single arrays:")
for i in ordm[:8]: print("   %-20s MAE %.4f" % (names[i],maes[i]))
for k in (2,3,5,8,12,20,40):
    sel=ordm[:k]
    mn=float(np.abs(MAT[sel].mean(0)-y).mean()); md=float(np.abs(np.median(MAT[sel],0)-y).mean())
    print("  top-%-3d mean %.4f (%+.4f) | median %.4f (%+.4f)" % (k,mn,mn-base_mae,md,md-base_mae))
json.dump({"names":names,"mae":[float(x) for x in maes],"base":base_mae}, open(r"Z:\logs\decorr_deep.json","w"))
print("\nDONE")