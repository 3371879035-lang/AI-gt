import numpy as np, sys, glob, os, json
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
from _common import load_all
Z="/research/"
MS,M6,MEM,MDV,PARTS = VE._build()
SUB=VE.SUB; y=VE.y[SUB]
X,names,Y,parent_t,cover,folds,n = load_all()
FL=("dev0","dev1","dev2")
FO={f:np.asarray(folds[f]["valid"]) for f in FL}
FC=np.full(n,-1); POS=np.full(n,-1)
for ci,f in enumerate(FL): FC[FO[f]]=ci; POS[FO[f]]=np.arange(len(FO[f]))
def fa(arrs):
    o=np.zeros(len(SUB))
    for ci,f in enumerate(FL):
        m=FC[SUB]==ci; o[m]=arrs[f][POS[SUB[m]]]
    return o
def load_pool(files):
    # files: list of (path_template) with {f}
    out=[]
    for tmpl in files:
        d={}
        ok=True
        for f in FL:
            p=tmpl.replace("{F}",f)
            if not os.path.exists(p): ok=False; break
            z=np.load(p); 
            k="time" if "time" in z.files else ("pred" if "pred" in z.files else None)
            a=z[k] if k else None
            if a is None or len(a)!=len(FO[f]): ok=False; break
            d[f]=a
        if ok: out.append(fa(d))
    return out
import itertools
BASE=r"Z:\research"
fam={}
fam["cfg_c8"]=[os.path.join(BASE,"cfgpool","pool","c8__%d__{F}.npz"%s) for s in range(340001,340040)]
fam["cfg_o1"]=[os.path.join(BASE,"cfgpool","pool","o1__%d__{F}.npz"%s) for s in range(340001,340040)]
for tg in ["c1","c3","c10","c11","d2","d4"]:
    fam["cfg_"+tg]=[os.path.join(BASE,"cfgpool","pool","%s__%d__{F}.npz"%(tg,s)) for s in range(340001,340009)]
fam["d16"]=[os.path.join(BASE,"newpool2","pool","d16__%d__{F}.npz"%s) for s in list(range(260940,260944))+[260927]+[260944+i for i in range(12)]]
fam["rnd"]=[os.path.join(BASE,"rndpool","pool","%s__%d__{F}.npz"%(t,s)) for t in ["r%04d"%i for i in range(1,17)] for s in range(350001,350006)]
fam["x"]=[os.path.join(BASE,"xpool","pool","%s__%d__{F}.npz"%(t,s)) for t in ["x%d"%i for i in range(1,9)] for s in range(400001,400007)]
fam["m_loop8"]=[os.path.join(BASE,"newpool4","pool","%s__%d__{F}.npz"%("m%04d"%i,j)) for i in range(1,40) for j in range(280001,280004)]
fam["v20y"]=[os.path.join(BASE,"v20ypool","%s__{F}.npz"%v) for v in ["v2","v3","v4","v5","v6"]]
def split_test(cand, base, rows=10):
    m=y
    wins=0; ds=[]
    for i in range(rows):
        rs=np.random.RandomState(20261+i); idx=rs.permutation(len(SUB)); half=idx[:len(idx)//2]
        d=(np.abs(cand[half]-m[half]).mean()-np.abs(base[half]-m[half]).mean()); ds.append(d)
        wins+= (d<0)
    return wins, float(np.mean(ds))
print("reference M6 MAE %.4f | MEM-mean %.4f | MDV %.4f" % (np.abs(M6-y).mean(), np.abs(MEM.mean(0)-y).mean(), np.abs(MDV-y).mean()))
res={}
for name,tmpls in fam.items():
    A=load_pool(tmpls)
    if len(A)<2: print("%-10s no arrays" % name); continue
    P=np.mean(np.stack(A),0)
    mae=float(np.abs(P-y).mean()); corr=float(np.corrcoef(P-y,M6-y)[0,1])
    line="%-10s N=%3d  MAE %8.4f (%+7.4f)  corr %+0.4f" % (name,len(A),mae,mae-np.abs(M6-y).mean(),corr)
    best=None
    for w in (0.0,0.1,0.2,0.3,0.5,0.7,1.0):
        b=w*M6+(1-w)*P; bm=float(np.abs(b-y).mean())
        if best is None or bm<best[1]: best=(w,bm)
    wins,dm=split_test(P,M6)
    line+=" | bestblend w=%.1f MAE %8.4f (%+7.4f) | fresh50/50 vs M6: %d/10 wins, mean d %+0.4f" % (best[0],best[1],best[1]-np.abs(M6-y).mean(),wins,dm)
    print(line, flush=True)
    res[name]={"N":len(A),"mae":mae,"corr":corr,"best_w":best[0],"best_mae":best[1],"wins":wins,"d":dm}
json.dump(res, open(r"Z:\logs\pool_screen.json","w"), indent=1)
print("DONE")