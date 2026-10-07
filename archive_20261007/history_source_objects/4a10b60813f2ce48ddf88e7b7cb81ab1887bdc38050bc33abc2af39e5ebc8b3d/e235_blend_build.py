import sys, numpy as np, json, csv, zipfile, hashlib, io
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); KIT=Z/"REPRO_KIT_POOL141"; LVL=126.24783052173914
FL=("dev0","dev1","dev2")
E={}
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        E[f]={k:z[k].copy() for k in ("valid_idx","pred","parent","truth")}
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
def A181(f): return np.vstack([P141[f],P40[f]])
def trim(M,q):
    S=np.sort(M,0); k=int(len(S)*q); return S[k:len(S)-k].mean(0)
POOLS={"med181":lambda f:np.median(A181(f),0),"med141":lambda f:np.median(P141[f],0),
       "mean141":lambda f:P141[f].mean(0),"trim181_30":lambda f:trim(A181(f),0.30),
       "trim141_30":lambda f:trim(P141[f],0.30),"mean181":lambda f:A181(f).mean(0)}
def wmf(p,f):
    y=E[f]["truth"][:,1]; return float(np.abs(p-y).sum()/np.abs(y).sum())
rows=[]
for nm,fn in POOLS.items():
    for w in (0.05,0.10,0.15,0.20,0.30):
        ds={}; amp=0.0
        for f in FL:
            b=E[f]["pred"][:,1]; c=fn(f); c=c-(c.mean()-b.mean()); t=(1-w)*b+w*c
            ds[f]=50.0*(wmf(b,f)-wmf(t,f)); amp+=float(np.abs(t-b).mean())/3
        rows.append((nm,w,float(np.mean(list(ds.values()))),min(ds.values()),ds,amp))
rows.sort(key=lambda r:-r[3])
print("%-12s %5s %9s %9s  %s"%("pool","w","mean dS","min dS","per-fold"))
for r in rows[:14]:
    print("%-12s %5.2f %+9.4f %+9.4f  %s amp %.3fs"%(r[0],r[1],r[2],r[3],{k:round(v,4) for k,v in r[4].items()},r[5]))
json.dump([{"pool":r[0],"w":r[1],"mean":r[2],"min":r[3],"per_fold":{k:float(v) for k,v in r[4].items()},"amp":r[5]} for r in rows],open(r"Z:\research\e235_blend.json","w"),indent=1)
# ---------- build tickets ----------
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
iron=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
e235p=Path(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv")
rd=list(csv.reader(io.StringIO(e235p.read_text(encoding="utf-8-sig"))))
assert [r[0] for r in rd[1:]]==[str(s) for s in ids]
e235_t=np.array([float(r[2]) for r in rd[1:]])
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: F141=z["pool"]
F40=np.stack([np.load(str(Z/"research"/"poolT"/("t_%d.npy"%s))) for s in range(500001,500041)])
FA181=np.vstack([F141,F40])
FT={"med181":np.median(FA181,0),"med141":np.median(F141,0),"mean141":F141.mean(0),
    "trim181_30":(lambda S:S[int(len(S)*0.30):len(S)-int(len(S)*0.30)].mean(0))(np.sort(FA181,0))}
built={}
for nm in ("med181","med141"):
    for w in (0.10,0.20):
        t=(1-w)*e235_t+w*(FT[nm]-(FT[nm].mean()-e235_t.mean()))
        t=t-(t.mean()-LVL)
        tag="E235x%s%d"%(nm,w*100)
        csvtxt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron,t))
        q=Path(r"D:\AI+钢铁1")/("%s_result.csv"%tag); q.write_text(csvtxt,encoding="utf-8",newline="")
        z=Path(r"D:\AI+钢铁1")/("求放过_%s_bf_tap_predict_round2.zip"%tag)
        with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
        z2=Path(r"D:\AI+钢铁1")/("求放过_%s_verify_bf_tap_predict_round2.zip"%tag)
        with zipfile.ZipFile(z2,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
        h1=hashlib.sha256(z.read_bytes()).hexdigest(); h2=hashlib.sha256(z2.read_bytes()).hexdigest()
        built[tag]=(h1,hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest(),h1==h2,float(np.abs(t-e235_t).mean()))
print("\n=== built tickets ===")
for k,v in built.items(): print("%-14s zip %s\n               inner %s det=%s amp=%.4fs"%(k,v[0],v[1],v[2],v[3]))