"""Subset-blend tickets: pick top-k experts by |corr(dev pred, E235 residual)|, median them, blend with E235 time."""
import sys, json, csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
K=int(sys.argv[1]); W=float(sys.argv[2]); TAG=sys.argv[3]
Z=Path("Z:/"); D=Path(r"D:\AI+钢铁1"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts")
KIT=Z/"REPRO_KIT_POOL141"; LVL=126.24783052173914
FL=("dev0","dev1","dev2")
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
iron=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
# --- incumbent (official best) column: from the FRESH E235 rerun
rd=list(csv.reader(io.StringIO((Z/"REPRO_E235_FRESH"/"result.csv").read_text(encoding="utf-8-sig"))))
assert [r[0] for r in rd[1:]]==[str(s) for s in ids]
et=np.array([float(r[2]) for r in rd[1:]]); iron_fresh=np.array([float(r[1]) for r in rd[1:]])
assert np.array_equal(iron,iron_fresh)
# --- dev residual correlations (per fold, averaged)
P141=np.load(str(Z/"research"/"pool141_dev.npz"))
P40={f:np.stack([np.load(str(Z/"research"/"poolT_folds"/("t_%d__%s.npz"%(s,f))))["time"] for s in range(500001,500041)]) for f in FL}
cors=[]
for f in FL:
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        r=z["truth"][:,1]-z["pred"][:,1]
    M=np.vstack([P141[f],P40[f]])
    cors.append([np.corrcoef(M[i],r)[0,1] for i in range(M.shape[0])])
cors=np.mean(np.array(cors),0)
sel=np.argsort(-np.abs(cors))[:K]
print("selected %d experts (top by |corr| with E235 residual); |corr| range %.3f..%.3f"%(K,np.abs(cors)[sel].min(),np.abs(cors)[sel].max()))
# --- full (322) columns for the selected experts, median, level-align, blend
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: F141=z["pool"]
F40=np.stack([np.load(str(Z/"research"/"poolT"/("t_%d.npy"%s))) for s in range(500001,500041)])
FA=np.vstack([F141,F40])
pool=np.median(FA[sel],0); pool=pool-(pool.mean()-et.mean())
t=(1-W)*et+W*pool; t=t-(t.mean()-LVL)
buf="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron,t))
q=D/("%s_result.csv"%TAG); q.write_text(buf,encoding="utf-8",newline="")
z=D/("求放过_%s_bf_tap_predict_round2.zip"%TAG)
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("%s: k=%d w=%.2f amp=%.4f s zip=%s inner=%s"%(TAG,K,W,float(np.abs(t-et).mean()),
      hashlib.sha256(z.read_bytes()).hexdigest(), hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()))
np.save(str(Z/"research"/("subset%d.npy"%K)),sel)