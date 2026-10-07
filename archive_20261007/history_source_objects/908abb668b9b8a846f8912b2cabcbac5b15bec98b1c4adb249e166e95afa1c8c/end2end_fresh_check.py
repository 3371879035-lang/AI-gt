"""END-TO-END FRESH REPRODUCTION CHECK for 求放过_E235xmed18110.
Uses ONLY freshly regenerated artifacts:
  - Z:/REPRO_E235_FRESH/result.csv           (E235 official column, rerun offline from the kit)
  - Z:/REPRO_RUN141_FRESH/*.npy              (141 experts retrained from scratch)
  - Z:/REPRO_RUN40_FRESH/t_*.npy             (40 experts retrained from scratch)
Then rebuilds the ticket and compares with the shipped result.csv hash."""
import json, csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
Z=Path("Z:/"); D=Path(r"D:\AI+钢铁1"); KIT=Z/"REPRO_KIT_POOL141"; LVL=126.24783052173914
W=0.10
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
print("1) fresh E235 column")
q=Z/"REPRO_E235_FRESH"/"result.csv"
print("   sha256          :",sha(q))
print("   matches receipt :", sha(q)=="0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c")
rd=list(csv.reader(io.StringIO(q.read_text(encoding="utf-8-sig"))))
assert rd[0]==["sample_id","pred_tap_iron","pred_tap_time_len"]
ids=[r[0] for r in rd[1:]]
e235_iron=np.array([float(r[1]) for r in rd[1:]]); e235_t=np.array([float(r[2]) for r in rd[1:]])
print("2) fresh 141 experts vs pinned kit")
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: A141_ref=z["pool"]
cols=[]; bad=[]
for i,(fam,tag,seed) in enumerate(keys):
    p=Z/"REPRO_RUN141_FRESH"/("%s_%s_%s.npy"%(fam,tag,seed))
    if not p.exists(): bad.append(("missing",fam,tag,seed)); continue
    a=np.load(str(p)); cols.append(a)
    if not np.array_equal(a,A141_ref[i]): bad.append(("mismatch",fam,tag,seed,float(np.abs(a-A141_ref[i]).max())))
print("   experts found %d/141 | problems %d"%(len(cols),len(bad)), bad[:5])
A141=np.stack(cols)
print("3) fresh 40 experts vs pinned poolT")
A40=np.stack([np.load(str(Z/"REPRO_RUN40_FRESH"/("t_%d.npy"%s))) for s in range(500001,500041)])
A40ref=np.stack([np.load(str(Z/"research"/"poolT"/("t_%d.npy"%s))) for s in range(500001,500041)])
print("   max|d| = %.3e  identical=%s"%(np.abs(A40-A40ref).max(), np.array_equal(A40,A40ref)))
print("4) rebuild ticket from fresh pieces only")
pool=np.median(np.vstack([A141,A40]),0); pool=pool-(pool.mean()-e235_t.mean())
t=(1-W)*e235_t+W*pool; t=t-(t.mean()-LVL)
buf="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(ids,e235_iron,t))
h=hashlib.sha256(buf.encode("utf-8")).hexdigest()
print("   rebuilt result.csv sha256 :",h)
print("   shipped result.csv sha256 :","6199d7beb7922d6a2f5e557206a6952596966e732a5f57b280d578a27e5a3926")
print("   MATCH:", h=="6199d7beb7922d6a2f5e557206a6952596966e732a5f57b280d578a27e5a3926")