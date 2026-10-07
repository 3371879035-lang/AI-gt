import zipfile,hashlib,numpy as np
from pathlib import Path
p=Path(r"D:\AI+钢铁1\求放过_DUO141_bf_tap_predict_round2.zip")
print("zip  sha256:",hashlib.sha256(p.read_bytes()).hexdigest())
print("inner sha256:",hashlib.sha256(zipfile.ZipFile(p).read("result.csv")).hexdigest())
import csv,io
rd=list(csv.reader(io.StringIO(zipfile.ZipFile(p).read("result.csv").decode("utf-8-sig"))))
print("header:",rd[0],"rows:",len(rd)-1)
# incumbent iron dev MAE vs ironT (MODEL_BOTH_141 iron)
Y=np.array([[float(r[1]),float(r[2])] for r in rd[1:]])
import json
P=np.load(r"Z:\research\iron_w07_oof.npy")[:,0]
F={f:np.asarray(json.loads((Path("Z:/repro_repo")/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
import csv as c2
with open(r"Z:\repro_repo\work\v20y_final_20260926\data\train_samples.csv",encoding="utf-8-sig",newline="") as fh:
    T=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in c2.DictReader(fh)])
print("\n%-8s %-12s %-12s %-10s"%("fold","INC iron","ironT iron","delta"))
for f in F:
    va=F[f]; a=np.abs(P[va]-T[va,0]).mean(); b=np.abs(np.load(r"Z:\research\ironT\iron_%s.npy"%f)-T[va,0]).mean()
    print("%-8s %-12.4f %-12.4f %+.4f"%(f,a,b,b-a))