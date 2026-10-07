import numpy as np, json, hashlib, io, zipfile, csv
from pathlib import Path
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: A=z["pool"]
pool_mean=A.mean(0); S=np.sort(A,0); k=int(len(A)*0.15); trim=S[k:len(A)-k].mean(0)
p25=np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy"))
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
iron=(KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").splitlines()
M=126.24783052173914
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh:
    er=list(csv.reader(fh))
e235t=np.array([float(r[2]) for r in er[1:]])
rec={"BLEND141_W12":0.88*pool_mean+0.12*p25,"W75_141_TABPFN":0.75*e235t+0.22*pool_mean+0.03*p25}
for nm,T in rec.items():
    T=T-(T.mean()-M)
    buf=io.StringIO(); buf.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,T): buf.write("%s,%s,%.10f\n"%(sid,ir,tv))
    h=hashlib.sha256(buf.getvalue().encode()).hexdigest()
    zp=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%nm
    hz=hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()
    print("%-16s inner %s  pkg %s  -> %s"%(nm,h[:24],hz[:24],"MATCH" if h==hz else "MISMATCH"))