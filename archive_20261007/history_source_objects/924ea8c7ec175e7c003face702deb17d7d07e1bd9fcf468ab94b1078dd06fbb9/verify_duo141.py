import numpy as np, json, hashlib, io, zipfile
from pathlib import Path
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: A=z["pool"]
S=np.sort(A,0); k=int(len(A)*0.15); Pt=S[k:len(A)-k].mean(0)
p25=np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy")); p35=np.load(str(Z/"research"/"tabpfn"/"tabpfn35_full.npy"))
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
iron=(KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").splitlines()
E235_MEAN=126.24783052173914
T2=0.86*Pt+0.10*p25+0.04*p35; T2=T2-(T2.mean()-E235_MEAN)
buf=io.StringIO(); buf.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
for sid,ir,tv in zip(ids,iron,T2): buf.write("%s,%s,%.10f\n"%(sid,ir,tv))
h=hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()
z=zipfile.ZipFile(r"D:\AI+钢铁1\求放过_DUO141_bf_tap_predict_round2.zip")
hz=hashlib.sha256(z.read("result.csv")).hexdigest()
print("DUO141 重组(钉死常数) sha256:", h)
print("包内                        sha256:", hz)
print("=== DUO141 复现:", h==hz)