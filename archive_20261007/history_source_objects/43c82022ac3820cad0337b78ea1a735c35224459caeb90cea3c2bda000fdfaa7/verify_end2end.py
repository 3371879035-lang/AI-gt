import numpy as np, json, hashlib, csv, io, zipfile
from pathlib import Path
KIT=Path(r"Z:\REPRO_KIT_POOL141"); RUN=Path(r"Z:\REPRO_RUN141")
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
with np.load(KIT/"inputs"/"experts_full_time.npz") as z: A=z["pool"]
B=[]; bad=[]
for i,(fam,tag,seed) in enumerate(keys):
    p=RUN/("%s_%s_%s.npy"%(fam,tag,seed))
    v=np.load(p); B.append(v)
    d=float(np.abs(v-A[i]).max())
    if d>0: bad.append((fam,tag,seed,d))
B=np.stack(B)
print("重训专家数: %d | 与复现包输入逐位不一致的个数: %d"%(len(B),len(bad)))
if bad: print("前 5 个不一致:",bad[:5])
print("全局 max|d| = %.3e"%float(np.abs(B-A).max()))
# 用重训结果组装
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
iron=(KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").splitlines()
T=B.mean(0); T=T-(T.mean()-126.24783052173914)
buf=io.StringIO(); buf.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
for sid,ir,tv in zip(ids,iron,T): buf.write("%s,%s,%.10f\n"%(sid,ir,tv))
h=hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()
z=zipfile.ZipFile(r"D:\AI+钢铁1\求放过_POOL141_REPRO_bf_tap_predict_round2.zip")
hz=hashlib.sha256(z.read("result.csv")).hexdigest()
print("重训组装 sha256: %s"%h)
print("提交包内  sha256: %s"%hz)
print("=== 端到端复现成功: %s"%(h==hz))