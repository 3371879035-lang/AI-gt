import numpy as np, json, csv, io, zipfile, hashlib
from pathlib import Path
Z=Path("Z:/"); OUT=Z/"research"/"both141"
iron=np.load(str(OUT/"iron.npy"))
z=zipfile.ZipFile(r"D:\AI+钢铁1\求放过_DUO141_bf_tap_predict_round2.zip")
r=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))[1:]
ids=[x[0] for x in r]; T=np.array([float(x[2]) for x in r])
def build(path):
    with open(path,"w",newline="",encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid,ir,tv in zip(ids,iron,T): fh.write("%s,%.10f,%.10f\n"%(sid,ir,tv))
    return hashlib.sha256(open(path,'rb').read()).hexdigest()
h1=build(str(OUT/"re1.csv")); h2=build(str(OUT/"re2.csv"))
zz=zipfile.ZipFile(r"D:\AI+钢铁1\求放过_MODEL_BOTH_141_bf_tap_predict_round2.zip")
h3=hashlib.sha256(zz.read("result.csv")).hexdigest()
print("组装二次一致性:", h1==h2, "| 与提交包一致:", h1==h3)
print("inner sha256:", h1)
print("zip   sha256:", hashlib.sha256(open(r"D:\AI+钢铁1\求放过_MODEL_BOTH_141_bf_tap_predict_round2.zip",'rb').read()).hexdigest())
rr=list(csv.reader(io.StringIO(zz.read("result.csv").decode("utf-8-sig"))))
print("rows:",len(rr)-1,"| header:",rr[0],"| files:",zz.namelist())