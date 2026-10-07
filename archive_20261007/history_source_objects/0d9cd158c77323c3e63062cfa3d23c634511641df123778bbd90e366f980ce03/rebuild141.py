"""用【钉死的 141 专家池】重建三张 TabPFN 票（池已端到端验证；TabPFN 2.5 推理已验证逐位）。"""
import numpy as np, json, csv, io, zipfile, hashlib
from pathlib import Path
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"
with np.load(KIT/"inputs"/"experts_full_time.npz") as z: A=z["pool"]
pool_mean=A.mean(0); S=np.sort(A,0); k=int(len(A)*0.15); pool_trim=S[k:len(A)-k].mean(0)
p25=np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy")); p35=np.load(str(Z/"research"/"tabpfn"/"tabpfn35_full.npy"))
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
iron=(KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").splitlines()
E235_MEAN=126.24783052173914
E=Z/"research"/"tabpfn"; out=Z/"research"/"final_build"
recipes={
 "DUO141":      0.86*pool_trim+0.10*p25+0.04*p35,
 "BLEND141_W12":0.88*pool_mean+0.12*p25,
 "W75_141_TABPFN":None,   # 需要 E235 时间列
}
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
e235t=np.array([float(r[2]) for r in er[1:]])
recipes["W75_141_TABPFN"]=0.75*e235t+0.22*pool_mean+0.03*p25
for nm,T in recipes.items():
    T=T-(T.mean()-E235_MEAN)
    q=out/("%s_result.csv"%nm)
    with open(q,"w",newline="",encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid,ir,tv in zip(ids,iron,T): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
    z=Path(r"D:\AI+钢铁1")/("求放过_%s_bf_tap_predict_round2.zip"%nm)
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
    print("%-16s inner %s | zip %s"%(nm,hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()[:24],
          hashlib.sha256(open(z,'rb').read()).hexdigest()[:24]),flush=True)
print("DONE",flush=True)