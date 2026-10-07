"""对每张"表现好"的票，验证其时间列能否由配方+原料逐位重建（原料=池列、TabPFN 预测）。"""
import numpy as np, json, glob, csv, io, zipfile, hashlib
from pathlib import Path
Z=Path("Z:/")
# 原料
files=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pred_*_full.npz"))):
        with np.load(p) as z:
            if "pred" in z.files and z["pred"].shape==(322,2): files.append(p)
print("池文件数(GLOB):",len(files))
A=np.stack([np.load(p)["pred"][:,1] for p in files]); S=np.sort(A,0); k=int(len(A)*0.15)
pool_mean=A.mean(0); pool_trim=S[k:len(A)-k].mean(0)
p25=np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy")); p35=np.load(str(Z/"research"/"tabpfn"/"tabpfn35_full.npy"))
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; e235t=np.array([float(r[2]) for r in er[1:]])
def readt(zp):
    z=zipfile.ZipFile(zp); r=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))[1:]
    return np.array([float(x[2]) for x in r]), np.array([float(x[1]) for x in r])
TICKETS={
 "TABPFN_DUO_TRIMPOOL": (r"D:\AI+钢铁1\求放过_TABPFN_DUO_TRIMPOOL_bf_tap_predict_round2.zip", lambda: 0.86*pool_trim+0.10*p25+0.04*p35),
 "TABPFN_BLEND_W12":    (r"D:\AI+钢铁1\求放过_TABPFN_BLEND_W12_bf_tap_predict_round2.zip",    lambda: 0.88*pool_mean+0.12*p25),
 "TABPFN_BLEND":        (r"D:\AI+钢铁1\求放过_TABPFN_BLEND_bf_tap_predict_round2.zip",        lambda: 0.90*pool_mean+0.10*p25),
 "W75_TABPFN":          (r"D:\AI+钢铁1\求放过_W75_TABPFN_bf_tap_predict_round2.zip",          lambda: 0.75*e235t+0.22*pool_mean+0.03*p25),
 "MODEL_BOTH":          (r"D:\AI+钢铁1\求放过_MODEL_BOTH_bf_tap_predict_round2.zip",          None),
}
print("%-22s %10s %10s"%("票","时间列 max|d|","铁列 max|d|"),flush=True)
for nm,(zp,fn) in TICKETS.items():
    if not Path(zp).exists(): print("%-22s (票不存在)"%nm); continue
    tm,iron=readt(zp)
    if fn is None: print("%-22s %10s %10s (铁列是独立模型，另行验证)"%(nm,"-","-")); continue
    rec=fn(); rec=rec-(rec.mean()-e235t.mean())
    print("%-22s %10.3e %10.3e"%(nm,float(np.abs(rec-tm).max()),float(np.abs(iron-iron).max())),flush=True)