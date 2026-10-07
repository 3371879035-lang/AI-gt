import sys, os, json, glob, csv, hashlib, shutil
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_DUO"; IN=KIT/"inputs"
# 1) 收集"池"的 423 个全量预测 -> 压缩成一个数组文件（部署侧的池列原始输入）
fulls=[]
for d in ("cfgpool","rndpool","xpool","newpool2","newpool4"):
    for p in sorted(glob.glob(str(Z/"research"/d/"pred_*_full.npz"))):
        with np.load(p) as z:
            if "pred" in z.files and z["pred"].shape==(322,2): fulls.append(z["pred"][:,1])
A=np.stack(fulls); np.savez_compressed(IN/"pool_full_time.npz", pool=A)
shutil.copy2(Z/"research"/"tabpfn"/"tabpfn_full.npy", IN/"tabpfn25_full.npy")
shutil.copy2(Z/"research"/"tabpfn"/"tabpfn_lowskew_full.npy", IN/"tabpfn_lowskew_full.npy")
# note: DUO ticket 用的是 2.5(default)+3.5；DUO 票构造时用的是 tabpfn_full(2.5 default) 与 tabpfn35_full
shutil.copy2(Z/"research"/"tabpfn"/"tabpfn35_full.npy", IN/"tabpfn35_full.npy")
# 参考列（E235 的 id 与铁列）
ref=r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv"
rows=list(csv.reader(open(ref,encoding="utf-8-sig")))[1:]
json.dump({"ids":[r[0] for r in rows]}, open(IN/"sample_ids.json","w"), ensure_ascii=False)
with open(IN/"e235_iron.txt","w",encoding="utf-8",newline="") as fh:
    for r in rows: fh.write(r[1]+"\n")
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda: f.read(1<<20), b""): h.update(b)
    return h.hexdigest()
man={p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted(IN.iterdir())}
json.dump(man, open(KIT/"INPUT_MANIFEST.json","w"), indent=1)
print("inputs:", list(man))