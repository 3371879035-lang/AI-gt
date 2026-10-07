import zipfile,hashlib,io,csv,json
import numpy as np
from pathlib import Path
D=Path(r"D:\AI+钢铁1"); KIT=Path(r"Z:\REPRO_KIT_POOL141")
ids=[str(x) for x in json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))]
E235=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
print("=== FINAL VERIFICATION of the BEST submitted ticket ===")
for tag in ("E235xmed18130","E235xmed18135","E235xmed18140","E235xmed18110"):
    p=D/("求放过_%s_bf_tap_predict_round2.zip"%tag)
    if not p.exists(): print(tag,"MISSING"); continue
    z=zipfile.ZipFile(p); raw=z.read("result.csv"); rd=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    ir=np.array([float(r[1]) for r in rd[1:]]); tv=np.array([float(r[2]) for r in rd[1:]])
    print("%-14s files=%s rows=%d ids_ok=%s iron==E235:%s time_mean=%.6f zip=%s"%(
        tag,z.namelist()==["result.csv"],len(rd)-1,[r[0] for r in rd[1:]]==ids,
        np.array_equal(ir,E235),tv.mean(),hashlib.sha256(p.read_bytes()).hexdigest()[:16]))
print()
print("=== materials package ===")
M=Path(r"Z:\SUBMIT_MATERIALS")
z=Path(r"Z:\SUBMIT_MATERIALS.zip")
print("zip exists:",z.exists(),"size %.2f MB"%(z.stat().st_size/1e6) if z.exists() else "")
print("README:",(M/"README.md").exists(),"VALIDATION:",(M/"VALIDATION.txt").exists())
print((M/"VALIDATION.txt").read_text(encoding="utf-8")[:300])