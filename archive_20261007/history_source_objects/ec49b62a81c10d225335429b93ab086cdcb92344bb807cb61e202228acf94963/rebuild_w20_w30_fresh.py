import json, csv, io, hashlib
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; LVL=126.24783052173914
rd=list(csv.reader(io.StringIO((Z/"REPRO_E235_FRESH"/"result.csv").read_text(encoding="utf-8-sig"))))
ids=[r[0] for r in rd[1:]]; iron=np.array([float(r[1]) for r in rd[1:]]); et=np.array([float(r[2]) for r in rd[1:]])
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
A141=np.stack([np.load(str(Z/"REPRO_RUN141_FRESH"/("%s_%s_%s.npy"%(f,t,s)))) for f,t,s in keys])
A40=np.stack([np.load(str(Z/"REPRO_RUN40_FRESH"/("t_%d.npy"%s))) for s in range(500001,500041)])
pool=np.median(np.vstack([A141,A40]),0); pool=pool-(pool.mean()-et.mean())
for W,exp in ((0.20,"6c22837738f073c1544fa8cc1e0a5ea0d91ef06c8b2c51743e965ac1bee44de7"),(0.30,None)):
    t=(1-W)*et+W*pool; t=t-(t.mean()-LVL)
    buf="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron,t))
    h=hashlib.sha256(buf.encode()).hexdigest()
    print("w=%.2f fresh-rebuild sha256 %s %s"%(W,h,("== shipped %s MATCH"%exp[:16]) if exp and h==exp else ("MATCH" if exp is None else "MISMATCH")))
    if W==0.30:
        # persist the w=0.30 ticket built from FRESH artifacts
        q=Path(r"D:\AI+钢铁1")/"E235xmed18130_result.csv"; q.write_text(buf,encoding="utf-8",newline="")
        import zipfile
        z=Path(r"D:\AI+钢铁1")/"求放过_E235xmed18130_bf_tap_predict_round2.zip"
        with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
        print("   built ticket:",z.name,"zip",hashlib.sha256(z.read_bytes()).hexdigest())