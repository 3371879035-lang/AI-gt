import zipfile, hashlib, io, csv, json
import numpy as np
from pathlib import Path
D=Path(r"D:\AI+钢铁1"); KIT=Path(r"Z:\REPRO_KIT_POOL141")
p=D/"求放过_FINAL_A_bf_tap_predict_round2.zip"
print("PATH :",p, " exists:",p.exists())
print("ZIP  :",hashlib.sha256(p.read_bytes()).hexdigest())
z=zipfile.ZipFile(p); print("FILES:",z.namelist())
raw=z.read("result.csv"); print("INNER:",hashlib.sha256(raw).hexdigest())
rd=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
print("HEADER:",rd[0]," ROWS:",len(rd)-1)
print("FIRST:",rd[1]); print("LAST :",rd[-1])
ids=[str(x) for x in json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))]
print("id order == official kit order:", [r[0] for r in rd[1:]]==ids)
ir=np.array([float(r[1]) for r in rd[1:]]); tv=np.array([float(r[2]) for r in rd[1:]])
print("iron mean %.4f  time mean %.6f  finite:%s  positive:%s"%(ir.mean(),tv.mean(),np.isfinite(ir).all() and np.isfinite(tv).all(),(ir>0).all() and (tv>0).all()))