import zipfile,hashlib,io,csv,json
import numpy as np
from pathlib import Path
D=Path(r"D:\AI+钢铁1"); KIT=Path(r"Z:\REPRO_KIT_POOL141")
ids=[str(x) for x in json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))]
E235=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
ref=zipfile.ZipFile(D/"求放过_E235xmed18130_bf_tap_predict_round2.zip")
rrd=list(csv.reader(io.StringIO(ref.read("result.csv").decode("utf-8-sig"))))
ref_tv=np.array([float(r[2]) for r in rrd[1:]])
print("%-12s %-6s %-6s %-6s %-7s %-8s %s"%("tag","name","ids","finite","pos","time_ok","zip_sha256"))
for tag in ("DREAMCAT05","DREAMLGB05","DREAMFTT05","DREAMFTT08","DREAMFTX08"):
    p=D/("求放过_%s_bf_tap_predict_round2.zip"%tag); z=zipfile.ZipFile(p)
    raw=z.read("result.csv"); rd=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    ir=np.array([float(r[1]) for r in rd[1:]]); tv=np.array([float(r[2]) for r in rd[1:]])
    print("%-12s %-6s %-6s %-6s %-7s %-8s %s | max|d| %.3f"%(
      tag, z.namelist()==["result.csv"], [r[0] for r in rd[1:]]==ids, np.isfinite(ir).all(),
      (ir>0).all() and (tv>0).all(), np.array_equal(tv,ref_tv),
      hashlib.sha256(p.read_bytes()).hexdigest()[:32], np.abs(ir-E235).max()))
