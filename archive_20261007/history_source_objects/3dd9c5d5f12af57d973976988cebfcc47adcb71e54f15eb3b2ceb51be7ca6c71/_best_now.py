import zipfile, hashlib, io, csv
import numpy as np
from pathlib import Path
D=Path(r"D:\AI+钢铁1")
E235=np.array([float(x) for x in Path(r"Z:\REPRO_KIT_POOL141\inputs\e235_iron.txt").read_text(encoding="utf-8").split()])
names=["MODEL_BOTH_141","DUO141","BLEND141_W12","W75_141_TABPFN","POOL141_REPRO"]
rows={}
for nm in names:
    p=D/("求放过_%s_bf_tap_predict_round2.zip"%nm)
    z=zipfile.ZipFile(p); inner=z.namelist()
    raw=z.read("result.csv"); h=hashlib.sha256(raw).hexdigest()
    rd=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    ir=np.array([float(r[1]) for r in rd[1:]]); tv=np.array([float(r[2]) for r in rd[1:]])
    rows[nm]=(p.name,inner,h,[float(x) for x in ir],[float(x) for x in tv])
    print("%-16s files=%s rows=%d inner=%s  iron==E235:%s (max|d|=%.2e)  time_mean=%.6f"%(nm,inner,len(rd)-1,h[:16],np.array_equal(ir,E235),np.max(np.abs(ir-E235)),tv.mean()))
base=rows["MODEL_BOTH_141"]
for nm in names[1:]:
    a=np.array(rows[nm][4]); b=np.array(base[4])
    print("time %-16s vs MODEL_BOTH_141: max|d|=%.4f mean_d=%+.4f"%(nm,np.max(np.abs(a-b)),(a-b).mean()))