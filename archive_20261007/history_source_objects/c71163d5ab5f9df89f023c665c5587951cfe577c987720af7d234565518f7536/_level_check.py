import numpy as np, zipfile, io, csv
from pathlib import Path
D=Path(r"D:\AI+钢铁1")
def col(nm, which=2):
    z=zipfile.ZipFile(D/("求放过_%s_bf_tap_predict_round2.zip"%nm))
    rd=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))
    return np.array([float(r[which]) for r in rd[1:]])
e235p=Path(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv")
rd=list(csv.reader(io.StringIO(e235p.read_text(encoding="utf-8-sig"))))
e235_t=np.array([float(r[2]) for r in rd[1:]]); e235_i=np.array([float(r[1]) for r in rd[1:]])
print("E235 shipped: time mean %.6f std %.4f | iron mean %.4f"%(e235_t.mean(),e235_t.std(),e235_i.mean()))
for nm in ("DUO141","MODEL_BOTH_141"):
    t=col(nm); i=col(nm,1)
    d=t-e235_t
    print("%-16s time mean %.6f (shift %+.3e s) rms|d| %.4f max|d| %.4f | iron max|d| %.4f"%(nm,t.mean(),t.mean()-e235_t.mean(),np.sqrt((d**2).mean()),np.abs(d).max(),np.abs(i-e235_i).max()))