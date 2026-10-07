import hashlib, json, zipfile
from pathlib import Path
import numpy as np
T2_SHA = "1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a"
cands = {}
# candidate result.csv columns from the submission zips
for p in Path(r"D:\AI+钢铁1").glob("*.zip"):
    try:
        b = zipfile.ZipFile(p).read("result.csv")
    except Exception as e:
        continue
    cands[p.name] = b
# locate T2 deployments by hash (search a bounded set of dirs)
roots = [Path(r"D:\AI+钢铁\T2_repro_kit"), Path(r"D:\AI+钢铁\T2_code_submission"), Path(r"D:\AI+钢铁1\T2_repro_kit"),
         Path(r"D:\AI+钢铁\T2_code_submission"), Path(r"Z:\research"), Path(r"D:\AI+钢铁1")]
t2 = None
for r in roots:
    if not r.exists(): continue
    for f in r.rglob("*.csv"):
        try: b = f.read_bytes()
        except Exception: continue
        if hashlib.sha256(b).hexdigest() == T2_SHA:
            t2 = (f, b); break
    if t2: break
print("T2 deployment csv found:", t2[0] if t2 else None)
def cols(b):
    lines = b.decode("utf-8-sig").splitlines()
    hdr = lines[0].split(",")
    ids = [l.split(",")[0] for l in lines[1:]]
    tt = np.array([float(l.split(",")[2]) for l in lines[1:]])
    ir = np.array([float(l.split(",")[1]) for l in lines[1:]])
    return hdr, ids, ir, tt
if t2:
    _, ids2, ir2, tt2 = cols(t2[1])
    print("%-46s %10s %10s %10s %8s" % ("candidate", "mean_dev", "mean|dev|", "max|dev|", "iron_same"))
    out = []
    for n, b in cands.items():
        try: _, ids, ir, tt = cols(b)
        except Exception: continue
        if ids != ids2: print(n, "id mismatch"); continue
        d = tt - tt2
        out.append((float(np.mean(np.abs(d))), float(np.mean(d)), float(np.max(np.abs(d))), bool(np.allclose(ir, ir2)), n))
    for a, b_, c, same, n in sorted(out, reverse=True):
        print("%-46s %10.4f %10.4f %10.4f %8s" % (n, b_, a, c, same))
