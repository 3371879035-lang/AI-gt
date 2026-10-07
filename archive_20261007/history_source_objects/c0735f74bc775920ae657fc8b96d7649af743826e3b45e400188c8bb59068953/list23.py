import zipfile,hashlib,io,csv,json,os,datetime
import numpy as np
from pathlib import Path
D=Path(r"D:\AI+钢铁1"); KIT=Path(r"Z:\REPRO_KIT_POOL141")
ids=[str(x) for x in json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))]
E235=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
cut=datetime.datetime(2026,10,4,23,0,0)
print("=== 10/4 23:00 之后构建的候选包 ===")
rows=[]
for p in sorted(D.glob("求放过_*.zip"), key=lambda q:-q.stat().st_mtime):
    st=datetime.datetime.fromtimestamp(p.stat().st_mtime)
    if st<cut: continue
    z=zipfile.ZipFile(p); raw=z.read("result.csv")
    rd=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    ir=np.array([float(r[1]) for r in rd[1:]]); tv=np.array([float(r[2]) for r in rd[1:]])
    rows.append((st.strftime("%m-%d %H:%M"),p.name,hashlib.sha256(p.read_bytes()).hexdigest()[:16],
                 hashlib.sha256(raw).hexdigest()[:16],np.array_equal(ir,E235),tv.mean()))
for r in rows[:20]: print("  %s | %-46s | zip %s | inner %s | iron==E235:%s"%(r[0],r[1],r[2],r[3],r[4]))
print("\n总数:",len(rows))