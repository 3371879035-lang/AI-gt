import csv, json, hashlib
from pathlib import Path
Z=Path("Z:/"); D=Z/"repro_repo/work/v20y_final_20260926/data"
for f in ("test_samples.csv","test_features.csv","train_samples.csv"):
    p=D/f
    with p.open(encoding="utf-8-sig",newline="") as fh:
        r=csv.reader(fh); hdr=next(r); rows=list(r)
    print("%-22s cols=%d rows=%d"%(f,len(hdr),len(rows)))
    print("   header:",hdr[:26])
    hits=[c for c in hdr if any(k in c.lower() for k in ("tap","iron","time","target","label","y_","result"))]
    print("   label-like columns:",hits)