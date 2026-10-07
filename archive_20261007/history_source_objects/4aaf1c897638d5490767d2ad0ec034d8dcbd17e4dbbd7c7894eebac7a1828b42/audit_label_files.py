from pathlib import Path
import csv, os
hits=[]
for root in (r"Z:\research", r"D:\AI+钢铁1", r"Z:\HANDOVER_SUBMIT"):
    for p in Path(root).rglob("*.csv"):
        try:
            with p.open(encoding="utf-8-sig",newline="") as fh:
                hdr=next(csv.reader(fh))
        except Exception: continue
        if any(h in ("tap_iron","tap_time_len") for h in hdr):
            with p.open(encoding="utf-8-sig",newline="") as fh:
                n=sum(1 for _ in csv.reader(fh))-1
            hits.append((str(p),n,hdr))
for h in hits[:25]: print(h)
print("files containing label columns:",len(hits))