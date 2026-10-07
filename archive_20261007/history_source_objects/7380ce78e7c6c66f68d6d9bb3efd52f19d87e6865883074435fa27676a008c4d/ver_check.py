import csv
from pathlib import Path
D=Path(r"Z:\repro_repo\work\v20y_final_20260926\data")
for f in ("train_samples.csv","train_features.csv","test_samples.csv","test_features.csv"):
    with (D/f).open(encoding="utf-8-sig",newline="") as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    ids=[x[0] for x in rows[:3]]
    pref=set(i.split("_")[0]+"_"+i.split("_")[1] if "_" in i else "?" for i in [x[0] for x in rows])
    print("%-20s rows=%-5d cols=%-3d prefixes=%s  first=%s"%(f,len(rows),len(hdr),sorted(pref)[:4],ids[:2]))
# also compare with the official kit data (the other copy)
K=Path(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION\data")
for f in ("test_features.csv","test_samples.csv"):
    with (K/f).open(encoding="utf-8-sig",newline="") as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    print("KIT %-16s rows=%d first_id=%s"%(f,len(rows),rows[0][0]))