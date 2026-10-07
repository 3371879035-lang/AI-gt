import zipfile, hashlib, io, csv, json
import numpy as np
from pathlib import Path
D=Path(r"D:\AI+钢铁1"); KIT=Path(r"Z:\REPRO_KIT_POOL141")
ids=[str(x) for x in json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))]
E235=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
for tag in ("E235xmed18110","E235xmed18120","E235xmed14110","E235xmed14120"):
    p=D/("求放过_%s_bf_tap_predict_round2.zip"%tag)
    z=zipfile.ZipFile(p); raw=z.read("result.csv"); rd=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    ir=np.array([float(r[1]) for r in rd[1:]]); tv=np.array([float(r[2]) for r in rd[1:]])
    print("%-14s files=%s rows=%d ids_ok=%s iron==E235=%s time_mean=%.6f | zip %s"%(tag,z.namelist()==["result.csv"],len(rd)-1,
        [r[0] for r in rd[1:]]==ids, np.array_equal(ir,E235), tv.mean(), hashlib.sha256(p.read_bytes()).hexdigest()[:16]))