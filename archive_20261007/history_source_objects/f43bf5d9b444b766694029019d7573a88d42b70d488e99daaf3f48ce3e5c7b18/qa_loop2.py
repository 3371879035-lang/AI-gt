import zipfile, hashlib, io
from pathlib import Path
import numpy as np
champ = np.genfromtxt(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
iron_ref = np.array([float(x) for x in champ["pred_tap_iron"]])
t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2t = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids2 = [str(x) for x in t2["sample_id"]]
print("%-52s %5s %6s %6s %8s %10s" % ("zip","rows","ids","iron","mean|d|","inner8"))
for p in sorted(Path(r"D:\AI+钢铁1").glob("求放过_loop2_*.zip")):
    with zipfile.ZipFile(p) as zf: b = zf.read("result.csv")
    d = np.genfromtxt(io.BytesIO(b), delimiter=",", dtype=None, encoding="utf-8", names=True)
    ids = [str(x) for x in d["sample_id"]]
    iron = np.array([float(x) for x in d["pred_tap_iron"]]); tt = np.array([float(x) for x in d["pred_tap_time_len"]])
    print("%-52s %5d %6s %6s %8.4f %10s" % (p.name[:50], len(ids), ids == ids2, np.array_equal(iron, iron_ref),
          float(np.mean(np.abs(tt-t2t))), hashlib.sha256(b).hexdigest()[:8]))
