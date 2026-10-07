import zipfile, hashlib, io
from pathlib import Path
import numpy as np
champ = np.genfromtxt(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
iron_ref = np.array([float(x) for x in champ["pred_tap_iron"]])
t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2_time = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids2 = [str(x) for x in t2["sample_id"]]
zips = ["求放过_w74a45k16_robust_bf_tap_predict_round2.zip",
        "求放过_balanced_w70a40k24_bf_tap_predict_round2.zip",
        "求放过_rally_w67_a28_k26_mae_bf_tap_predict_round2.zip"]
print("%-52s %6s %8s %10s %12s %10s" % ("ticket","rows","ids_ok","iron_eq","time_mean_T2diff","inner_sha8"))
for z in zips:
    p = Path(r"D:\AI+钢铁1")/z
    if not p.exists(): print(z, "MISSING"); continue
    with zipfile.ZipFile(p) as zf:
        names = zf.namelist(); b = zf.read("result.csv")
    d = np.genfromtxt(io.BytesIO(b), delimiter=",", dtype=None, encoding="utf-8", names=True)
    ids = [str(x) for x in d["sample_id"]]
    iron = np.array([float(x) for x in d["pred_tap_iron"]]); tt = np.array([float(x) for x in d["pred_tap_time_len"]])
    print("%-52s %6d %8s %10s %12.5f %10s" % (z[:50], len(ids), ids == ids2, np.array_equal(iron, iron_ref), tt.mean()-t2_time.mean(), hashlib.sha256(b).hexdigest()[:8]))
    print("    entries:", names)
