import zipfile, hashlib, io
from pathlib import Path
import numpy as np
Z = Path(r"D:\AI+钢铁1")
champ = np.genfromtxt(r"X:\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
ir0 = np.array([float(x) for x in champ["pred_tap_iron"]]); ids0 = [str(x) for x in champ["sample_id"]]
t2 = np.genfromtxt(r"X:\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2t = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids2 = [str(x) for x in t2["sample_id"]]
tags = ["ld_w85a40k29","ld_w80a45k29","ld_w78a45k29","ld_w76a47k29","ld_w74a48k29","ld_w72a50k29","ld_combo6",
        "w74a45k16_robust","balanced_w70a40k24","rally_w67_a28_k26_mae"]
allok = True
for tag in tags:
    p = Z/("求放过_%s_bf_tap_predict_round2.zip" % tag)
    zb = p.read_bytes(); z = zipfile.ZipFile(io.BytesIO(zb)); inner = z.read("result.csv")
    d = np.genfromtxt(io.BytesIO(inner), delimiter=",", dtype=None, encoding="utf-8", names=True)
    ids = [str(x) for x in d["sample_id"]]; ir = np.array([float(x) for x in d["pred_tap_iron"]])
    tt = np.array([float(x) for x in d["pred_tap_time_len"]])
    ok = (z.namelist() == ["result.csv"] and len(ids) == 322 and ids == ids0 and ids == ids2
          and np.array_equal(ir, ir0) and abs(tt.mean()-t2t.mean()) < 1e-9 and np.all(np.isfinite(tt)))
    allok = allok and ok
    print("%-26s ok=%-5s rows=%d ids_champ=%s ids_t2=%s iron_eq=%s mean_diff=%+.2e zip=%s entry=%s" % (
        tag, ok, len(ids), ids == ids0, ids == ids2, np.array_equal(ir, ir0), tt.mean()-t2t.mean(),
        hashlib.sha256(zb).hexdigest()[:12], z.namelist()))
print("ALL OK", allok)