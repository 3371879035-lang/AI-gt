import numpy as np, hashlib, zipfile, csv
from pathlib import Path
# iron: k=3.5 extrapolation (rebuilt from V19A + recovered V18E)
def col(p, name):
    d = np.genfromtxt(p, delimiter=",", dtype=None, encoding="utf-8", names=True)
    return np.array([float(x) for x in d[name]])
champ = col(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", "pred_tap_iron")
v19a = col(r"D:\AI+钢铁\work\v19a_iron_v18e_time_20260926\result.csv", "pred_tap_iron")
v18e = (2.5*v19a - champ)/1.5
iron_k35 = v18e + 3.5*(v19a - v18e)
# time: T2W07b column (level-neutralised, three-level 9/10)
src = np.genfromtxt(r"Z:\research\t2_w07b\va.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
time_k = np.array([float(x) for x in src["pred_tap_time_len"]])
ids = [str(x) for x in src["sample_id"]]
print("iron shift vs champ: mean %+.4f kg, mean|d| %.4f" % (float((iron_k35-champ).mean()), float(np.mean(np.abs(iron_k35-champ)))))
print("time shift vs T2:    mean %+.4f s,  mean|d| %.4f" % (float((time_k - col(r"D:\AI+钢铁\T2_repro_kit\result.csv","pred_tap_time_len")).mean()), float(np.mean(np.abs(time_k - col(r"D:\AI+钢铁\T2_repro_kit\result.csv","pred_tap_time_len"))))))
out = Path(r"Z:\research\combo_iron35_t2w07b.csv")
with out.open("w", newline="", encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid, ir, tt in zip(ids, iron_k35, time_k): fh.write("%s,%.10f,%.10f\n" % (sid, ir, tt))
zp = Path(r"D:\AI+钢铁1\求放过_ironk3.5_x_T2W07b_bf_tap_predict_round2.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
print("ZIP:", zp.name)
print("zip sha  :", hashlib.sha256(zp.read_bytes()).hexdigest())
print("inner sha:", hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest())
print("entries  :", zipfile.ZipFile(zp).namelist(), "rows:", len(ids))
