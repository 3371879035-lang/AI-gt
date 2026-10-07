import numpy as np, hashlib, zipfile, csv
from pathlib import Path
def col(p, name):
    d = np.genfromtxt(p, delimiter=",", dtype=None, encoding="utf-8", names=True)
    return np.array([float(x) for x in d[name]])
champ = col(r"D:\AI+钢铁\T2_code_submission\model\champion_iron.csv", "pred_tap_iron")
v19a = col(r"D:\AI+钢铁\work\v19a_iron_v18e_time_20260926\result.csv", "pred_tap_iron")
# recover V18E from the published V20Y relation: champ = V18E + 2.5*(V19A - V18E)
v18e = (2.5*v19a - champ)/1.5
d = v19a - v18e
print("recovered: champ == V18E + 2.5*(V19A-V18E) ? max|err| = %.6f" % float(np.max(np.abs((v18e + 2.5*d) - champ))))
print("direction d: mean %+.4f kg | mean|d| %.4f | max|d| %.4f" % (float(d.mean()), float(np.mean(np.abs(d))), float(np.max(np.abs(d)))))
# time column = the frozen champion T2 time (unchanged)
t2 = Path(r"D:\AI+钢铁\T2_repro_kit\result.csv")
lines = t2.read_text(encoding="utf-8-sig").splitlines()
ids = [l.split(",")[0] for l in lines[1:]]
t2_time = [l.split(",")[2] for l in lines[1:]]
for k in (3.0, 3.5, 4.0):
    iron = v18e + k*d
    out = Path(r"Z:\research")/("iron_k%.1f_result.csv" % k)
    with out.open("w", newline="", encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid, ir, tt in zip(ids, iron, t2_time):
            fh.write("%s,%.10f,%s\n" % (sid, ir, tt))
    zp = Path(r"D:\AI+钢铁1")/("求放过_ironk%.1f_bf_tap_predict_round2.zip" % k)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(out, "result.csv")
    inner = hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest()
    print("k=%.1f: iron mean %.3f (champ %.3f, shift %+.3f) | zip %s | sha %s" % (
        k, float(iron.mean()), float(champ.mean()), float(iron.mean()-champ.mean()),
        zp.name, hashlib.sha256(zp.read_bytes()).hexdigest()[:16]))
