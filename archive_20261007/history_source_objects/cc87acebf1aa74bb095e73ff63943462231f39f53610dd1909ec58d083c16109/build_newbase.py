"""build_newbase: build tickets whose time column uses the RETRAINED expert base (current env).
  T = (1-a)*(w*MDV2 + (1-w)*BASE) + a*pool29mean,  BASE = mean over selected full-data expert preds,
  then global-mean neutralised to the T2 column.
QA identical to build_v2 (322 rows / ids order / iron byte-equal / mean-neutral / only result.csv)."""
import sys, json, hashlib, zipfile, io, glob
sys.path.insert(0, r"Z:\driver")
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
TEAM = "\u6c42\u653e\u8fc7"
t2 = np.genfromtxt(r"X:\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2_time = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
champ = np.genfromtxt(r"X:\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
iron = np.array([float(x) for x in champ["pred_tap_iron"]])
with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
def col(ms): return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
poolmean = col(mem)
shipped = col([m for m in mem if m["tag"] == "base"])
NEWDIR = Z/"research/newpool2"
def fullpred(seed):
    p = NEWDIR/("pred_%d_full.npz" % seed)
    with np.load(p) as z: return np.asarray(z["pred"][:, 1], float)
def make_pred(w, a, seeds, mix_shipped=False):
    base = np.mean(np.stack([fullpred(s) for s in seeds]), 0)
    if mix_shipped: base = 0.5*base + 0.5*shipped
    P = w*mdv2 + (1-w)*base
    raw = (1-a)*P + a*poolmean
    return raw - (raw.mean() - t2_time.mean())
def csv_bytes(T):
    out = io.StringIO(); out.write("sample_id,pred_tap_iron,pred_tap_time_len" + chr(10))
    for sid, ir, tt in zip(ids, iron, T): out.write("%s,%.10f,%.10f%s" % (sid, ir, tt, chr(10)))
    return out.getvalue().encode("utf-8")
def qa(T, tag, zb, inner):
    d = np.genfromtxt(io.BytesIO(inner), delimiter=",", dtype=None, encoding="utf-8", names=True)
    ids_b = [str(x) for x in d["sample_id"]]; ir_b = np.array([float(x) for x in d["pred_tap_iron"]]); tt = np.array([float(x) for x in d["pred_tap_time_len"]])
    z = zipfile.ZipFile(io.BytesIO(zb))
    ok = (len(ids_b) == 322 and ids_b == ids and np.array_equal(ir_b, iron) and abs(tt.mean()-t2_time.mean()) < 1e-9 and z.namelist() == ["result.csv"])
    print("%-26s rows %d ids_ok %s iron_eq %s mean_diff %+.2e mean|d| %.4f zip %s inner %s ok %s" % (
        tag, len(ids_b), ids_b == ids, np.array_equal(ir_b, iron), tt.mean()-t2_time.mean(), float(np.mean(np.abs(T-t2_time))),
        hashlib.sha256(zb).hexdigest()[:16], hashlib.sha256(inner).hexdigest()[:16], ok))
    return ok
def build(tag, w, a, seeds, mix_shipped=False):
    T = make_pred(w, a, seeds, mix_shipped)
    inner = csv_bytes(T); out = Z/"research"/("ticket_%s.csv" % tag); out.write_bytes(inner)
    zp = Z/(TEAM + "_" + tag + "_bf_tap_predict_round2.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
    return qa(T, tag, zp.read_bytes(), inner)
if __name__ == "__main__":
    avail = sorted(int(Path(p).stem.split("_")[1]) for p in NEWDIR.glob("pred_*_full.npz"))
    print("retrained full preds available:", avail)