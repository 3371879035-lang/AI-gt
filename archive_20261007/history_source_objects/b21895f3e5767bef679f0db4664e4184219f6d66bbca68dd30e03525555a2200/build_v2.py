"""build_v2: deploy tickets for pool-augmentation configs via the EXACT recipe that produced the
trusted ticket 求放过_w74a45k16_robust (inner sha 3c437422...). Fail-closed: the recipe is first
re-validated bit-exactly, then the requested tickets are built and QA'd.
usage:  python build_v2.py            (validation only)
        python build_v2.py build "w,a,k,kind,crit,tag" ...
"""
import sys, json, hashlib, zipfile, io
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
TEAM = "\u6c42\u653e\u8fc7"
REF_INNER = "3c437422ea476cebefa61057fbb74f348306eda425a4c9023a57b8d0a49cae6d"
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))

def rank_members(crit):
    sc = []
    for m in mem:
        pm = np.full(n, np.nan)
        for f in ("dev0", "dev1", "dev2"):
            a = t_of(m["tag"], m["seed"], f)
            if a is not None: pm[np.asarray(folds[f]["valid"])] = a
        r = np.full(n, np.nan)
        for f in ("dev0", "dev1", "dev2"):
            va = np.asarray(folds[f]["valid"]); r[va] = np.abs(pm[va]-y[va])
        if crit == "robust":
            parts = np.array_split(SUB, 3)
            s = float(np.max([np.nanmean(r[p]) for p in parts]))
        else:
            s = float(np.nanmean(r[SUB]))
        sc.append((s, m))
    sc.sort(key=lambda t: t[0])
    return [m for _, m in sc]

RANK = {"robust": rank_members("robust"), "mae": rank_members("mae")}
base6 = [m for m in mem if m["tag"] == "base"]
def col(ms): return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
t2 = np.genfromtxt(r"X:\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2_time = np.array([float(x) for x in t2["pred_tap_time_len"]]); ids = [str(x) for x in t2["sample_id"]]
champ = np.genfromtxt(r"X:\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
iron = np.array([float(x) for x in champ["pred_tap_iron"]])

def make_pred(w, a, k, kind, crit):
    P = w*mdv2 + (1-w)*col(base6)
    pool = col(RANK[crit][:k]) if kind == "mean" else np.median(np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in RANK[crit][:k]]), 0)
    raw = (1-a)*P + a*pool
    T = raw - (raw.mean() - t2_time.mean())
    return T

def csv_bytes(T):
    out = io.StringIO()
    out.write("sample_id,pred_tap_iron,pred_tap_time_len" + chr(10))
    for sid, ir, tt in zip(ids, iron, T):
        out.write("%s,%.10f,%.10f%s" % (sid, ir, tt, chr(10)))
    return out.getvalue().encode("utf-8")

def qa(T, tag, zb, inner):
    d = np.genfromtxt(io.BytesIO(inner), delimiter=",", dtype=None, encoding="utf-8", names=True)
    ids_b = [str(x) for x in d["sample_id"]]
    iron_b = np.array([float(x) for x in d["pred_tap_iron"]]); tt_b = np.array([float(x) for x in d["pred_tap_time_len"]])
    z = zipfile.ZipFile(io.BytesIO(zb)); names_b = z.namelist()
    print("%-42s rows %d ids_ok %s iron_eq %s mean_diff %+.2e mean|d| %.4f zip %s inner %s entries %s" % (
        tag, len(ids_b), ids_b == ids, np.array_equal(iron_b, iron), tt_b.mean()-t2_time.mean(),
        float(np.mean(np.abs(T-t2_time))), hashlib.sha256(zb).hexdigest()[:16], hashlib.sha256(inner).hexdigest()[:16], names_b))
    return len(ids_b) == 322 and ids_b == ids and np.array_equal(iron_b, iron) and abs(tt_b.mean()-t2_time.mean()) < 1e-9 and names_b == ["result.csv"]

if __name__ == "__main__":
    chk = make_pred(0.74, 0.45, 16, "mean", "robust")
    b = csv_bytes(chk); h = hashlib.sha256(b).hexdigest()
    print("VALIDATION w0.74/a0.45/k16/mean/robust -> inner %s" % h)
    if h != REF_INNER:
        print("VALIDATION FAILED (expected %s) -> abort, nothing built" % REF_INNER); sys.exit(2)
    print("validation OK: deployment recipe is bit-identical to the trusted ticket")
    if len(sys.argv) < 2 or sys.argv[1] != "build": sys.exit(0)
    for spec in sys.argv[2:]:
        parts = spec.split(","); w, a, k, kind, crit, tag = float(parts[0]), float(parts[1]), int(parts[2]), parts[3], parts[4], parts[5]
        T = make_pred(w, a, k, kind, crit)
        inner = csv_bytes(T)
        out = Z/"research"/("ticket_%s.csv" % tag); out.write_bytes(inner)
        zp = Z/(("%s_%s_bf_tap_predict_round2.zip") % (TEAM, tag))
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(out, "result.csv")
        ok = qa(T, tag, zp.read_bytes(), inner)
        if not ok: print("QA FAILED for", tag); sys.exit(3)